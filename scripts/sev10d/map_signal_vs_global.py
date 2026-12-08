#!/usr/bin/env python3
"""Does the EncTap severity MAP carry a signal that the image-level (global) vector does not?

For every image, with p_c the 40-d per-cell probabilities (10 types x 4 bins; the projector's input per cell)
and g the image head's 40-d vector (what S0 / the global FiLM receives), averaged over all crop windows of
size c (stride one cell) and normalised by the mean cell energy mean_c ||p_c||^2:

  offset_<c>   ||mean_window(p) - g||^2      the crop's average differs from g  (only the map path knows it)
  within_<c>   mean_window ||p_c - mean||^2  layout inside the crop             (only a SPATIAL map knows it)
  (offset + within = mean_c ||p_c - g||^2: everything the map adds to the global vector for a training crop)
  within_active  share of within_<c> in types that ARE in the image (the rest is variation in absent types)

Sources:
  cdd   CDD-11 train (what S1 was trained on) from the uint8 E-series cache of the SAME EncTap model
        (stage3_cdd11_restormer_enctap: p(bin 1..3) per type), no inference
  B     Sev10D Stream B val (held out from Stage 2) + its ground-truth dense maps: also the same decomposition of
        the GT one-hot maps (how much spatial signal the data really has), and per spatial type
        (low / haze / rain): cell accuracy and expected-bin MAE of the MAP vs the GLOBAL prediction broadcast to
        every cell, and the spatial correlation of predicted vs GT expected bins
  A     Sev10D Stream A real pairs (lq files only; datasets with an online op are skipped)

  python scripts/sev10d/map_signal_vs_global.py --sources cdd            # CPU, ~5 min
  python scripts/sev10d/map_signal_vs_global.py --sources B A --n_b 300 --n_a 30   # GPU (inference)
"""
import argparse
import json
import random
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from basicsr.data.sev10d_dataset import dense_bins, read_cell_map  # noqa: E402
from basicsr.utils.severity_full_analysis import read_rgb_tensor  # noqa: E402
from sev10d.pack import PackReader, remap  # noqa: E402
from sev10d.types import PRESENCE_ONLY, TYPES  # noqa: E402

S = "/scratch/p26cs0003/krish/sev10d_v1"
ENCTAP = "/scratch/p26cs0003/krish/experiments/Sev10D_Stage2_CDD_Restormer_EncTap/models"
K = 4
SPATIAL_EVAL = ("low", "haze", "rain")          # 'local'-mode types: their GT bins vary per cell
A_DATASETS = ("ots", "snow100k", "rain13k", "gopro", "lolv1", "dpdd")


# ---------------------------------------------------------------- decomposition
def masked_window_stats(x, m, cells):
    """x, m [D, h, w] -> per-window mean [D, h', w'], variance [D, h', w'], window valid [h', w']."""
    num = F.avg_pool2d((x * m)[None], cells, stride=1)[0]
    den = F.avg_pool2d(m[None], cells, stride=1)[0]
    sq = F.avg_pool2d((x * x * m)[None], cells, stride=1)[0]
    mean = num / den.clamp_min(1e-6)
    var = (sq / den.clamp_min(1e-6) - mean * mean).clamp_min(0)
    return mean, var, den


def decompose(p, g, crops, active, mask=None):
    """p [T, K, h, w], g [T, K]; mask [T, h, w] (1 = valid). Returns the energy-normalised decomposition."""
    t, k, h, w = p.shape
    m = torch.ones(t, h, w) if mask is None else mask.float()
    x = p.reshape(t * k, h, w).float()
    mm = m[:, None].expand(t, k, h, w).reshape(t * k, h, w)
    energy = float((x * x * mm).sum() / m.amax(0).sum().clamp_min(1))         # mean_c ||p_c||^2
    out = {"energy": energy}
    gv = g.reshape(-1).float()
    whole_mean = (x * mm).sum((1, 2)) / mm.sum((1, 2)).clamp_min(1e-6)
    out["mean_vs_global"] = float(((whole_mean - gv) ** 2).sum()) / energy
    act = torch.tensor([TYPES[i // k] in active for i in range(t * k)])
    for c in crops:
        n = c // 8
        if h < n or w < n:
            out[f"offset_{c}"] = out[f"within_{c}"] = out[f"within_active_{c}"] = None
            continue
        mean, var, den = masked_window_stats(x, mm, n)
        ok = (den > 0.5).float()                                              # per channel-window valid
        offset = (((mean - gv[:, None, None]) ** 2) * ok).sum(0)
        within_ch = (var * ok).mean((1, 2))                                   # per channel, mean over windows
        out[f"offset_{c}"] = float(offset.mean()) / energy
        out[f"within_{c}"] = float(within_ch.sum()) / energy
        tot = float(within_ch.sum())
        out[f"within_active_{c}"] = float(within_ch[act].sum()) / tot if tot > 0 else None
    return out


# ---------------------------------------------------------------- helpers
def probs_from_cache(cond, glob):
    """E-series cache (28 channels: p(bin1..3) per ordinal type, presence for mosaic) -> [T, K, h, w], [T, K]."""
    def expand(ch):
        rows, i = [], 0
        for t in TYPES:
            if t in PRESENCE_ONLY:
                pres = ch[i]
                rows.append(torch.stack([1 - pres, pres, torch.zeros_like(pres), torch.zeros_like(pres)]))
                i += 1
            else:
                b = ch[i:i + 3]
                rows.append(torch.cat([(1 - b.sum(0, keepdim=True)).clamp_min(0), b]))
                i += 3
        return torch.stack(rows)
    return expand(torch.as_tensor(cond[:28])), expand(torch.as_tensor(np.asarray(glob, np.float32))[:, None, None])[..., 0, 0]


def one_hot_bins(bins):
    """long [T, h, w] (-1 ignore) -> one-hot [T, K, h, w], mask [T, h, w]."""
    mask = bins >= 0
    oh = F.one_hot(bins.clamp_min(0), K).permute(0, 3, 1, 2).float()
    return oh * mask[:, None], mask


def mean_rows(rows, key):
    v = [r[key] for r in rows if r.get(key) is not None and r[key] == r[key]]
    return float(np.mean(v)) if v else None


def summarise(rows, crops, group_key):
    keys = ["mean_vs_global"] + [f"{a}_{c}" for c in crops for a in ("offset", "within", "within_active")]
    groups = defaultdict(list)
    for r in rows:
        groups[r[group_key]].append(r)
        groups["ALL"].append(r)
    return {g: {"n": len(v), **{k: mean_rows(v, k) for k in keys}} for g, v in sorted(groups.items())}


def print_table(title, summary, crops):
    print(f"\n== {title}   (% of mean cell energy; offset = crop mean vs global, within = layout inside the crop)")
    head = "".join(f"  off{c:<4d} with{c:<4d} act{c:<4d}" for c in crops)
    print(f"{'group':22s} {'n':>5s} {'map-g':>6s}{head}")
    for g, s in summary.items():
        cells = ""
        for c in crops:
            o, w, a = s[f"offset_{c}"], s[f"within_{c}"], s[f"within_active_{c}"]
            cells += "  " + " ".join("  n/a  " if v is None else f"{100 * v:6.2f}%" for v in (o, w, a))
        print(f"{g:22s} {s['n']:5d} {100 * s['mean_vs_global']:5.1f}%{cells}")


# ---------------------------------------------------------------- sources
def run_cdd(args, reader):
    rows = []
    path = Path(remap(f"{S}/stage3_cdd11_restormer_enctap/manifests/{args.cdd_split}.jsonl"))
    records = [json.loads(line) for line in open(path)]
    if args.limit_cdd:
        records = records[::max(1, len(records) // args.limit_cdd)]
    for n, r in enumerate(records):
        raw = zlib.decompress(reader.read_bytes(*r["cond"]))
        cond = np.frombuffer(raw, np.uint8).reshape(r["cond_shape"]).astype(np.float32) / 255.0
        p, g = probs_from_cache(cond, r["global"])
        active = set(r["setting"].split("_"))
        rows.append({"id": r["id"], "group": r["setting"], **decompose(p, g, args.crops, active)})
        if n % 2000 == 0:
            print(json.dumps({"cdd": n, "of": len(records)}), flush=True)
    return rows


def run_model_source(args, model, device, items, gt_fn=None):
    rows, tracks = [], defaultdict(lambda: defaultdict(list))
    for n, (rid, group, active, image, gt) in enumerate(items):
        with torch.inference_mode():
            maps, logits = model(image[None].to(device))
        p, g = maps.float().softmax(1).cpu(), logits.float().softmax(-1).cpu()
        row = {"id": rid, "group": group, **decompose(p, g, args.crops, active)}
        if gt is not None:                     # Stream B: GT decomposition + map-vs-global tracking
            bins_map, bins_img, mask_full = gt
            h, w = p.shape[-2:]
            bins_map = bins_map[:, :h, :w]
            oh, valid = one_hot_bins(bins_map)
            g_gt = F.one_hot(bins_img.clamp_min(0), K).float()
            gt_dec = decompose(oh, g_gt, args.crops, active, mask=valid)
            row.update({f"gt_{k}": v for k, v in gt_dec.items()})
            ar = torch.arange(K, dtype=torch.float32)
            for t in SPATIAL_EVAL:
                i = TYPES.index(t)
                v = valid[i]
                if t not in active or v.sum() < 16:
                    continue
                y = bins_map[i][v].float()
                pm = p[i][:, v]                                        # [K, n]
                e_map = (pm * ar[:, None]).sum(0)
                e_glob = (g[i] * ar).sum().expand_as(e_map)
                a_map = (pm.argmax(0) == bins_map[i][v]).float().mean()
                a_glob = (g[i].argmax() == bins_map[i][v]).float().mean()
                tr = tracks[t]
                tr["acc_map"].append(float(a_map)); tr["acc_global"].append(float(a_glob))
                tr["mae_map"].append(float((e_map - y).abs().mean())); tr["mae_global"].append(float((e_glob - y).abs().mean()))
                if float(y.std()) > 0.25:                              # GT really varies inside this image
                    tr["varying_imgs"].append(1)
                    ym, em = y - y.mean(), e_map - e_map.mean()
                    tr["corr"].append(float((ym * em).sum() / (ym.norm() * em.norm()).clamp_min(1e-6)))
                    tr["std_ratio"].append(float(e_map.std() / y.std()))
                    tr["mae_map_var"].append(float((e_map - y).abs().mean()))
                    tr["mae_global_var"].append(float((e_glob - y).abs().mean()))
        rows.append(row)
        if n % 50 == 0:
            print(json.dumps({"done": n, "of": len(items)}), flush=True)
    track_summary = {t: {k: (len(v) if k == "varying_imgs" else float(np.mean(v))) for k, v in d.items()}
                     for t, d in tracks.items()}
    return rows, track_summary


def b_items(args, reader):
    edges = json.load(open(remap(f"{S}/data/maps/map_edges.json")))
    recs = [json.loads(line) for line in open(remap(f"{S}/data/manifests/val.jsonl"))]
    maps = {json.loads(line)["plan_id"]: json.loads(line) for line in open(remap(f"{S}/data/maps/val.jsonl"))}
    random.Random(0).shuffle(recs)
    for r in recs[:args.n_b]:
        img = torch.from_numpy(reader.read([r["image_pack"], r["image_offset"], r["image_nbytes"]])).permute(2, 0, 1)
        mr = maps[r["plan_id"]]
        strength = read_cell_map(reader, [mr["map_pack"], mr["map_offset"], mr["map_nbytes"]], mr["map_shape"])
        bins = np.asarray(r["severity_bins"]); mask = np.asarray(r["label_mask"], np.float32)
        dense = torch.from_numpy(dense_bins(strength, bins, mask, edges))
        group = f"k={r['k']}"
        yield (r["plan_id"], group, set(r["active_degradations"]), img,
               (dense, torch.as_tensor(np.where(mask > 0.5, bins, -1)), None))


def a_items(args):
    by_ds = defaultdict(list)
    for line in open(remap(f"{S}/real/streamA_train.jsonl")):
        r = json.loads(line)
        if r["dataset"] in A_DATASETS and not r.get("online_op"):
            by_ds[r["dataset"]].append(r)
    rng = random.Random(0)
    for ds in A_DATASETS:
        for r in rng.sample(by_ds[ds], min(args.n_a, len(by_ds[ds]))):
            yield r["lq_path"], ds, set(r["active_degradations"]), read_rgb_tensor(r["lq_path"]), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", default=["cdd", "B", "A"], choices=["cdd", "B", "A"])
    ap.add_argument("--crops", type=int, nargs="+", default=[128, 256])
    ap.add_argument("--cdd_split", default="train_full", choices=["train_full", "test_full", "monitor"])
    ap.add_argument("--limit_cdd", type=int, default=0, help="quick check: about this many CDD images")
    ap.add_argument("--n_b", type=int, default=300)
    ap.add_argument("--n_a", type=int, default=30, help="per Stream A dataset")
    ap.add_argument("--config", default="options/sev10d/stage2_cdd_restormer_enctap.yml")
    ap.add_argument("--generator", default=f"{ENCTAP}/net_g_latest.pth")
    ap.add_argument("--extractor", default=f"{ENCTAP}/net_extractor_latest.pth")
    ap.add_argument("--out", default="/scratch/p26cs0003/krish/analysis/map_signal_vs_global")
    args = ap.parse_args()

    out = Path(remap(args.out)); out.mkdir(parents=True, exist_ok=True)
    reader, start = PackReader(), time.time()
    model = device = None
    if {"B", "A"} & set(args.sources):
        from cache_conditions import AnalysisCopy
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = AnalysisCopy(str(ROOT / args.config), args.generator, args.extractor).to(device)
    for src in args.sources:
        t0 = time.time()
        if src == "cdd":
            rows, tracks = run_cdd(args, reader), None
            title = f"CDD-11 {args.cdd_split} (cache of the same EncTap model; what S1 trained on)"
        elif src == "B":
            rows, tracks = run_model_source(args, model, device, list(b_items(args, reader)))
            title = "Stream B val, PREDICTED maps (by number of degradation types k)"
        else:
            rows, tracks = run_model_source(args, model, device, list(a_items(args)))
            title = "Stream A real pairs, PREDICTED maps (by dataset)"
        summary = summarise(rows, args.crops, "group")
        report = {"source": src, "n": len(rows), "minutes": round((time.time() - t0) / 60, 1),
                  "summary": summary, "tracking": tracks, "per_image": rows}
        if src == "B":
            gt_rows = [{"group": r["group"], **{k[3:]: v for k, v in r.items() if k.startswith("gt_")}} for r in rows]
            report["gt_summary"] = summarise(gt_rows, args.crops, "group")
        name = f"{src}_{args.cdd_split}" if src == "cdd" else src
        (out / f"{name}.json").write_text(json.dumps(report, indent=1))
        print_table(title, summary, args.crops)
        if src == "B":
            print_table("Stream B val, GROUND-TRUTH dense maps (one-hot bins; same decomposition)",
                        report["gt_summary"], args.crops)
            print("\n   map vs global broadcast, cells of images where the type is present (Stream B GT):")
            for t, d in tracks.items():
                print(f"   {t:5s} acc map {100 * d['acc_map']:5.1f}% vs global {100 * d['acc_global']:5.1f}% | "
                      f"MAE map {d['mae_map']:.3f} vs global {d['mae_global']:.3f} | images with varying GT: "
                      f"{d.get('varying_imgs', 0)}" + (
                          f", corr {d['corr']:+.2f}, std ratio {d['std_ratio']:.2f}, MAE map {d['mae_map_var']:.3f}"
                          f" vs global {d['mae_global_var']:.3f}" if d.get("varying_imgs") else ""))
        print(f"saved {out / (name + '.json')}  ({report['minutes']} min)", flush=True)
    print(f"total {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
