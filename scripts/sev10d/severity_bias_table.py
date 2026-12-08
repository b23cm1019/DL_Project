#!/usr/bin/env python3
"""Does the analyzer's severity estimate for one type shift when OTHER types are present? (co-occurrence bias)

Stream B val (held out from Stage 2) has the true severity of every type, so the shift can be measured against
labels instead of assumed (the CDD-11 numbers have no severity labels). Per image and per present type t:
  err_label    E[bin | present] - the image label bin    (the label is the rendering-parameter bin)
  err_visible  same, minus the VISIBLE bin: mean dense GT bin over t's present cells (low / haze / rain only;
               visible strength after later layers, e.g. haze transmission, have hidden part of t)
for the image head and (EncTap) the map averaged over cells. Tables per type:
  alone  (t is the only degradation), +u (u also present; shift = bias(+u) - bias(alone)), and by k.
If the shift is large vs the label but small vs the visible bin, the head reports what it SEES and the
"drift" is the label definition; if it is large vs both, it is a co-occurrence bias of the analyzer.

Also the CDD-11 test drift table (no labels): mean E[bin | present] of low / haze / rain / snow per setting.

  python scripts/sev10d/severity_bias_table.py                      # EncTap Stage 2 (the S0 / S1 analyzer)
  python scripts/sev10d/severity_bias_table.py --legacy --generator <Stage2>/net_g_latest.pth \\
      --extractor <Stage2>/net_extractor_latest.pth --tag dabl      # old Plan B analyzer (image head only)
"""
import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from basicsr.data.sev10d_dataset import dense_bins, read_cell_map  # noqa: E402
from basicsr.utils.severity_full_analysis import cdd11_test_records, read_rgb_tensor  # noqa: E402
from sev10d.pack import PackReader, remap  # noqa: E402
from sev10d.types import PRESENCE_ONLY, TYPES  # noqa: E402

S = "/scratch/p26cs0003/krish/sev10d_v1"
ENCTAP = "/scratch/p26cs0003/krish/experiments/Sev10D_Stage2_CDD_Restormer_EncTap/models"
VISIBLE_TYPES = ("low", "haze", "rain")            # 'local' map types: visible bin per cell
CDD_TYPES = ("low", "haze", "rain", "snow")


def expected_bin(p):
    """p [..., K] -> (presence 1 - p0, E[bin | present])."""
    k = torch.arange(p.shape[-1], dtype=p.dtype, device=p.device)
    pres = 1 - p[..., 0]
    return pres, (p * k).sum(-1) / pres.clamp_min(1e-6)


class Analyzer:
    def __init__(self, args, device):
        self.device, self.legacy = device, args.legacy
        if args.legacy:
            from basicsr.utils.severity_full_analysis import AnalysisCopy
            self.model = AnalysisCopy(args.generator, args.extractor, backbone="restormer", num_types=10)
        else:
            from cache_conditions import AnalysisCopy
            self.model = AnalysisCopy(str(ROOT / args.config), args.generator, args.extractor)
        self.model = self.model.to(device)

    @torch.inference_mode()
    def __call__(self, image):
        """image [3, H, W] -> image probs [T, K], map-mean probs [T, K] or None."""
        x = image[None].to(self.device)
        if self.legacy:
            return self.model(x)[0].float().softmax(-1).cpu(), None
        maps, logits = self.model(x)
        return logits.float().softmax(-1).cpu(), maps.float().softmax(1).mean((2, 3)).cpu()


def stream_b(args, analyzer):
    reader = PackReader()
    edges = json.load(open(remap(f"{S}/data/maps/map_edges.json")))
    recs = [json.loads(line) for line in open(remap(f"{S}/data/manifests/val.jsonl"))]
    maps = {}
    for line in open(remap(f"{S}/data/maps/val.jsonl")):
        r = json.loads(line)
        maps[r["plan_id"]] = r
    if args.n_b:
        random.Random(0).shuffle(recs)
        recs = recs[:args.n_b]
    rows, start = [], time.time()
    for n, r in enumerate(recs):
        img = torch.from_numpy(reader.read([r["image_pack"], r["image_offset"], r["image_nbytes"]])).permute(2, 0, 1)
        p_img, p_map = analyzer(img)
        bins, mask = np.asarray(r["severity_bins"]), np.asarray(r["label_mask"], np.float32)
        mr = maps.get(r["plan_id"])
        dense = None
        if mr is not None:
            strength = read_cell_map(reader, [mr["map_pack"], mr["map_offset"], mr["map_nbytes"]], mr["map_shape"])
            dense = dense_bins(strength, bins, mask, edges)
        active = [t for t in TYPES if bins[TYPES.index(t)] > 0 and mask[TYPES.index(t)] > 0.5]
        for t in active:
            if t in PRESENCE_ONLY:
                continue
            i = TYPES.index(t)
            row = {"id": r["plan_id"], "type": t, "k": len(active), "others": [u for u in active if u != t],
                   "label": int(bins[i])}
            for name, p in (("img", p_img), ("map", p_map)):
                if p is None:
                    continue
                pres, eb = expected_bin(p[i])
                row[f"{name}_presence"], row[f"{name}_bin"] = float(pres), float(eb)
            if dense is not None and t in VISIBLE_TYPES:
                cells = dense[i][dense[i] > 0]
                row["visible"] = float(cells.mean()) if cells.size else 0.0
            rows.append(row)
        if n % 500 == 0:
            print(json.dumps({"streamB": n, "of": len(recs), "s_per_img": round((time.time() - start) / max(n, 1), 3)}),
                  flush=True)
    return rows


def bias_tables(rows, heads):
    """per type -> {group: {n, bias/mae vs label (and vs visible) per head}}."""
    out = {}
    for t in [t for t in TYPES if t not in PRESENCE_ONLY]:
        tr = [r for r in rows if r["type"] == t]
        if not tr:
            continue
        groups = {"all": tr, "alone": [r for r in tr if r["k"] == 1]}
        for u in TYPES:
            sel = [r for r in tr if u in r["others"]]
            if len(sel) >= 10:
                groups[f"+{u}"] = sel
        for k in range(2, 6):
            sel = [r for r in tr if r["k"] == k]
            if sel:
                groups[f"k={k}"] = sel
        table = {}
        for g, sel in groups.items():
            s = {"n": len(sel), "label_mean": float(np.mean([r["label"] for r in sel]))}
            for h in heads:
                err = [r[f"{h}_bin"] - r["label"] for r in sel if f"{h}_bin" in r]
                if err:
                    s[f"{h}_bias"], s[f"{h}_mae"] = float(np.mean(err)), float(np.mean(np.abs(err)))
                    s[f"{h}_presence"] = float(np.mean([r[f"{h}_presence"] for r in sel]))
                vis = [r[f"{h}_bin"] - r["visible"] for r in sel if "visible" in r and f"{h}_bin" in r]
                if vis:
                    s[f"{h}_bias_vs_visible"] = float(np.mean(vis))
            vis_gap = [r["visible"] - r["label"] for r in sel if "visible" in r]
            if vis_gap:
                s["visible_minus_label"] = float(np.mean(vis_gap))
            table[g] = s
        out[t] = table
    return out


def cdd_drift(args, analyzer):
    per = defaultdict(lambda: defaultdict(list))
    for n, r in enumerate(cdd11_test_records(args.test_root)):
        p_img, p_map = analyzer(read_rgb_tensor(r["lq_path"]))
        for t in r["setting"].split("_"):
            i = TYPES.index(t)
            for name, p in (("img", p_img), ("map", p_map)):
                if p is not None:
                    pres, eb = expected_bin(p[i])
                    per[r["setting"]][f"{t}:{name}_bin"].append(float(eb))
                    per[r["setting"]][f"{t}:{name}_presence"].append(float(pres))
        if n % 500 == 0:
            print(json.dumps({"cdd_test": n}), flush=True)
    return {s: {k: float(np.mean(v)) for k, v in d.items()} for s, d in per.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="options/sev10d/stage2_cdd_restormer_enctap.yml")
    ap.add_argument("--generator", default=f"{ENCTAP}/net_g_latest.pth")
    ap.add_argument("--extractor", default=f"{ENCTAP}/net_extractor_latest.pth")
    ap.add_argument("--legacy", action="store_true", help="old Plan B analyzer (FeatureSeverityExtractor, 10 types)")
    ap.add_argument("--tag", default="enctap")
    ap.add_argument("--n_b", type=int, default=0, help="Stream B val images (0 = all 6,000)")
    ap.add_argument("--skip_cdd", action="store_true")
    ap.add_argument("--test_root", default="/scratch/p26cs0003/krish/datasets/CDD11/test")
    ap.add_argument("--out", default="/scratch/p26cs0003/krish/analysis/severity_bias")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    analyzer = Analyzer(args, device)
    heads = ["img"] if args.legacy else ["img", "map"]
    out = Path(remap(args.out)); out.mkdir(parents=True, exist_ok=True)

    rows = stream_b(args, analyzer)
    tables = bias_tables(rows, heads)
    drift = None if args.skip_cdd else cdd_drift(args, analyzer)
    (out / f"{args.tag}.json").write_text(json.dumps(
        {"generator": args.generator, "legacy": args.legacy, "n_rows": len(rows), "tables": tables,
         "cdd_test_drift": drift, "rows": rows}, indent=1))

    print("\n== Stream B val: E[bin | present] - label bin (bias), per co-occurring type. "
          "vis = bias vs the VISIBLE bin; vis-lab = visible bin - label")
    for t, table in tables.items():
        print(f"\n{t}")
        print(f"  {'group':10s} {'n':>5s} {'label':>5s} " + " ".join(
            f"{h + ' bias':>9s} {h + ' mae':>8s} {h + ' vis':>8s}" for h in heads) + f" {'vis-lab':>8s}")
        alone = table.get("alone", {})
        for g, s in table.items():
            def f(key):
                return f"{s[key]:+.2f}" if key in s else "  -  "
            shift = ""
            if g.startswith("+") and f"{heads[0]}_bias" in alone and f"{heads[0]}_bias" in s:
                shift = f"   shift vs alone {s[f'{heads[0]}_bias'] - alone[f'{heads[0]}_bias']:+.2f}"
            print(f"  {g:10s} {s['n']:5d} {s['label_mean']:5.2f} " + " ".join(
                f"{f(h + '_bias'):>9s} {s.get(h + '_mae', float('nan')):8.2f} {f(h + '_bias_vs_visible'):>8s}"
                for h in heads) + f" {f('visible_minus_label'):>8s}{shift}")
    if drift:
        print("\n== CDD-11 test (no severity labels): mean E[bin | present], image head / map mean")
        for s, d in drift.items():
            print(f"  {s:15s} " + "  ".join(
                f"{t} {d[f'{t}:img_bin']:.2f}" + (f"/{d[f'{t}:map_bin']:.2f}" if f"{t}:map_bin" in d else "")
                for t in CDD_TYPES if f"{t}:img_bin" in d))
    print(f"\nsaved {out / (args.tag + '.json')}")


if __name__ == "__main__":
    main()
