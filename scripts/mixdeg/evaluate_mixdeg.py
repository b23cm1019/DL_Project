#!/usr/bin/env python3
"""One evaluator for every method on the mixed-degradation tests (manifests/test_{div2k,urban100}.jsonl,
scripts/mixdeg/build_test_set.py: 13 fixed settings x 100 images per test set, Sev10D renderer, long side 720).

Protocol: the whole test image (--tile 0, default) reflect-padded to a multiple of 16 for the baselines (ours pads
inside the network and the analyzer, as scripts/evaluate_cdd11_full.py --map); EMA weights (params_ema).
For ours the frozen Stage 1 analyzer runs on the test image itself.
Metrics: basicsr calculate_psnr / calculate_ssim (RGB, crop_border 0, uint8-rounded output) against the clean
working copy, the same metric code as scripts/evaluate_cdd11_full.py.
Per test set: the 13 per-setting means; avg_singles (6), avg_composites (7), avg_all (13) = unweighted means of the
setting means; by_level = mean PSNR / SSIM over the images where a type is at mild / moderate / severe (appendix).

  baseline:  --config options/mixdeg/baselines/train_Restormer.yml --ckpt <exp>/models/net_g_100000.pth
  ours:      --config options/mixdeg/ours/stage3_mixdeg_restormer_f_100k.yml --ckpt <exp>/models/net_g_100000.pth \
             --analysis_config options/mixdeg/ours/stage1_mixdeg_restormer_enctap.yml \
             --generator <stage1>/models/net_g_latest.pth --extractor <stage1>/models/net_extractor_latest.pth
Writes <out_dir>/<tag>.json (averages, per_setting, by_level, per_image) and <tag>.csv.
"""
import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "sev10d"))
from basicsr.archs import build_network  # noqa: E402
from basicsr.metrics.psnr_ssim import calculate_psnr, calculate_ssim  # noqa: E402
from basicsr.utils.severity_full_analysis import load_state, read_rgb_tensor  # noqa: E402
from mixdeg.settings import COMPOSITES, SINGLES, TEST_SETTINGS as SETTINGS  # noqa: E402
from sev10d.pack import remap  # noqa: E402

CONDITIONED = {"SeverityConditionedMapRestormer"}


def pad16(x):
    h, w = x.shape[-2:]
    ph, pw = (-h) % 16, (-w) % 16
    return (torch.nn.functional.pad(x, (0, pw, 0, ph), mode="reflect") if ph or pw else x), h, w


def crops(h, w, tile, overlap):
    if tile <= 0:                       # whole image (the default for the Sev10D-rendered tests, long side 720)
        return [(0, 0, h, w)]
    th, tw = min(tile, h), min(tile, w)
    stride = tile - overlap
    ys = sorted(set(list(range(0, h - th, stride)) + [h - th]))
    xs = sorted(set(list(range(0, w - tw, stride)) + [w - tw]))
    return [(y, x, th, tw) for y in ys for x in xs]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="the method's TRAINING yml (network_g is read from it)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", required=True, nargs="+", help="test_div2k.jsonl and/or test_urban100.jsonl")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--param_key", default="params_ema", help="falls back to params")
    ap.add_argument("--analysis_config", default=None, help="ours / nocond: the Stage 1 analyzer yml")
    ap.add_argument("--generator", default=None)
    ap.add_argument("--extractor", default=None)
    ap.add_argument("--tile", type=int, default=0, help="0 = whole image; >0 = overlapping crops of this size")
    ap.add_argument("--overlap", type=int, default=64)
    ap.add_argument("--limit_per_setting", type=int, default=0, help="debug only; never for reported numbers")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    opt = yaml.safe_load(open(remap(args.config)))
    net_opt = dict(opt["network_g"])
    net = build_network(net_opt)
    missing, unexpected = net.load_state_dict(load_state(args.ckpt, args.param_key), strict=False)
    if missing or unexpected:
        raise SystemExit(f"checkpoint does not match {net_opt['type']}: missing={missing[:5]} unexpected={unexpected[:5]}")
    net = net.to(device).eval()
    conditioned = net_opt["type"] in CONDITIONED
    analysis = None
    if conditioned:
        if not (args.analysis_config and args.generator and args.extractor):
            raise SystemExit("ours needs --analysis_config, --generator and --extractor (Stage 1 analyzer)")
        from cache_conditions import AnalysisCopy
        analysis = AnalysisCopy(args.analysis_config, args.generator, args.extractor).to(device)

    def restore_crop(x):
        if conditioned:   # as scripts/evaluate_cdd11_full.py --map: analyzer and conditioned net pad internally
            map_logits, logits = analysis(x)
            return net(x, logits[None], map_logits=map_logits[None]).float()
        padded, h, w = pad16(x)
        return net(padded)[..., :h, :w].float()

    def restore(image):
        _, _, h, w = image.shape
        out = torch.zeros_like(image)
        cnt = torch.zeros_like(image[:, :1])
        for y, x, th, tw in crops(h, w, args.tile, args.overlap):
            out[..., y:y + th, x:x + tw] += restore_crop(image[..., y:y + th, x:x + tw])
            cnt[..., y:y + th, x:x + tw] += 1
        return (out / cnt).clamp(0, 1)

    rows = [json.loads(l) for m in args.manifest for l in open(remap(m)) if l.strip()]
    if args.limit_per_setting:
        seen = defaultdict(int)
        rows = [r for r in rows if (seen.__setitem__((r.get("bench"), r["setting"]), seen[(r.get("bench"), r["setting"])] + 1)
                                    or seen[(r.get("bench"), r["setting"])] <= args.limit_per_setting)]
    psnr, ssim, per_image = defaultdict(list), defaultdict(list), []
    start = time.time()
    with torch.inference_mode():
        for n, r in enumerate(rows):
            image = read_rgb_tensor(r["lq_path"])[None].to(device)
            gt = read_rgb_tensor(r["gt_path"])[None].numpy()
            output = restore(image).cpu().numpy()
            group = f"{r.get('bench', 'val')}/{r['setting']}"
            p, s = calculate_psnr(output, gt, 0), calculate_ssim(output, gt, 0)
            psnr[group].append(p)
            ssim[group].append(s)
            per_image.append({"id": r["id"], "group": group, "psnr": float(p), "ssim": float(s),
                              "levels": r.get("levels", {})})
            if n % 50 == 0:
                print(f"{n}/{len(rows)} {group} {p:.2f}", flush=True)
    order = {s: i for i, s in enumerate(SETTINGS)}
    table = [{"group": g, "bench": g.split("/")[0], "setting": g.split("/")[1],
              "psnr": float(np.mean(psnr[g])), "ssim": float(np.mean(ssim[g])), "n": len(psnr[g])}
             for g in sorted(psnr, key=lambda g: (g.split("/")[0], order.get(g.split("/")[1], 99)))]
    averages, by_level = {}, {}
    for bench in dict.fromkeys(t["bench"] for t in table):
        sub = {t["setting"]: t for t in table if t["bench"] == bench}
        averages[bench] = {}
        for name, keys in (("avg_singles", SINGLES), ("avg_composites", COMPOSITES), ("avg_all", SETTINGS)):
            got = [sub[k] for k in keys if k in sub]
            averages[bench][name] = {"psnr": float(np.mean([t["psnr"] for t in got])) if got else None,
                                     "ssim": float(np.mean([t["ssim"] for t in got])) if got else None,
                                     "settings": len(got), "complete": len(got) == len(keys)}
        imgs = [p for p in per_image if p["group"].split("/")[0] == bench]
        by_level[bench] = {
            t: {str(b): {"psnr": float(np.mean(v)), "ssim": float(np.mean(w)), "n": len(v)}
                for b in (1, 2, 3)
                for v, w in [([p["psnr"] for p in imgs if p["levels"].get(t) == b],
                              [p["ssim"] for p in imgs if p["levels"].get(t) == b])] if v}
            for t in ("low", "haze", "rain", "snow", "noise", "defocus")}
    summary = {"tag": args.tag, "config": args.config, "ckpt": args.ckpt, "manifests": args.manifest,
               "network": net_opt["type"], "params_M": sum(p.numel() for p in net.parameters()) / 1e6,
               "analysis_M": sum(p.numel() for p in analysis.parameters()) / 1e6 if analysis is not None else 0.0,
               "tile": args.tile, "overlap": args.overlap, "limit_per_setting": args.limit_per_setting,
               "seconds_per_image": (time.time() - start) / max(len(rows), 1),
               "averages": averages, "per_setting": table, "by_level": by_level, "per_image": per_image}
    out = Path(remap(args.out_dir))
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.tag}.json").write_text(json.dumps(summary, indent=1))
    with open(out / f"{args.tag}.csv", "w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=["bench", "setting", "psnr", "ssim", "n"])
        w.writeheader()
        w.writerows([{k: t[k] for k in w.fieldnames} for t in table])
    for t in table:
        print(f"{t['group']:>28s}  {t['psnr']:6.2f}  {t['ssim']:.4f}  (n={t['n']})")
    for bench, a in averages.items():
        for name, v in a.items():
            if v["psnr"] is not None:
                print(f"{bench + ' ' + name:>28s}  {v['psnr']:6.2f}  {v['ssim']:.4f}  ({v['settings']} settings)")


if __name__ == "__main__":
    main()
