"""Paired per-image comparison of two full CDD-11 test evaluations (2,200 images).
usage: python scripts/paired_compare.py <A> <B> [metric]   each a tag in sev10d_v1/eval or sevdcpt/eval, or a .json path
metric: psnr (default) or a per-image field such as psnr_a / psnr_b / psnr_edge (evaluate_cdd11_full.py --regions)
(paths go through SEV10D_REMAP, so the same command works on the new server)
Prints A - B: overall mean difference with a bootstrap 95% CI, and the same per setting (200 images each),
so a setting whose CI excludes 0 is a real gain/loss, not noise."""
import json, sys, random, os
from collections import defaultdict



def remap(path):
    """SEV10D_REMAP="old=new[;old2=new2]" (same rules as sev10d.pack.remap; no cv2 / torch needed here)."""
    text = str(path)
    for item in os.environ.get("SEV10D_REMAP", "").replace(",", ";").split(";"):
        if "=" in item:
            old, new = (x.strip().rstrip("/") for x in item.split("=", 1))
            if old and (text == old or text.startswith(old + "/")):
                return new + text[len(old):]
    return text

DIRS = [remap(d) for d in ("/scratch/p26cs0003/krish/sev10d_v1/eval", "/scratch/p26cs0003/krish/sevdcpt/eval")]
SETTINGS = ["low", "haze", "rain", "snow", "low_haze", "low_rain", "low_snow", "haze_rain", "haze_snow",
            "low_haze_rain", "low_haze_snow"]


def load(t):
    path = remap(t) if t.endswith(".json") else next((f"{d}/{t}.json" for d in DIRS if os.path.exists(f"{d}/{t}.json")), None)
    if path is None:
        sys.exit(f"no evaluation {t} in {DIRS}")
    d = json.load(open(path))
    if "per_image" not in d:
        sys.exit(f"{path} has no per-image records: re-run the evaluation with the current evaluator")
    if isinstance(d["per_setting"], list):            # scripts/evaluate_cdd11_full.py format
        d["per_setting"] = {r["setting"]: r for r in d["per_setting"]}
    return d


def ci(diffs, rng, n=2000):
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n))
    return bs[int(0.025 * n)], bs[int(0.975 * n) - 1]


a, b = load(sys.argv[1]), load(sys.argv[2])
METRIC = sys.argv[3] if len(sys.argv) > 3 else "psnr"
pa, pb = ({r["id"]: r for r in d["per_image"]} for d in (a, b))
ids = sorted(i for i in set(pa) & set(pb) if pa[i].get(METRIC) is not None and pb[i].get(METRIC) is not None)
if not ids:
    sys.exit(f"no images with per-image '{METRIC}' in both evaluations")
if METRIC != "psnr":   # group means of this metric over the paired images
    for d, p in ((a, pa), (b, pb)):
        means = defaultdict(list)
        for i in ids:
            means[p[i]["group"]].append(p[i][METRIC])
        d["avg_psnr"] = sum(p[i][METRIC] for i in ids) / len(ids)
        d["per_setting"] = {k: {"psnr": sum(v) / len(v), "ssim": d["per_setting"].get(k, {}).get("ssim", 0.0)}
                            for k, v in means.items()}
    print(f"metric: {METRIC} (SSIM column is the whole-image SSIM)")
diffs = [pa[i][METRIC] - pb[i][METRIC] for i in ids]
rng = random.Random(0)
lo, hi = ci(diffs, rng)
m = sum(diffs) / len(diffs)
win = sum(x > 0 for x in diffs) / len(diffs)
print(f"{sys.argv[1]} vs {sys.argv[2]} on {len(ids)} test images: mean {a['avg_psnr']:.3f} vs {b['avg_psnr']:.3f}, "
      f"paired diff {m:+.3f} dB, 95% CI [{lo:+.3f}, {hi:+.3f}], {sys.argv[1]} better on {100*win:.1f}% of images")
g = defaultdict(list)
for i in ids:
    g[pa[i]["group"]].append(pa[i][METRIC] - pb[i][METRIC])
print(f"  {'setting':15s} {'A':>6s}    {'B':>6s}  {'A-B':>6s}  {'95% CI':>16s}  wins  SSIM A-B")
for k in [k for k in a["per_setting"] if g.get(k)]:   # CDD-11 settings, or any groups (e.g. composites)
    v = g[k]
    lo, hi = ci(v, rng)
    sig = "*" if lo > 0 or hi < 0 else " "
    print(f"  {k:15s} {a['per_setting'][k]['psnr']:6.2f} vs {b['per_setting'][k]['psnr']:6.2f}  {sum(v)/len(v):+.2f}{sig} "
          f"[{lo:+.2f}, {hi:+.2f}]  {100*sum(x > 0 for x in v)/len(v):3.0f}%  "
          f"{a['per_setting'][k]['ssim'] - b['per_setting'][k]['ssim']:+.4f}")
print("  * = 95% CI excludes 0")
