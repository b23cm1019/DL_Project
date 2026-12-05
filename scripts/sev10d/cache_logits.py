#!/usr/bin/env python3
"""Cache RAW EncTap logits for the Plan B signal ablation (S0 = image vector, S1 = map).

One pass of the frozen EncTap Stage 2 analysis copy (scripts/sev10d/cache_conditions.AnalysisCopy: encoder tap
+ DecoderTapSeverityHead, full image reflect-padded to a multiple of 16) per CDD-11 image. Stored per image:
  logits     [T][K] inline  image-level logits (Plan B's condition format -> SeverityConditionedPairedDataset, S0)
  map        [pack, offset, nbytes]  zlib(float16 [T, K, ceil(H/8), ceil(W/8)])  map logits (S1)
  map_shape  [T, K, h, w]
Unlike cache_conditions.py (29 processed uint8 channels for the E-series), the logits are raw, so Plan B's
calibrator / gate / null path applies unchanged. Paths in the manifests stay this cluster's canonical paths;
every reader applies SEV10D_REMAP, so the same command works on another server.
Outputs (<out>/manifests): train_full.jsonl (13,013 CDD-11 train + carved-val pairs: Stage 3 training),
monitor.jsonl (20 carved-val TRAIN images per setting: in-training monitoring), test_full.jsonl (2,200 test).
"""
import argparse
import json
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from basicsr.utils.severity_full_analysis import cdd11_test_records, read_rgb_tensor  # noqa: E402
from cache_conditions import CDD_MANIFESTS, AnalysisCopy  # noqa: E402
from sev10d.pack import PackWriter, remap  # noqa: E402

ENCTAP = "/scratch/p26cs0003/krish/experiments/Sev10D_Stage2_CDD_Restormer_EncTap/models"


def annotate(model, rows, device, writer, pack_name, label):
    out, start = [], time.time()
    for n, row in enumerate(rows):
        image = read_rgb_tensor(row["lq_path"])[None].to(device)
        map_logits, image_logits = model(image)
        cells = map_logits.float().cpu().numpy().astype(np.float16)
        offset, nbytes = writer.add_bytes(zlib.compress(cells.tobytes(), 1))
        out.append({"id": row["id"], "setting": row["setting"], "lq_path": row["lq_path"], "gt_path": row["gt_path"],
                    "logits": [[round(v, 5) for v in r] for r in image_logits.float().cpu().tolist()],
                    "map": [pack_name, offset, nbytes], "map_shape": list(cells.shape)})
        if n % 1000 == 0:
            print(json.dumps({"split": label, "done": n, "of": len(rows),
                              "s_per_img": round((time.time() - start) / max(n, 1), 3)}), flush=True)
    return out


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="options/sev10d/stage2_cdd_restormer_enctap.yml", help="Stage 2 YAML")
    parser.add_argument("--generator", default=f"{ENCTAP}/net_g_latest.pth")
    parser.add_argument("--extractor", default=f"{ENCTAP}/net_extractor_latest.pth")
    parser.add_argument("--out", default="/scratch/p26cs0003/krish/sev10d_v1/stage3_cdd11_restormer_enctap_logits",
                        help="canonical (this cluster's) path; SEV10D_REMAP is applied when writing")
    parser.add_argument("--monitor-per-setting", type=int, default=20)
    parser.add_argument("--limit", type=int, default=0, help="debug: rows per split (written under <out>/debug)")
    args = parser.parse_args()

    canonical = Path(args.out) / ("debug" if args.limit else "")
    root = Path(remap(str(canonical)))
    if (root / "manifests/train_full.jsonl").exists():
        raise FileExistsError(f"{root} already cached; conditions are frozen provenance")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AnalysisCopy(args.config, args.generator, args.extractor).to(device)

    read = lambda p: [json.loads(line) for line in open(remap(str(p))) if line.strip()]  # noqa: E731
    carved = read(CDD_MANIFESTS / "val.jsonl")
    train_rows = read(CDD_MANIFESTS / "train.jsonl") + carved
    test_rows = cdd11_test_records()
    if args.limit:
        train_rows, test_rows = train_rows[:args.limit], test_rows[:args.limit]
    assert len({r["id"] for r in train_rows}) == len(train_rows), "duplicate training ids"
    assert not {r["gt_path"] for r in test_rows} & {r["gt_path"] for r in train_rows}, "test GT in training rows"

    start = time.time()
    splits = {}
    for split, rows in (("train", train_rows), ("test", test_rows)):
        writer = PackWriter(root / "packs" / f"{split}_maps.pack")
        splits[split] = annotate(model, rows, device, writer, str(canonical / "packs" / f"{split}_maps.pack"), split)
        writer.close()
    carved_ids = {r["id"] for r in carved}
    by_setting = defaultdict(list)
    for row in splits["train"]:
        if row["id"] in carved_ids:
            by_setting[row["setting"]].append(row)
    monitor = [r for s in sorted(by_setting)
               for r in sorted(by_setting[s], key=lambda r: r["id"])[:args.monitor_per_setting]]
    write_jsonl(root / "manifests" / "train_full.jsonl", splits["train"])
    write_jsonl(root / "manifests" / "monitor.jsonl", monitor)
    write_jsonl(root / "manifests" / "test_full.jsonl", splits["test"])
    report = {"config": args.config, "generator": args.generator, "extractor": args.extractor,
              "train_rows": len(splits["train"]), "monitor_rows": len(monitor), "test_rows": len(splits["test"]),
              "map_dtype": "float16 zlib", "map_cell_px": 8,
              "pack_bytes": {p.name: p.stat().st_size for p in sorted((root / "packs").glob("*.pack"))},
              "minutes": round((time.time() - start) / 60, 1)}
    (root / "condition_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
