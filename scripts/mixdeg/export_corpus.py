#!/usr/bin/env python3
"""Export the rendered training corpus (Sev10D packs) to plain PNG files + the manifests every method trains on.

Input: a corpus root built by build_plan / render_plan / finalize_render (data/manifests/{train,val}.jsonl).
The PNG bytes are copied out of the packs unchanged (no re-encoding):
  <out>/train/lq/<plan_id>.png, <out>/train/gt/<scene_id>.png (the clean working copy, one per scene)
  <out>/val/...  (the same for the validation subset)
  <out>/manifests/train.jsonl   all training renders
  <out>/manifests/val.jsonl     --val_per_setting renders per composition of the val split (monitoring only;
                                rows flagged monitor: true for scripts/sev10d/cache_logits.py)
Row: {id, setting (mixdeg/settings.py name), lq_path, gt_path, scene_id, dataset, composition,
      active_degradations, severity_bins, render_seed, monitor?}. All renders of one scene share gt_path, which is
what our Stage 3 same-scene CutMix pairs on.
  python scripts/mixdeg/export_corpus.py --corpus $C --out $R --workers 16
"""
import argparse
import hashlib
import json
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mixdeg.settings import setting_name  # noqa: E402
from sev10d.pack import PackReader, remap  # noqa: E402

_READER = None


def write_bytes(job):
    global _READER
    _READER = _READER or PackReader()
    ref, path = job
    path = Path(path)
    if path.exists():
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.png")
    tmp.write_bytes(_READER.read_bytes(*ref))
    tmp.replace(path)
    return 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val_per_setting", type=int, default=6)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    corpus, out = Path(remap(args.corpus)), Path(args.out)
    summary = {}
    for split in ("train", "val"):
        recs = [json.loads(l) for l in (corpus / "data/manifests" / f"{split}.jsonl").open() if l.strip()]
        if split == "val":                       # fixed subset: first N per composition in plan order
            seen, keep = defaultdict(int), []
            for r in recs:
                if seen[r["composition"]] < args.val_per_setting:
                    seen[r["composition"]] += 1
                    keep.append(r)
            recs = keep
        jobs, rows, scenes = [], [], {}
        for r in recs:
            lq = out / split / "lq" / f"{r['plan_id']}.png"
            gt = out / split / "gt" / f"{r['scene_id']}.png"
            jobs.append(([r["image_pack"], r["image_offset"], r["image_nbytes"]], str(lq)))
            if r["scene_id"] not in scenes:
                scenes[r["scene_id"]] = r["source_image"]
                jobs.append((r["source_image"], str(gt)))
            elif scenes[r["scene_id"]] != r["source_image"]:
                raise SystemExit(f"scene {r['scene_id']} has two different clean images")
            row = {"id": r["plan_id"], "setting": setting_name(r["active_degradations"]), "lq_path": str(lq),
                   "gt_path": str(gt), "scene_id": r["scene_id"], "dataset": r["dataset"],
                   "composition": r["composition"], "active_degradations": r["active_degradations"],
                   "severity_bins": r["severity_bins"], "render_seed": r["render_seed"]}
            if split == "val":
                row["monitor"] = True
            rows.append(row)
        with Pool(args.workers) as pool:
            written = sum(pool.imap_unordered(write_bytes, jobs, chunksize=64))
        man = out / "manifests" / f"{split}.jsonl"
        man.parent.mkdir(parents=True, exist_ok=True)
        man.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
        summary[split] = {"rows": len(rows), "scenes": len(scenes), "files_written": written,
                          "settings": len({r["setting"] for r in rows}),
                          "renders_per_scene_mean": round(float(np.mean(
                              np.unique([r["scene_id"] for r in rows], return_counts=True)[1])), 2),
                          "manifest_sha256": hashlib.sha256(man.read_bytes()).hexdigest()}
        print(json.dumps({split: summary[split]}), flush=True)
    (out / "corpus_export_summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
