#!/usr/bin/env python3
"""Cache Stage 3 conditions from the frozen Sev10D Stage 2 analysis copy (its configured tap + dense head).

Each FULL CDD-11 image (padded to a multiple of 16, as at test time) goes once through the analysis
copy; the map is cropped back to the image's ceil(H/8) x ceil(W/8) cells. Stored per image:
  cond   uint8 [29, h, w]  28 presence-weighted severity channels (p(bin 1..3) for the 9 ordinal types in
                           sev10d.types.TYPES order, presence 1 - p(bin 0) for mosaic) + normalised entropy
  global float [28]        the same 28 values from the image-level logits
Outputs (<out>/manifests):
  train_full.jsonl  all 13,013 CDD-11 training pairs (train + carved-val manifests) -- Stage 3 training
  monitor.jsonl     20 carved-val (TRAIN split) images per setting -- in-training monitoring only
  test_full.jsonl   2,200 official test pairs -- final evaluation only (never used during training)
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from basicsr.archs import build_network  # noqa: E402
from basicsr.archs.decoder_tap_severity_head_arch import tap_features  # noqa: E402
from basicsr.utils.severity_full_analysis import cdd11_test_records, load_state, read_rgb_tensor  # noqa: E402
from sev10d.pack import PackWriter, remap, remap_text  # noqa: E402
from sev10d.types import TYPES  # noqa: E402
import zlib  # noqa: E402

CDD_MANIFESTS = Path("/scratch/p26cs0003/krish/stage0_official_r4_improved/manifests")
PRESENCE_ONLY = ("mosaic",)


def condition_channels(logits):
    """logits [T, K, ...] -> (28 channels [28, ...], normalised entropy [...]) in TYPES order."""
    p = logits.softmax(1)
    chans = []
    for t, name in enumerate(TYPES):
        chans.extend([1.0 - p[t, 0]] if name in PRESENCE_ONLY else [p[t, 1], p[t, 2], p[t, 3]])
    entropy = -(p.clamp_min(1e-8).log() * p).sum(1) / np.log(p.shape[1])
    return torch.stack(chans), entropy.mean(0)


class AnalysisCopy(torch.nn.Module):
    def __init__(self, config, generator, extractor):
        super().__init__()
        opt = yaml.safe_load(remap_text(open(config).read()))
        self.trunk = build_network(opt["network_g"])
        self.head = build_network(opt["network_extractor"])
        self.tap = opt.get("analysis_tap", "decoder")
        if opt.get("train", {}).get("fused_layernorm", False):       # speed only, same math
            from basicsr.archs.restormer_arch import enable_fused_layernorm
            enable_fused_layernorm(self.trunk)
        self.trunk.load_state_dict(load_state(generator), strict=True)
        self.head.load_state_dict(load_state(extractor), strict=True)
        self.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward(self, image):
        h, w = image.shape[-2:]
        image = F.pad(image, (0, (-w) % 16, 0, (-h) % 16), mode="reflect")
        map_logits, image_logits = self.head(tap_features(self.trunk, image, self.tap))
        return map_logits[0, :, :, :-(-h // 8), :-(-w // 8)], image_logits[0]


def annotate(model, rows, device, writer, label):
    out, start = [], time.time()
    for n, row in enumerate(rows):
        image = read_rgb_tensor(remap(row["lq_path"]))[None].to(device)
        map_logits, image_logits = model(image)
        chans, entropy = condition_channels(map_logits.float())
        cond = torch.cat([chans, entropy[None]]).clamp(0, 1).mul(255).round().byte().cpu().numpy()
        offset, nbytes = writer.add_bytes(zlib.compress(cond.tobytes(), 6))
        glob, _ = condition_channels(image_logits.float())
        out.append({"id": row["id"], "setting": row["setting"], "lq_path": row["lq_path"], "gt_path": row["gt_path"],
                    "cond": [str(writer.path.resolve()), offset, nbytes], "cond_shape": list(cond.shape),
                    "global": [round(float(v), 5) for v in glob]})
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
    parser.add_argument("--config", default="options/sev10d/stage2_cdd_nafnet.yml", help="Stage 2 YAML (networks)")
    parser.add_argument("--generator", default="/scratch/p26cs0003/krish/experiments/Sev10D_Stage2_CDD_NAFNet/models/net_g_latest.pth")
    parser.add_argument("--extractor", default="/scratch/p26cs0003/krish/experiments/Sev10D_Stage2_CDD_NAFNet/models/net_extractor_latest.pth")
    parser.add_argument("--out", type=Path, default=Path("/scratch/p26cs0003/krish/sev10d_v1/stage3_cdd11"))
    parser.add_argument("--monitor-per-setting", type=int, default=20)
    parser.add_argument("--limit", type=int, default=0, help="debug: rows per split")
    args = parser.parse_args()
    if (args.out / "manifests/train_full.jsonl").exists() and not args.limit:
        raise FileExistsError(f"{args.out} already cached; conditions are frozen provenance")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AnalysisCopy(args.config, args.generator, args.extractor).to(device)

    read = lambda p: [json.loads(remap_text(l)) for l in open(remap(p)) if l.strip()]  # noqa: E731
    carved = read(CDD_MANIFESTS / "val.jsonl")
    train_rows = read(CDD_MANIFESTS / "train.jsonl") + carved
    test_rows = cdd11_test_records(remap("/scratch/p26cs0003/krish/datasets/CDD11/test"))
    if args.limit:
        train_rows, test_rows = train_rows[:args.limit], test_rows[:args.limit]
    assert len({r["id"] for r in train_rows}) == len(train_rows), "duplicate training ids"
    test_ids = {r["gt_path"] for r in test_rows}
    assert not test_ids & {r["gt_path"] for r in train_rows}, "test GT appears in training rows"

    sub = "debug" if args.limit else ""
    packs = args.out / sub / "packs"
    tw, ew = PackWriter(packs / "train.pack"), PackWriter(packs / "test.pack")
    train = annotate(model, train_rows, device, tw, "train")
    tw.close()
    test = annotate(model, test_rows, device, ew, "test")
    ew.close()
    carved_ids = {r["id"] for r in carved}
    by_setting = defaultdict(list)
    for row in train:
        if row["id"] in carved_ids:
            by_setting[row["setting"]].append(row)
    monitor = [r for s in sorted(by_setting) for r in sorted(by_setting[s], key=lambda r: r["id"])[:args.monitor_per_setting]]
    man = args.out / sub / "manifests"
    write_jsonl(man / "train_full.jsonl", train)
    write_jsonl(man / "monitor.jsonl", monitor)
    write_jsonl(man / "test_full.jsonl", test)
    report = {"config": args.config, "generator": args.generator, "extractor": args.extractor,
              "train_rows": len(train), "monitor_rows": len(monitor), "test_rows": len(test),
              "channels": [f"{t}:{k}" for t in TYPES for k in (["presence"] if t in PRESENCE_ONLY else ["b1", "b2", "b3"])]
              + ["entropy"]}
    (args.out / sub / "condition_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
