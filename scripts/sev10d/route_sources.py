#!/usr/bin/env python3
"""Phase 2.5: CLIP scene routing of the screened pool (same model/prompts as the LSDIR routing,
prompt version lsdir_route_v1), so weather is only rendered on outdoor scenes.

Input  sources/pool_screened.jsonl ; output sources/pool_routed.jsonl (+ summary).
Run inside the isolated routing venv (open_clip) on one GPU.
"""
import argparse
import json
import os
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROUTE_PROMPTS = {   # identical to scripts/route_lsdir_sources_clip.py (lsdir_route_v1)
    "outdoor_weather": [
        "a natural outdoor photograph of a road or street",
        "a natural outdoor photograph of a city exterior",
        "a natural outdoor landscape photograph",
        "a natural outdoor photograph of a forest, mountain, field, beach, or open sky",
    ],
    "natural_lowlight": [
        "a natural photograph of an indoor room",
        "a natural photograph of a nighttime outdoor scene",
        "a natural photograph of a person or object in a real scene",
    ],
    "reject": [
        "a poster, advertisement, flyer, or product graphic",
        "a screenshot, document, slide, chart, or text-heavy image",
        "a logo, icon, collage, comic, illustration, or drawing",
    ],
}
ROUTES = tuple(ROUTE_PROMPTS)
# Binary scene-location decision used for WEATHER eligibility (an outdoor portrait or animal photo can
# receive rain/snow/haze; an indoor room cannot). Version sev10d_outdoor_v1.
LOCATION_PROMPTS = {
    "outdoor": ["a photo taken outdoors", "an outdoor scene with the sky visible",
                "a photograph of a street, building exterior, landscape, or nature outdoors"],
    "indoor": ["a photo taken indoors", "a photograph of the inside of a room or building",
               "an indoor close-up photograph of an object on a table"],
}


class Images(Dataset):
    def __init__(self, rows, preprocess):
        self.rows, self.preprocess = rows, preprocess

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        with Image.open(self.rows[i]["path"]) as im:
            return self.preprocess(im.convert("RGB")), i


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/scratch/p26cs0003/krish/sev10d_v1"))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    import open_clip

    src = args.root / "sources"
    rows = [json.loads(l) for l in (src / "pool_screened.jsonl").open()]
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    model = model.cuda().eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    texts, spans = [], {}
    for route, prompts in {**ROUTE_PROMPTS, **LOCATION_PROMPTS}.items():
        spans[route] = slice(len(texts), len(texts) + len(prompts))
        texts += prompts
    with torch.inference_mode():
        tf = torch.nn.functional.normalize(model.encode_text(tokenizer(texts).cuda()), dim=-1)
        protos = torch.stack([torch.nn.functional.normalize(tf[spans[r]].mean(0), dim=-1)
                              for r in ROUTES + ("outdoor", "indoor")])
    loader = DataLoader(Images(rows, preprocess), batch_size=args.batch_size, num_workers=args.workers, pin_memory=True)
    out = src / "pool_routed.jsonl"
    partial = out.with_suffix(".jsonl.partial")
    counts = Counter()
    with partial.open("w") as handle, torch.inference_mode():
        for images, idx in loader:
            with torch.autocast("cuda"):
                sims = (torch.nn.functional.normalize(model.encode_image(images.cuda(non_blocking=True)), dim=-1)
                        @ protos.T).float().cpu()
            for row_i, i in enumerate(idx.tolist()):
                s = sims[row_i].tolist()
                order = sorted(range(len(ROUTES)), key=lambda k: s[k], reverse=True)
                outdoor_margin = s[len(ROUTES)] - s[len(ROUTES) + 1]
                rec = dict(rows[i], route=ROUTES[order[0]], route_margin=round(s[order[0]] - s[order[1]], 6),
                           route_scores={r: round(s[k], 6) for k, r in enumerate(ROUTES)}, route_prompt_version="lsdir_route_v1",
                           outdoor=bool(outdoor_margin > 0), outdoor_margin=round(outdoor_margin, 6),
                           location_prompt_version="sev10d_outdoor_v1")
                handle.write(json.dumps(rec, sort_keys=True) + "\n")
                counts[(rows[i]["dataset"], ROUTES[order[0]])] += 1
                counts[(rows[i]["dataset"], "outdoor" if outdoor_margin > 0 else "indoor")] += 1
    os.replace(partial, out)
    summary = {}
    for (d, r), n in sorted(counts.items()):
        summary.setdefault(d, {})[r] = n
    (src / "pool_routed_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
