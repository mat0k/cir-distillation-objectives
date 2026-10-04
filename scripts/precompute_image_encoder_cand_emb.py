"""
Candidate (target) image embeddings over the 40K LaSCo subset, from an image
encoder that was never trained for composed retrieval.

Why: relation-based objectives (SP, RKD, CRD-P) consume only the teacher's
candidate embeddings — the teacher is never asked to answer a composed query.
So a plain image encoder is a valid teacher for them, and the control they need:
if SP from a plain encoder matches SP from a composed-retrieval teacher, the gain
is generic visual structure rather than composed-retrieval knowledge.

Encoders (all clean with respect to CIRR and Fashion-IQ):
    clip_b16      CLIP ViT-B/16, no composed-retrieval training  (~150M)
    clip_l14      CLIP ViT-L/14, no composed-retrieval training  (~428M)
    bge_vl_base   BGE-VL-Base, the SAME CLIP-B/16 architecture fine-tuned on
                  MegaPairs — the matched pair for clip_b16, isolating composed
                  retrieval training from encoder size.

Output is aligned to data/lasco/distill_subset.json order and L2-normalised, a
drop-in replacement for data/lasco/bge_vl_cand_emb.pt (SP is scale- and
dimension-agnostic, so the teacher's width need not match the student's).

Usage:
  python scripts/precompute_image_encoder_cand_emb.py --encoder clip_b16
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ENCODERS = {
    "clip_b16": {"hf": "openai/clip-vit-base-patch16", "out": "data/lasco/clip_b16_cand_emb.pt"},
    "clip_l14": {"hf": "openai/clip-vit-large-patch14", "out": "data/lasco/clip_l14_cand_emb.pt"},
    "bge_vl_base": {"hf": "models/BGE-VL-base", "out": "data/lasco/bge_vl_base_cand_emb.pt",
                    "trust_remote_code": True},
}


def _load(spec: dict, device: str):
    from transformers import AutoModel, CLIPImageProcessor

    path = spec["hf"]
    local = PROJECT_ROOT / path
    src = str(local) if local.exists() else path
    model = AutoModel.from_pretrained(src, trust_remote_code=spec.get("trust_remote_code", False))
    model.eval().to(device)
    return model, CLIPImageProcessor.from_pretrained(src)


@torch.no_grad()
def main(a) -> None:
    spec = ENCODERS[a.encoder]
    out = PROJECT_ROOT / (a.out or spec["out"])
    if out.exists() and not a.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to redo.")

    subset = json.load(open(PROJECT_ROOT / a.subset_path))
    images_dir = PROJECT_ROOT / a.images_dir
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, processor = _load(spec, device)
    print(f"encoder {a.encoder} ({spec['hf']}) on {device}; {len(subset):,} target images", flush=True)

    embs, n, t0 = [], len(subset), time.time()
    for s in range(0, n, a.batch_size):
        chunk = subset[s : s + a.batch_size]
        imgs = [Image.open(images_dir / t["target-image"][1]).convert("RGB") for t in chunk]
        px = processor(images=imgs, return_tensors="pt")["pixel_values"].to(device)
        embs.append(model.get_image_features(pixel_values=px).float().cpu())
        done = min(s + a.batch_size, n)
        if (s // a.batch_size) % 50 == 0 or done == n:
            rate = (time.time() - t0) / max(done, 1)
            print(f"  {done:,}/{n:,} | {1/rate:.1f} img/s | ETA {(n-done)*rate/60:.1f} min", flush=True)

    emb = torch.nn.functional.normalize(torch.cat(embs, 0), dim=-1)
    if emb.shape[0] != len(subset):
        raise RuntimeError(f"rows {emb.shape[0]} != subset {len(subset)}")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(emb, out)
    print(f"saved {tuple(emb.shape)} -> {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Candidate embeddings from a plain image encoder.")
    p.add_argument("--encoder", choices=sorted(ENCODERS), required=True)
    p.add_argument("--subset_path", default="data/lasco/distill_subset.json")
    p.add_argument("--images_dir", default="data/lasco/images")
    p.add_argument("--out", default=None)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--overwrite", action="store_true")
    main(p.parse_args())
