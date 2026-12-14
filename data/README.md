# Data

No images or annotations are redistributed here. Each dataset is obtained from its own
source and placed under `data/` with the layout below; the paths in `configs/` assume it.

| Dataset | Used for | Layout expected |
|---|---|---|
| **LaSCo** | training (a fixed subset of 40,000 of its 359,268 training triplets) | `data/lasco/lasco_train.json`, `lasco_val.json`, `lasco_val_corpus.json`, `images/` (COCO train2014 and val2014) |
| **Fashion-IQ** | evaluation, validation split | `data/fashioniq/captions/`, `image_splits/`, `images/` |
| **CIRR** | evaluation, validation split and test server | `data/cirr/captions/`, `image_splits/`, `images/` |
| **CIRCO** | evaluation, test server (COCO unlabeled2017 gallery) | `data/circo/annotations/`, `images/` |

LaSCo and CIRCO reuse COCO images, so the COCO downloads can be shared between them.

## The 40K training subset

`data/lasco_distill_subset_qids.txt` lists the LaSCo query ids of the training subset,
in order. Every run and every teacher cache is aligned to this order. Rebuild the subset
from the official LaSCo training annotations with

```bash
python scripts/build_distill_subset.py      # -> data/lasco/distill_subset.json
```

## Derived files

Produced by the precompute scripts (see the main README), not downloaded:

| File | Produced by | Used by |
|---|---|---|
| `data/lasco/distill_subset.json` | `scripts/build_distill_subset.py` | every training run |
| `data/lasco/bge_vl_cand_emb.pt` | `scripts/precompute_bge_vl_cand_emb.py` | feature- and relation-based objectives |
| `data/lasco/bge_vl_query_emb.pt`, `teacher_scores_bge_vl.json` | `scripts/precompute_bge_vl_scores.py` | response-based objectives; feature regression (query side) |
| `data/lasco/teacher_scores_qwen.json` | `scripts/precompute_teacher_scores.py` | Qwen3-VL-Reranker teacher (Table 5) |
| `data/lasco/teacher_scores_lamra.json` | `scripts/precompute_teacher_scores_lamra.py` | LamRA-Rank teacher (Table 5) |
| `data/lasco/teacher_scores_lamra_ret.json`, `lamra_ret_{cand,query}_emb.pt` | `scripts/precompute_teacher_scores_lamra_ret.py` | LamRA-Ret teacher (Table 5) |
| `data/lasco/{clip_b16,clip_l14,bge_vl_base}_cand_emb.pt` | `scripts/precompute_image_encoder_cand_emb.py` | image-encoder teacher control (Table 5) |
