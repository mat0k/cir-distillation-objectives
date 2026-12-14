# Structure over Scores: Comparing Distillation Objectives for Label-Free Composed Image Retrieval

Hassan Maatouk, Federico D'Asaro, Juan Jose Marquez, Giuseppe Rizzo — ECIR 2027

Code for the paper. Everything here trains or evaluates a **compact composed image
retrieval (CIR) student** distilled from a large teacher **without any labels from the
evaluation benchmarks**: training uses LaSCo only, and the teacher's supervision is
computed offline, so the teacher never runs at inference.

The paper asks three questions, and this repository contains the code behind each:

| | Question | Where |
|---|---|---|
| RQ1 | Does distillation without target-domain labels improve compact retrievers? | `scripts/train_retriever.py`, `scripts/generate_*_submission.py` |
| RQ2 | What kind of teacher knowledge does the student absorb? | the objectives in `src/training/trainer.py` |
| RQ3 | Do the teacher's architecture, training and accuracy matter? | `configs/distillation/`, `scripts/precompute_*` |

## What is distilled, and into what

![The student and what each teacher exposes](figures/fig1_student_and_teachers.png)

*Figure 1 of the paper.* **(a)** The student is a dual encoder: candidate images are
embedded once into a gallery index, and ranking is a single matrix product against the
query embedding. Only about 10% of its parameters are trained, and distillation changes
weights alone, so a distilled student costs exactly what its backbone costs.
**(b)** A cross-encoder reranker returns one score per query–candidate pair, whereas a
dual-encoder retriever exposes an embedding space. That difference decides which
objectives a teacher can supervise, and it is why rerankers appear only in the
response-based column of the paper's teacher study.

Implementations: `src/retrievers/magiclens_retriever.py` (main student),
`src/retrievers/vista_retriever.py` (second student), `src/retrievers/bge_vl_clip_retriever.py`
(BGE-VL-base, the boundary case), `src/rerankers/` (reranker teachers).

## The three families of objective

![The three families of distillation objective](figures/fig2_objective_families.png)

*Figure 2 of the paper.* Response-based objectives match the teacher's **scores** over a
pool of candidates; feature-based objectives match **each item's position** in the
teacher's space, through a projection; relation-based objectives match only the
**arrangement of items**, which no rotation or rescaling of either space changes.

The eight objectives are implemented in `src/training/trainer.py` and selected by
`distillation.loss` in a config:

| Family | Objective | `distillation.loss` |
|---|---|---|
| Response | MarginMSE, KL, ListMLE | `margin_mse`, `kl_div`, `list_mle` |
| Response | CE+MSE (MarginMSE with the contrastive term kept) | `combined` |
| Feature | feature regression, CRD-N | `feature`, `crd` (identity student head) |
| Relation | SP, RKD, CRD-P | `sp`, `rkd`, `crd` (projected student head) |

Relation-based objectives read only the teacher's **candidate embeddings**, never its
answer to a composed query. That is why a plain image encoder can serve as their teacher,
which the paper uses as a control (`configs/training/lasco_distill_teacher_*_sp.yaml`).

## Layout

```
src/retrievers/        students: MagicLens-B (PyTorch port), VISTA, BGE-VL-base; teacher retrievers
src/rerankers/         reranker teachers (Qwen3-VL-Reranker, LamRA-Rank)
src/datasets/          LaSCo training sets and the Fashion-IQ / CIRR / CIRCO readers
src/training/          trainer with every objective and the freeze strategies
src/evaluation/        Fashion-IQ, CIRR, CIRCO and LaSCo-val evaluation
configs/training/      one file per run reported in the paper
configs/distillation/  teacher-supervision precomputation for the RQ3 teachers
results/               one CSV per results table of the paper, naming the config behind each row
```

## Setup

```bash
pip install -r requirements.txt
```

Datasets go under `data/` as described in [`data/README.md`](data/README.md). Model
weights go under `models/`; none are included here.

| Path under `models/` | Role | Source |
|---|---|---|
| `magiclens/magic_lens_clip_base.pkl` | MagicLens-B student (JAX) | [google-deepmind/magiclens](https://github.com/google-deepmind/magiclens) (model download) |
| `Visualized_BGE/Visualized_base_en_v1.5.pth` | VISTA student | [BAAI/bge-visualized](https://huggingface.co/BAAI/bge-visualized) |
| `BGE-VL-base/` | BGE-VL-base student; image-encoder teacher control | [BAAI/BGE-VL-base](https://huggingface.co/BAAI/BGE-VL-base) |
| `BGE-VL-MLLM-S1/` | main teacher | [BAAI/BGE-VL-MLLM-S1](https://huggingface.co/BAAI/BGE-VL-MLLM-S1) |
| `LamRA-Ret-Qwen2.5VL-7b/` | RQ3 teacher | [code-kunkun/LamRA-Ret-Qwen2.5VL-7b](https://huggingface.co/code-kunkun/LamRA-Ret-Qwen2.5VL-7b) |
| `LamRA-Rank-Qwen2.5VL-7b/` | RQ3 teacher | [code-kunkun/LamRA-Rank-Qwen2.5VL-7b](https://huggingface.co/code-kunkun/LamRA-Rank-Qwen2.5VL-7b) |
| `Qwen3-VL-Reranker-2B/` | RQ3 teacher | [Qwen/Qwen3-VL-Reranker-2B](https://huggingface.co/Qwen/Qwen3-VL-Reranker-2B) |

VISTA's text tower (`BAAI/bge-base-en-v1.5`) and the CLIP ViT-B/16 and ViT-L/14 teachers
of the control are fetched from the Hugging Face Hub by name.

MagicLens is released only in JAX. Convert the checkpoint once:

```bash
python scripts/convert_magiclens_weights.py \
    --checkpoint models/magiclens/magic_lens_clip_base.pkl --model-size base \
    --output models/magiclens/magic_lens_clip_base.pt
```

`scripts/check_magiclens_parity.py` verifies the port against the original JAX model
(embeddings match to a cosine similarity of 1.000); its docstring gives the steps.

## Reproducing the paper

**1. Training subset.** Every run uses the same 40,000 LaSCo triplets:

```bash
python scripts/build_distill_subset.py
```

**2. Teacher supervision**, computed once per teacher, in this order:

```bash
# BGE-VL-MLLM-S1, the teacher of every experiment
python scripts/precompute_bge_vl_cand_emb.py      # candidate embeddings (feature, relation)
python scripts/precompute_bge_vl_scores.py        # query embeddings and pool scores (response)

# RQ3 teachers (Table 5)
python scripts/precompute_teacher_scores_lamra_ret.py   # LamRA-Ret: scores and embeddings
python scripts/precompute_teacher_scores_lamra.py       # LamRA-Rank: scores
python scripts/precompute_teacher_scores.py             # Qwen3-VL-Reranker-2B: scores
python scripts/precompute_image_encoder_cand_emb.py --encoder clip_b16      # teacher control
python scripts/precompute_image_encoder_cand_emb.py --encoder clip_l14
python scripts/precompute_image_encoder_cand_emb.py --encoder bge_vl_base
```

**3. Train.** VISTA is distilled from its contrastive checkpoint, so run that first;
MagicLens-B and BGE-VL-base start from their released weights.

```bash
python scripts/train_retriever.py --config configs/training/lasco_finetune_v2.yaml   # VISTA contrastive FT
python scripts/train_retriever.py --config configs/training/lasco_distill_bge_vl_sp_w3000.yaml
python scripts/train_retriever.py --config configs/training/lasco_distill_magiclens_bge_vl_sp_ce0.1.yaml
```

Configs named `lasco_distill_bge_vl_*` train VISTA, `lasco_distill_magiclens_*` MagicLens-B
and `lasco_distill_bgevlbase_*` BGE-VL-base; the CSVs in `results/` give the config of
every row. Seeds are overridden on the command line (`--seed 43 --run_name <name>`).
Each run writes per-epoch Fashion-IQ and CIRR validation scores to
`<root_dir>/<run_name>/train_log.json`.

**4. Select the epoch.** The paper's rule picks the epoch maximising the mean of
Fashion-IQ R@10 and the CIRR summary score, on the validation splits; no test split
informs any decision.

```bash
python scripts/select_best_epoch.py results/bge_vl/distill_bge_vl_sp_w3000
```

**5. Zero-shot rows**, before any training:

```bash
python scripts/run_baseline.py --model_name_or_path BAAI/bge-base-en-v1.5 \
    --checkpoint_path models/Visualized_BGE/Visualized_base_en_v1.5.pth           # VISTA
python scripts/run_baseline.py --model_name_or_path base \
    --retriever_module src.retrievers.magiclens_retriever --retriever_class MagicLensRetriever \
    --checkpoint_path models/magiclens/magic_lens_clip_base.pt                     # MagicLens-B
python scripts/eval_bge_vl.py --dataset both        # BGE-VL-MLLM-S1 alone (Table 5)
python scripts/eval_lamra_ret.py --dataset both     # LamRA-Ret alone (Table 5)
```

**6. Test servers.** CIRR test numbers (Tables 1 and 4) and CIRCO test numbers (Table 1)
come from the official servers. The selected checkpoints are registered in `MODELS` in
`scripts/generate_cirr_test_submission.py` (CIRR) and `scripts/run_circo_eval.py` (CIRCO):

```bash
python scripts/generate_cirr_test_submission.py --only magiclens_sp_ce0.1_ep1
python scripts/generate_circo_test_submission.py --only magiclens_sp_ce0.1_ep1
```

**7. Ablations and checkpoint selection.**

```bash
python scripts/summarize_ablations.py      # Table 6, from the training logs
python scripts/eval_lasco_val_sweep.py --student vista --zero_shot --runs <run dirs>
python scripts/compare_lasco_selection.py  # selecting on LaSCo val instead (Sect. 4)
```

## Students

| Student | Backbone | Params | Trained | Role in the paper |
|---|---|---|---|---|
| MagicLens-B | CLIP-B/16 + fusion stack | 166M | fusion stack (16.8M, 10%) | main student |
| VISTA | EVA-CLIP-B/16 + BGE-base | 196M | top 3 BGE layers + visual projection (21.9M, 11%) | second student, sharing no backbone or pretraining data |
| BGE-VL-base | CLIP-B/16 | 149M | top blocks of both towers (21.1M, 14%) | boundary case: trained on the teacher's own corpus |

All runs use one A100 partition (MIG 3g.40gb); the teacher precomputation is the only
step needing a large GPU.

## Results

`results/` holds one CSV per results table of the paper: Table 1 (main results),
Table 3 (inference cost), Table 4 (objectives), Table 5 (teachers) and Table 6
(ablations). Fashion-IQ is always the validation split. CIRR and CIRCO come from the
official test servers in Tables 1 and 4, and from the validation split in Tables 5
and 6.
