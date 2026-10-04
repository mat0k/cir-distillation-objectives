# Structure over Scores: Comparing Distillation Objectives for Label-Free Composed Image Retrieval

Code for the paper. Everything here trains or evaluates a **compact composed image
retrieval (CIR) student** distilled from a large teacher **without any labels from the
evaluation benchmarks**: training uses LaSCo only, and the teacher's supervision is
computed offline, so the teacher never runs at inference.

The paper asks three questions, and this repository contains the code behind each:

| | Question | Where |
|---|---|---|
| RQ1 | Does distillation without target-domain labels improve compact retrievers? | `scripts/train_retriever.py`, `scripts/generate_*_submission.py` |
| RQ2 | What kind of teacher knowledge does the student absorb? | the nine objectives in `src/training/trainer.py` |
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
`src/retrievers/vista_retriever.py` and `src/retrievers/bge_vl_clip_retriever.py`
(additional students), `src/rerankers/` (reranker teachers).

## The three families of objective

![The three families of distillation objective](figures/fig2_objective_families.png)

*Figure 2 of the paper.* Response-based objectives match the teacher's **scores** over a
pool of candidates; feature-based objectives match **each item's position** in the
teacher's space, through a projection; relation-based objectives match only the
**arrangement of items**, which no rotation or rescaling of either space changes.

All nine are implemented in `src/training/trainer.py` and selected by
`distillation.loss` in a config:

| Family | Objectives | Config examples |
|---|---|---|
| Response | MarginMSE, KL, ListMLE, CE+MSE | `lasco_distill_bge_vl_{mse,kl,listmle,ce_mse}.yaml` |
| Feature | feature regression, CRD-N | `lasco_distill_bge_vl_{feature,crd}.yaml` |
| Relation | SP, RKD, CRD-P | `lasco_distill_bge_vl_{sp_w3000,rkd_bs128,crd_p}.yaml` |

Relation-based objectives read only the teacher's **candidate embeddings**, never its
answer to a composed query. That is why a plain image encoder can serve as their teacher,
which the paper uses as a control (`configs/training/lasco_distill_teacher_*_sp.yaml`).

## Layout

```
src/retrievers/        students: MagicLens-B (PyTorch port), VISTA, BGE-VL-base
src/rerankers/         reranker teachers (Qwen3-VL, LamRA-Rank)
src/datasets/          LaSCo training sets, one per supervision type
src/training/          trainer with all nine objectives and the freeze strategies
src/evaluation/        Fashion-IQ, CIRR, CIRCO and LaSCo-val evaluation
configs/training/      one file per run reported in the paper
configs/distillation/  teacher-supervision precomputation
results/               the CSVs behind the tables in the paper
```

## Reproducing a run

1. **Data** — see [`data/README.md`](data/README.md) for LaSCo, Fashion-IQ, CIRR and CIRCO.
2. **Teacher supervision**, computed once per teacher:

   ```bash
   python scripts/precompute_bge_vl_scores.py              # scores over candidate pools
   python scripts/precompute_bge_vl_cand_emb.py            # candidate embeddings
   python scripts/build_relation_groups.py                 # groups for relation objectives
   python scripts/precompute_image_encoder_cand_emb.py --encoder clip_b16   # teacher control
   ```

3. **Train**, one config per row of the paper's tables:

   ```bash
   python scripts/train_retriever.py --config configs/training/lasco_distill_magiclens_bge_vl_sp_w3000_ce0.1.yaml
   python scripts/train_retriever.py --config configs/training/lasco_distill_bge_vl_sp_w3000.yaml
   ```

   Seeds are overridden on the command line (`--seed 43 --run_name <name>`), and
   `--init_checkpoint` starts a run from an existing checkpoint. Each run writes
   per-epoch Fashion-IQ and CIRR validation scores to `<output_dir>/train_log.json`.

4. **Select and evaluate.** One epoch per run is selected on the validation splits, by the
   mean of Fashion-IQ R@10 and the CIRR summary score; no test split is used for any
   decision.

   ```bash
   python scripts/select_best_epoch.py results/<run>          # the selection rule
   python scripts/generate_cirr_test_submission.py --only <run>
   python scripts/generate_circo_test_submission.py --only <run>
   ```

5. **Rebuild the tables:**

   ```bash
   python scripts/summarize_ablations.py        # seeds and contrastive weight
   python scripts/compare_lasco_selection.py    # checkpoint-selection comparison
   ```

## Students

| Student | Backbone | Params | Trained | Role in the paper |
|---|---|---|---|---|
| MagicLens-B | CLIP-B/16 + fusion stack | 166M | fusion stack (16.8M, 10%) | main student |
| VISTA | EVA-CLIP-B/16 + BGE-base | 196M | top 3 BGE layers + visual projection (21.9M, 11%) | second retriever, checks the observations hold |
| BGE-VL-base | CLIP-B/16 | 149M | top blocks of both towers (21.1M, 14%) | boundary case: trained on the teacher's own corpus |

MagicLens is released only in JAX; `scripts/convert_magiclens_weights.py` converts the
released checkpoint to PyTorch and `scripts/check_magiclens_parity.py` verifies that the
embeddings match the original to a cosine similarity of 1.000.

## Efficiency

Distillation changes only the weights, so a distilled student has exactly the cost of its
backbone. `scripts/benchmark_efficiency.py` measures parameters, GFLOPs, latency and index
size for both arms; `scripts/benchmark_teacher_flops.py` does the same for the teacher,
which runs only during the offline precomputation.

## Requirements

`pip install -r requirements.txt`, one GPU. Training a student takes a few hours on one
A100 partition; the teacher precomputation is the only step needing a large GPU.
