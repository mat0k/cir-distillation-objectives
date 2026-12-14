"""
Rebuild the paper's ablation table (Table 6) from the training logs: seeds and
contrastive weight, for SP distillation from BGE-VL-MLLM-S1.

Every run is scored at the epoch selected by the paper rule (the one maximising the
mean of Fashion-IQ val avg R@10 and the CIRR val summary) and reported with the
table's metrics: Fashion-IQ R@5 and R@10, CIRR R@1 and R_s@1, all on the validation
splits. Runs that have not finished yet are listed as pending.

Output: results/rebuilt/table6_ablations.csv, to compare with results/table6_ablations.csv
"""

import csv
import json
import statistics
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT = PROJECT_ROOT / "results/rebuilt/table6_ablations.csv"

SEEDS = {
    "VISTA": ["results/bge_vl/distill_bge_vl_sp_w3000",
              "results/bge_vl/distill_bge_vl_sp_w3000_seed43",
              "results/bge_vl/distill_bge_vl_sp_w3000_seed44"],
    "MagicLens-B": ["results/magiclens/distill_magiclens_bge_vl_sp_w3000_ce0.1",
                    "results/magiclens/distill_magiclens_bge_vl_sp_w3000_ce0.1_seed43",
                    "results/magiclens/distill_magiclens_bge_vl_sp_w3000_ce0.1_seed44"],
}
LAMBDAS = [
    ("VISTA", 1.0, "results/bge_vl/distill_bge_vl_sp_w3000"),
    ("VISTA", 0.3, "results/bge_vl/distill_bge_vl_sp_w3000_ce0.3"),
    ("VISTA", 0.1, "results/bge_vl/distill_bge_vl_sp_w3000_ce0.1"),
    ("VISTA", 0.03, "results/bge_vl/distill_bge_vl_sp_w3000_ce0.03"),
    ("MagicLens-B", 1.0, "results/magiclens/distill_magiclens_bge_vl_sp_w3000"),
    ("MagicLens-B", 0.3, "results/magiclens/distill_magiclens_bge_vl_sp_w3000_ce0.3"),
    ("MagicLens-B", 0.1, "results/magiclens/distill_magiclens_bge_vl_sp_w3000_ce0.1"),
    ("MagicLens-B", 0.03, "results/magiclens/distill_magiclens_bge_vl_sp_w3000_ce0.03"),
]
def _selected(run: str):
    log = PROJECT_ROOT / run / "train_log.json"
    if not log.exists():
        return None
    epochs = [r for r in json.loads(log.read_text()) if r.get("eval")]
    if not epochs:
        return None
    best = max(epochs, key=lambda r: (r["eval"]["fashioniq_val_avg_recall_at10"]
                                      + r["eval"]["cirr_val_summary_average"]) / 2)
    e = best["eval"]
    return {"epoch": best["epoch"],
            "fiq_r5": e["fashioniq_val_avg_recall_at5"],
            "fiq_r10": e["fashioniq_val_avg_recall_at10"],
            "cirr_r1": e["cirr_val_global_recall_at1"],
            "cirr_rs1": e["cirr_val_subset_recall_at1"]}


METRICS = ("fiq_r5", "fiq_r10", "cirr_r1", "cirr_rs1")


def _row(block, setting, student, run, sel):
    return {"block": block, "setting": setting, "student": student,
            "epoch": sel["epoch"],
            **{k: round(sel[k], 2) for k in METRICS},
            "run_dir": run}


def main() -> None:
    rows, pending = [], []

    for student, runs in SEEDS.items():
        sels = [(r, _selected(r)) for r in runs]
        done = [(r, s) for r, s in sels if s]
        pending += [r for r, s in sels if not s]
        if len(done) < 2:
            continue
        agg = {}
        for key in METRICS:
            vals = [s[key] for _, s in done]
            agg[key] = f"{statistics.mean(vals):.2f}+-{statistics.stdev(vals):.2f}"
        rows.append({"block": "seeds", "setting": f"SP, {len(done)} runs", "student": student,
                     "epoch": "/".join(str(s["epoch"]) for _, s in done),
                     **agg, "run_dir": ";".join(r for r, _ in done)})

    for student, lam, run in LAMBDAS:
        sel = _selected(run)
        (rows.append(_row("lambda_con", f"lambda_con={lam:g}", student, run, sel))
         if sel else pending.append(run))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"{'block':11s} {'setting':18s} {'student':12s} {'FIQ R@5':>12s} {'FIQ R@10':>12s} {'CIRR R@1':>12s} {'R_s@1':>12s}")
    for r in rows:
        print(f"{r['block']:11s} {r['setting']:18s} {r['student']:12s} "
              + " ".join(f"{str(r[k]):>12s}" for k in METRICS))
    for p in pending:
        print(f"[pending] {p}")
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
