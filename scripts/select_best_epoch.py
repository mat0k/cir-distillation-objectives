"""
Print the epoch a run selects under the paper's rule, and its checkpoint path.

Rule: the epoch maximising the mean of Fashion-IQ val avg R@10 and the CIRR val
summary score. The same rule is used for every checkpoint in the paper.

Usage
-----
python scripts/select_best_epoch.py results/bge_vl_base/bgevlbase_lasco_contrastive
python scripts/select_best_epoch.py results/bge_vl_base/*        # several runs
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def report(run_dir: Path) -> None:
    log = run_dir / "train_log.json"
    if not log.exists():
        print(f"{run_dir.name:48s} no train_log.json")
        return
    epochs = [r for r in json.loads(log.read_text()) if r.get("eval")]
    if not epochs:
        print(f"{run_dir.name:48s} no evaluated epochs yet")
        return

    def score(r):
        e = r["eval"]
        return (e["fashioniq_val_avg_recall_at10"] + e["cirr_val_summary_average"]) / 2

    best = max(epochs, key=score)
    e = best["eval"]
    ckpts = sorted((run_dir / "checkpoints").glob(f"*epoch{best['epoch']:02d}.pth"))
    print(f"\n{run_dir.name}")
    print(f"  epochs evaluated : {len(epochs)}")
    print(f"  selected epoch   : {best['epoch']}  (selection score {score(best):.2f})")
    print(f"  FIQ R@10         : {e['fashioniq_val_avg_recall_at10']:.2f}")
    print(f"  CIRR R@1         : {e['cirr_val_global_recall_at1']:.2f}")
    print(f"  CIRR R_s@1       : {e['cirr_val_subset_recall_at1']:.2f}")
    print(f"  CIRR summary     : {e['cirr_val_summary_average']:.2f}")
    if ckpts:
        print(f"  checkpoint       : {ckpts[0].relative_to(PROJECT_ROOT)}")
    print("  per-epoch score  : " + " ".join(f"{r['epoch']}:{score(r):.2f}" for r in epochs))


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        sys.exit(1)
    for a in args:
        p = Path(a)
        report(p if p.is_absolute() else PROJECT_ROOT / p)
