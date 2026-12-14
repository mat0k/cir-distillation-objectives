"""
Rebuild the fixed 40,000-triplet LaSCo training subset used by every run in the paper.

The subset is shipped as an ordered list of LaSCo query ids
(data/lasco_distill_subset_qids.txt). This script selects those triplets from the
official LaSCo training annotations, in that order, and writes
data/lasco/distill_subset.json. The order matters: every teacher cache
(scores, candidate and query embeddings) is aligned to it.

Usage:
    python scripts/build_distill_subset.py
"""

import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main(args: argparse.Namespace) -> None:
    out = PROJECT_ROOT / args.out
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} exists; pass --overwrite to rebuild it.")

    qids = [int(line) for line in (PROJECT_ROOT / args.qids).read_text().split()]
    triplets = json.load(open(PROJECT_ROOT / args.lasco_train, encoding="utf-8"))
    by_qid = {t["qid"]: t for t in triplets}

    missing = [q for q in qids if q not in by_qid]
    if missing:
        raise SystemExit(
            f"{len(missing)} of {len(qids)} subset qids are not in {args.lasco_train} "
            f"(first: {missing[:5]}). Check that it is the official LaSCo train split."
        )

    subset = [by_qid[q] for q in qids]
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(subset, f)
    print(f"Wrote {len(subset):,} triplets -> {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lasco_train", default="data/lasco/lasco_train.json")
    p.add_argument("--qids", default="data/lasco_distill_subset_qids.txt")
    p.add_argument("--out", default="data/lasco/distill_subset.json")
    p.add_argument("--overwrite", action="store_true")
    main(p.parse_args())
