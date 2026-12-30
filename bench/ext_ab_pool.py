#!/usr/bin/env python3
"""Pools several `bench/ext_ab.py` runs of one pair of versions (different seeds) into one result.

    bench/ext_ab_pool.py OUT.json RUN_DIR [RUN_DIR ...]

A block is one opening of one run. Two seeds can draw the same opening; merged into one block, its games would weigh half as
much as the others (exp 0351: +7.03 merged, +6.83 with every game weighted alike).
Python 3 standard library only.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ext_ab


def pool(runs):
    """`runs`: [{"base": (log text, PGN text), "cand": ...}], one per seed."""
    counts, scores = {"base": [0, 0, 0], "cand": [0, 0, 0]}, {"base": {}, "cand": {}}
    for run, sides in enumerate(runs):
        for side, (log, pgn) in sides.items():
            counts[side] = [a + b for a, b in zip(counts[side], ext_ab.parse_results(log))]
            for opening, s in ext_ab.opening_scores(ext_ab.read_games(pgn)).items():
                scores[side][run, opening] = s
    strength = {side: ext_ab.strength(*counts[side]) for side in counts}
    return {
        "W": counts,
        "strength": strength,
        "diff": ext_ab.difference(strength["cand"], strength["base"]),
        "blocks": ext_ab.block_difference(scores["base"], scores["cand"]),
    }


def main(argv):
    if len(argv) < 2:
        sys.exit(__doc__)
    runs = [{side: tuple((Path(d) / f"{side}.{x}").read_text(errors="replace") for x in ("log", "pgn")) for side in ("base", "cand")}
            for d in argv[1:]]
    result = pool(runs)
    Path(argv[0]).write_text(json.dumps(result))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
