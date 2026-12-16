#!/usr/bin/env python3
"""Plan and build training mixes with a chosen Lichess share at a FIXED total number of rows.

A mix keeps all the v2 rows of a recipe, takes the first N Lichess shards, and fills up to the total with the recipe's
older rows (whole chunk files, picked by a seeded shuffle within each older source directory so every source keeps its
share), optionally adding fresh v2 directories instead of older rows. Chunks hold whole games, so a game is never split.

    research/nnue/mix_manifest.py RECIPE.json --name m19 --shards 16 --data-root ~/data/lemonate-nnue \\
        [--lichess-dir lichess-evals/data] [--total N] [--fresh DIR ...] [--seed 20261215]

It creates `DATA_ROOT/mixm-NAME-old/` (symlinks to the kept older chunks, one prefix per source), prints the counts,
writes `DATA_ROOT/mixm-NAME.manifest.json` (every kept file and its size, with a sha256 of that list) and prints the
trainer's `--data` arguments. Python 3 standard library only; the planning is `plan`, tested in test_mix_manifest.py.
"""
import argparse
import hashlib
import json
import os
import random
from pathlib import Path

RECORD = 32


def rows(path):
    return os.path.getsize(path) // RECORD


def plan(old_dirs, keep_rows, seed):
    """old_dirs: {source: [(file, rows)]}; keep_rows: rows to keep in all. Returns {source: [kept (file, rows)]}.
    Each source keeps keep_rows * its share of the older rows, whole files in a seeded shuffled order (the last file
    taken overshoots by under one chunk), so the total can exceed keep_rows by at most one chunk per source."""
    total = sum(r for files in old_dirs.values() for _f, r in files)
    if keep_rows < 0 or keep_rows > total:
        raise ValueError(f"cannot keep {keep_rows} of {total} older rows")
    kept = {}
    for source in sorted(old_dirs):
        files = sorted(old_dirs[source])
        src_rows = sum(r for _f, r in files)
        want = keep_rows * src_rows / total if total else 0
        order = list(files)
        random.Random(f"{seed}:{source}").shuffle(order)
        got, picked = 0, []
        for f, r in order:
            if got >= want:
                break
            picked.append((f, r))
            got += r
        kept[source] = sorted(picked)
    return kept


def list_dir(directory):
    return [(str(p), rows(p)) for p in sorted(Path(directory).glob("*.bin"))]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("recipe")
    ap.add_argument("--name", required=True)
    ap.add_argument("--shards", type=int, required=True, help="Lichess shards 0..N-1")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--lichess-dir", default="lichess-evals/data")
    ap.add_argument("--total", type=int, help="total rows (default: the recipe's total)")
    ap.add_argument("--fresh", nargs="*", default=[], help="directories of fresh v2 rows to add in place of older rows")
    ap.add_argument("--seed", type=int, default=20261215)
    a = ap.parse_args(argv)
    root = Path(a.data_root).expanduser()
    recipe = json.load(open(a.recipe))
    dirs = recipe["data"]["dirs"]
    old = [d for d in dirs if not d["path"].startswith(("mixb-", "mixc-", "mixd-"))]
    v2 = [d for d in dirs if d["path"].startswith(("mixb-", "mixd-"))]
    total = a.total or recipe["data"]["total_records"]
    lichess = [(str(root / a.lichess_dir / f"shard-{i:04d}.bin"), rows(root / a.lichess_dir / f"shard-{i:04d}.bin"))
               for i in range(a.shards)]
    lrows = sum(r for _f, r in lichess)
    v2_rows = sum(d["records"] for d in v2)
    fresh = [f for d in a.fresh for f in list_dir(root / d)]
    frows = sum(r for _f, r in fresh)
    keep = total - lrows - v2_rows - frows
    old_dirs = {d["path"]: list_dir(root / d["path"]) for d in old}
    kept = plan(old_dirs, keep, a.seed)
    out = root / f"mixm-{a.name}-old"
    if out.exists():
        for p in out.iterdir():
            p.unlink()
    out.mkdir(parents=True, exist_ok=True)
    listing = []
    for si, (source, files) in enumerate(sorted(kept.items())):
        for f, r in files:
            link = out / f"s{si}-{Path(f).parent.name}-{Path(f).name}"
            link.symlink_to(os.path.realpath(f))
            listing.append((link.name, r * RECORD))
    kept_rows = sum(sz // RECORD for _n, sz in listing)
    man = {"name": a.name, "recipe": a.recipe, "seed": a.seed, "lichess_shards": a.shards, "lichess_rows": lrows,
           "v2_rows": v2_rows, "fresh_rows": frows, "older_rows_kept": kept_rows, "target_total": total,
           "total": lrows + v2_rows + frows + kept_rows, "lichess_share": lrows / (lrows + v2_rows + frows + kept_rows),
           "older_files": listing, "files_sha256": hashlib.sha256("\n".join(f"{n} {s}" for n, s in listing).encode()).hexdigest()}
    (root / f"mixm-{a.name}.manifest.json").write_text(json.dumps(man, indent=1))
    print(f"{a.name}: total {man['total']} (target {total}), lichess {lrows} ({man['lichess_share']:.2%}), v2 {v2_rows}, "
          f"fresh {frows}, older kept {kept_rows} of {sum(r for fs in old_dirs.values() for _f, r in fs)}")
    args = [str(root / d["path"]) for d in v2] + [str(root / d) for d in a.fresh] + [str(out)]
    print("--data " + " --data ".join(args) + f" (+ the Lichess shards 0..{a.shards - 1} in {root / a.lichess_dir})")


if __name__ == "__main__":
    main()
