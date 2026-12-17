#!/usr/bin/env python3
"""Needs numpy (nix-shell -p 'python3.withPackages (ps: [ps.numpy])'); data paths are the ones on bawn.
Builds the v2 data dirs for net12: for every v2 chunk file that has a Stockfish-relabelled output in relabel-sf5k
(PARENT__NAME.bin), writes a copy of the file WITHOUT the rows whose board (the first 24 bytes of the record: occupancy and
piece nibbles) is in the relabelled output, so the relabelled row replaces the original; files without an output are linked.
usage: build-mixr.py OUTBASE [PROCS]    -> OUTBASE/<parent>/<file>; prints rows kept, dropped, relabelled."""
import os, sys, numpy as np
from multiprocessing import Pool
D = os.path.expanduser("~/data/lemonate-nnue")
RL = f"{D}/relabel-sf5k"
PARENTS = "mixb-v2e mixb-v2e2 mixb-v2p mixb-n1 mixb-n3 mixb-n1b mixb-n3b mixe-e3 mixe-p2 mixe-px mixe-n1c mixe-n3c mixe-n1d mixe-n3d".split()
OUT = sys.argv[1]

def keys(a):  # a: (n,32) uint8 -> uint64 key of the first 24 bytes
    w = np.ascontiguousarray(a[:, :24]).view(np.uint64).reshape(-1, 3)
    h = w[:, 0] * np.uint64(0x9E3779B97F4A7C15) ^ w[:, 1] * np.uint64(0xC2B2AE3D27D4EB4F) ^ w[:, 2] * np.uint64(0x165667B19E3779F9)
    return h ^ (h >> np.uint64(29))

def work(job):
    parent, name = job
    src = os.path.realpath(f"{D}/{parent}/{name}")
    dst = f"{OUT}/{parent}/{name}"
    rl = f"{RL}/{parent}__{name}"
    if not os.path.exists(rl):
        os.symlink(src, dst)
        return (os.path.getsize(src) // 32, 0, 0)
    a = np.fromfile(src, dtype=np.uint8).reshape(-1, 32)
    r = np.fromfile(rl, dtype=np.uint8).reshape(-1, 32)
    assert (r[:, 26] == 3).all(), rl
    drop = np.isin(keys(a), keys(r))
    a[~drop].tofile(dst + ".tmp")
    os.rename(dst + ".tmp", dst)
    return (int((~drop).sum()), int(drop.sum()), len(r))

if __name__ == "__main__":
    procs = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    jobs = []
    for p in PARENTS:
        os.makedirs(f"{OUT}/{p}", exist_ok=True)
        for n in sorted(os.listdir(f"{D}/{p}")):
            if n.startswith("chunk-") and n.endswith(".bin"):
                jobs.append((p, n))
    with Pool(procs) as pool:
        res = pool.map(work, jobs, chunksize=16)
    kept = sum(r[0] for r in res); dropped = sum(r[1] for r in res); rel = sum(r[2] for r in res)
    print(f"files {len(jobs)}  kept {kept}  dropped {dropped}  relabelled rows in matched files {rel}")
