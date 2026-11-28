#!/usr/bin/env python3
"""Lazy SMP speed: main vs a branch at 1, 4 and 8 threads.

    bench/smp.py                        # HEAD vs the origin/main commit it forks from
    bench/smp.py --base origin/main --cand fix/lockless-tt --threads 1 4 8 --repeats 10

Builds both revisions (detached worktrees under .work/smp/, rustflags from config.json), then
runs REPEATS rounds. Each round runs every (revision, threads) pair once, in a fresh random
order, so a busy minute hits both sides alike. One run = one engine process that searches
every position of POSITIONS with `go movetime`, from `ucinewgame`, Hash 64.

Per run it records:
  - nodes: sum of the final `nodes` reported for each search (all threads together);
  - wall: seconds from `go` to `bestmove`, summed;
  - cpu:  user + sys CPU seconds of the process (os.wait4), minus the binary's start-up cost.
and reports per (revision, threads) the median nps (nodes / wall) and the median CPU time per
node (ns). With N threads busy the whole search, contention in the shared table shows up as
more CPU per node and fewer nps. The last column is candidate / base on the medians.

The engine processes are pinned with taskset to one hyperthread of the first 8 P-cores in
`check_cores`. Run it when nothing else is using those cores (no SPRT, no other bench).
Python 3 stdlib only.
"""

import argparse
import json
import os
import random
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG = json.loads((ROOT / "bench" / "config.json").read_text())
WORK = ROOT / "bench" / ".work" / "smp"

POSITIONS = [
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "r1b2rk1/2q1bppp/p2p1n2/np2p3/3NP3/1BN1BP2/PPP3PP/R2Q1RK1 w - - 0 12",
    "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB4P/R4RK1 w - - 0 1",
    "r2q1rk1/pp2ppbp/2np1np1/2pP4/4P1b1/2N1BN2/PPP1BPPP/R2Q1RK1 w - - 0 9",
    "8/5pk1/6p1/8/8/6P1/5PK1/3R4 w - - 0 1",
]


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True,
                          capture_output=True, text=True).stdout.strip()


def build(rev):
    """Build `rev` in its own detached worktree; return (short sha, binary path)."""
    sha = git("rev-parse", "--short", f"{rev}^{{commit}}")
    tree = WORK / sha
    if not tree.exists():
        WORK.mkdir(parents=True, exist_ok=True)
        git("worktree", "add", "--detach", str(tree), sha)
    env = dict(os.environ, RUSTFLAGS=CONFIG["rustflags"], CARGO_TERM_COLOR="never")
    subprocess.run(["cargo", "build", "--release", "--quiet", "--bin", "lemonate"],
                   cwd=tree, env=env, check=True)
    return sha, tree / "target" / "release" / "lemonate"


def startup_cpu(binary, cpus):
    """CPU seconds a process spends starting up and quitting (magic tables, Hash alloc)."""
    samples = []
    for _ in range(3):
        proc = subprocess.Popen(["taskset", "-c", cpus, str(binary)], stdin=subprocess.PIPE,
                                stdout=subprocess.DEVNULL, text=True)
        proc.stdin.write("uci\nsetoption name Hash value 64\nisready\nquit\n")
        proc.stdin.close()
        _, _, usage = os.wait4(proc.pid, 0)
        samples.append(usage.ru_utime + usage.ru_stime)
    return statistics.median(samples)


def measure(binary, threads, cpus, movetime, startup):
    """One run: every position at `threads`. Returns (nodes, wall seconds, cpu seconds)."""
    nodes = 0
    wall = 0.0
    state = {}

    def on_line(line):
        m = re.search(r"\bnodes (\d+)", line)
        if m:
            state["nodes"] = int(m.group(1))
        return line.startswith("bestmove")

    script = ["uci", f"setoption name Threads value {threads}", "setoption name Hash value 64",
              "isready"]
    proc = subprocess.Popen(["taskset", "-c", cpus, str(binary)], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, text=True, bufsize=1)
    for cmd in script:
        proc.stdin.write(cmd + "\n")
    proc.stdin.flush()
    for fen in POSITIONS:
        state.clear()
        proc.stdin.write(f"ucinewgame\nposition fen {fen}\nisready\n")
        proc.stdin.flush()
        for line in proc.stdout:
            if line.strip() == "readyok":
                break
        start = time.perf_counter()
        proc.stdin.write(f"go movetime {movetime}\n")
        proc.stdin.flush()
        for line in proc.stdout:
            if on_line(line):
                break
        wall += time.perf_counter() - start
        nodes += state.get("nodes", 0)
    proc.stdin.write("quit\n")
    proc.stdin.close()
    proc.stdout.read()
    _, _, usage = os.wait4(proc.pid, 0)
    return nodes, wall, usage.ru_utime + usage.ru_stime - startup


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", help="default: git merge-base origin/main CAND")
    ap.add_argument("--cand", default="HEAD")
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 4, 8])
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--movetime", type=int, default=2000, help="ms per position")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    cores = [pair[0] for pair in CONFIG["check_cores"]]
    if max(args.threads) > len(cores):
        sys.exit(f"at most {len(cores)} threads: one per P-core in check_cores")
    cpus = ",".join(map(str, cores))

    if args.base is None:
        args.base = git("merge-base", "origin/main", args.cand)
    sides = {}
    for label, rev in (("base", args.base), ("cand", args.cand)):
        sha, binary = build(rev)
        sides[label] = (sha, binary, startup_cpu(binary, cpus))
        print(f"{label}: {rev} = {sha}, start-up {sides[label][2] * 1000:.0f} ms CPU", flush=True)

    per_run = len(POSITIONS) * args.movetime / 1000
    total = per_run * 2 * len(args.threads) * args.repeats
    print(f"{args.repeats} rounds x {2 * len(args.threads)} runs x {per_run:.0f} s "
          f"= about {total / 60:.0f} min, pinned to CPUs {cpus}", flush=True)

    rng = random.Random(args.seed)
    results = {(s, t): [] for s in sides for t in args.threads}
    for rnd in range(args.repeats):
        jobs = list(results)
        rng.shuffle(jobs)
        for side, threads in jobs:
            _, binary, startup = sides[side]
            nodes, wall, cpu = measure(binary, threads, cpus, args.movetime, startup)
            results[(side, threads)].append((nodes / wall, cpu / nodes * 1e9))
            print(f"  round {rnd + 1} {side} {threads}T: {nodes / wall:,.0f} nps, "
                  f"{cpu / nodes * 1e9:.0f} ns CPU/node", flush=True)

    print(f"\nmedians over {args.repeats} rounds (cand/base < 1 is better for ns/node, "
          f"> 1 for nps)")
    print(f"{'threads':>7} {'base nps':>12} {'cand nps':>12} {'nps ratio':>9} "
          f"{'base ns/n':>9} {'cand ns/n':>9} {'ns ratio':>8}")
    for t in args.threads:
        b_nps = statistics.median(r[0] for r in results[("base", t)])
        c_nps = statistics.median(r[0] for r in results[("cand", t)])
        b_ns = statistics.median(r[1] for r in results[("base", t)])
        c_ns = statistics.median(r[1] for r in results[("cand", t)])
        print(f"{t:>7} {b_nps:>12,.0f} {c_nps:>12,.0f} {c_nps / b_nps:>9.3f} "
              f"{b_ns:>9.0f} {c_ns:>9.0f} {c_ns / b_ns:>8.3f}")


if __name__ == "__main__":
    main()
