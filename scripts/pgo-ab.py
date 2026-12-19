#!/usr/bin/env python3
"""Interleaved A/B of two engine binaries on `bench`: the speedup of B over A with a 95% CI.

Usage: pgo-ab.py A B [--pairs N] [--cpus 16,17,18,19] [--depth N]

Runs A B, B A, A B ... (the order flips every pair, so drift in clock speed or a busy
neighbour hits both sides alike), each pair on one CPU pinned with taskset, the CPUs taken in
turn. Speed is nodes per CPU second (see `bench`). The speedup is the mean of the per-pair ratio B/A in the log domain, with a two-sided
95% Student t interval. Fails if any run's node count differs from the others: the two
binaries must search the same tree. Standard library only.
"""
import argparse
import math
import os
import re
import statistics
import subprocess
import sys


def t_quantile(df, z=1.959964):
    """Two-sided 95% Student t quantile (Cornish-Fisher expansion, as bench/bench.py)."""
    df = max(df, 1)
    return (z + (z**3 + z) / (4 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)
            + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * df**3))


def bench(binary, cpu, depth):
    """One `bench` run pinned to `cpu`: (nodes, nodes per CPU second).

    The speed is nodes over the process's CPU time (user + system, from wait4), not the wall
    time the engine prints: other jobs share the E-cores, and time they take from a run would
    count against it. The start-up (tables, net) is in the CPU time, a few ms next to a depth-12 run.
    """
    proc = subprocess.Popen(
        ["taskset", "-c", str(cpu), binary],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
    )
    proc.stdin.write(f"bench {depth}\nquit\n")
    proc.stdin.close()
    out = proc.stdout.read()
    _, status, usage = os.wait4(proc.pid, 0)
    proc.returncode = os.waitstatus_to_exitcode(status)
    proc.stdout.close()
    m = re.search(r"^(\d+) nodes \d+ nps", out, re.M)
    if proc.returncode != 0 or not m:
        sys.exit(f"pgo-ab: bench failed for {binary} (exit {proc.returncode})")
    nodes = int(m.group(1))
    return nodes, round(nodes / (usage.ru_utime + usage.ru_stime))


def speedup(ratios):
    """(mean %, low %, high %) of B over A from per-pair nps ratios."""
    logs = [math.log(r) for r in ratios]
    n = len(logs)
    mean = statistics.fmean(logs)
    h = t_quantile(n - 1) * statistics.stdev(logs) / math.sqrt(n) if n > 1 else float("inf")
    pct = lambda x: (math.exp(x) - 1) * 100  # noqa: E731
    return pct(mean), pct(mean - h), pct(mean + h)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--pairs", type=int, default=20)
    ap.add_argument("--cpus", default="16,17,18,19", help="CPUs to pin to, used in turn (default: bawn's E-cores)")
    ap.add_argument("--depth", type=int, default=12)
    args = ap.parse_args()
    cpus = [int(c) for c in args.cpus.split(",")]
    nodes = set()
    ratios = []
    nps_a, nps_b = [], []
    for i in range(args.pairs):
        cpu = cpus[i % len(cpus)]
        order = [("a", args.a), ("b", args.b)] if i % 2 == 0 else [("b", args.b), ("a", args.a)]
        res = {}
        for name, path in order:
            n, nps = bench(path, cpu, args.depth)
            nodes.add(n)
            res[name] = nps
        ratios.append(res["b"] / res["a"])
        nps_a.append(res["a"])
        nps_b.append(res["b"])
        print(f"pair {i + 1:2d} cpu {cpu} nodes/s: A {res['a']:>9,}  B {res['b']:>9,}  B/A {res['b'] / res['a']:.4f}", flush=True)
    if len(nodes) != 1:
        sys.exit(f"pgo-ab: node counts differ between runs: {sorted(nodes)}")
    mean, lo, hi = speedup(ratios)
    print(f"nodes {nodes.pop()} in every run (same search)")
    print(f"median nodes per CPU second: A {statistics.median(nps_a):,.0f}, B {statistics.median(nps_b):,.0f}")
    print(f"speedup of B over A: {mean:+.2f}% (95% CI {lo:+.2f}% to {hi:+.2f}%), {args.pairs} pairs")


if __name__ == "__main__":
    main()
