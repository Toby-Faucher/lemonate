#!/usr/bin/env python3
"""Audit the Lichess eval database for usable alternative-move (multi-PV) labels: structure only, before legality,
quietness and leakage filters. Reads JSON lines from stdin (first N lines), prints counts as JSON."""
import json, sys, collections
N = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
c = collections.Counter(); depth_hist = collections.Counter(); gap_hist = collections.Counter()
for i, line in enumerate(sys.stdin):
    if i >= N: break
    c["lines"] += 1
    try: rec = json.loads(line)
    except ValueError: c["bad_json"] += 1; continue
    evals = rec.get("evals") or []
    if len(evals) > 1: c["multiple_evals"] += 1
    if not evals: c["no_evals"] += 1; continue
    deepest = max(evals, key=lambda e: e.get("depth", 0))
    if len(deepest.get("pvs", [])) >= 2: c["deepest_has_2plus_pvs"] += 1
    best = None
    for e in sorted(evals, key=lambda e: -e.get("depth", 0)):
        pvs = [p for p in e.get("pvs", []) if "cp" in p and len(p.get("line", "").split()) >= 2]
        firsts = []
        for p in pvs:
            m = p["line"].split()[0]
            if m not in [f[0] for f in firsts]: firsts.append((m, p["cp"]))
        if len(firsts) >= 2:
            best = (e, firsts); break
    if best is None: continue
    e, firsts = best
    c["eligible_2cp_lines_2ply"] += 1
    gap = abs(firsts[0][1] - firsts[1][1])
    depth_hist[min(e.get("depth", 0) // 5 * 5, 40)] += 1
    if 20 <= gap <= 150:
        c["gap_20_150"] += 1
        if e.get("depth", 0) >= 18: c["gap_20_150_depth18plus"] += 1
        if e.get("depth", 0) >= 30: c["gap_20_150_depth30plus"] += 1
    gap_hist[min(gap // 25 * 25, 300)] += 1
print(json.dumps({"lines": c["lines"], "counts": dict(c), "depth_hist_of_eligible": dict(sorted(depth_hist.items())),
                  "gap_hist_of_eligible": dict(sorted(gap_hist.items()))}, indent=1))
