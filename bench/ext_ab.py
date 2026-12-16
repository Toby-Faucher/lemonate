#!/usr/bin/env python3
"""External A/B: two engine versions each play the same number of games against ONE Stockfish 15.1 anchor
(`UCI_Elo`), concurrently on one machine so the load is the same, and the difference of their scores says how
much stronger one is against an opponent that is neither of them.

A self-play SPRT can reward what only helps against the engine's own kind (for nets trained on data the engine made
itself, that is the worry). This measures the same pair against a different opponent; a net is accepted when its
self-play SPRT passes and this difference is positive (research/README.md, "External A/B").

    bench/ext_ab.py BASE_REV CAND_REV [--anchor 2700] [--games 1000] [--concurrency 8] [--cpus 0-15] [--srand N]
                    [--out DIR]       build both (cached), play both matches at once, print the result and write DIR/ab.json

Both matches use the SPRT matches' time control, book and adjudication, the gauntlet's time margin and one opening seed
(the same opening sequence). 1000 games each gives the difference of the two about +/-26 Elo (95%).
Python 3 standard library only, besides the bench modules.
"""
import argparse
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

FINISHED = re.compile(r"Finished game \d+ \((\S+) vs (\S+)\): (1-0|0-1|1/2-1/2)")


def parse_results(text, name="v"):
    """(wins, losses, draws) of the engine called `name` from fastchess's `Finished game` lines."""
    w = l = d = 0
    for white, _black, res in FINISHED.findall(text):
        if res == "1/2-1/2":
            d += 1
        elif (res == "1-0") == (white == name):
            w += 1
        else:
            l += 1
    return w, l, d


def strength(w, l, d):
    """(Elo against the anchor, 95% error, games, score) from the per-game score variance."""
    n = w + l + d
    if not n:
        return None
    s = (w + d / 2) / n
    if not 0 < s < 1:
        return float("inf") if s >= 1 else float("-inf"), float("nan"), n, s
    var = (w * (1 - s) ** 2 + l * s**2 + d * (0.5 - s) ** 2) / n
    elo = 400 * math.log10(s / (1 - s))
    err = 1.96 * 400 / math.log(10) * math.sqrt(var / n) / (s * (1 - s))
    return elo, err, n, s


def difference(a, b):
    """(a - b, 95% error) of two `strength` results (independent matches)."""
    return a[0] - b[0], math.hypot(a[1], b[1])


def run(base, cand, anchor, games, concurrency, cpus, srand, out):
    import elo
    import sprt

    elo.ROUNDS = games // 2
    fastchess, stockfish, book = str(sprt.ensure_fastchess()), str(elo.ensure_stockfish()), str(sprt.ensure_book())
    out.mkdir(parents=True, exist_ok=True)
    procs = {}
    for label, rev in (("base", base), ("cand", cand)):
        commit = sprt.resolve(rev)
        cmd = elo.fastchess_gauntlet_cmd(fastchess, str(sprt.build_native(commit)), stockfish, book,
                                         str(out / f"{label}.pgn"), [anchor])
        cmd[cmd.index("-concurrency") + 1] = str(concurrency)
        cmd += ["-srand", str(srand)]
        log = open(out / f"{label}.log", "w")
        procs[label] = (commit, subprocess.Popen(["taskset", "-c", cpus, "nice", "-n", "10"] + cmd,
                                                 stdout=log, stderr=subprocess.STDOUT, cwd=out))
    for _commit, p in procs.values():
        p.wait()
    res = {}
    for label, (commit, _p) in procs.items():
        w, l, d = parse_results((out / f"{label}.log").read_text(errors="replace"))
        res[label] = {"commit": commit, "wins": w, "losses": l, "draws": d, "strength": strength(w, l, d)}
    diff = difference(res["cand"]["strength"], res["base"]["strength"])
    res["difference"] = {"elo": diff[0], "error95": diff[1]}
    res.update({"anchor": anchor, "games_each": games, "srand": srand, "when": int(time.time())})
    (out / "ab.json").write_text(json.dumps(res, indent=2))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("base")
    ap.add_argument("cand")
    ap.add_argument("--anchor", type=int, default=2700)
    ap.add_argument("--games", type=int, default=1000, help="per version (even)")
    ap.add_argument("--concurrency", type=int, default=8, help="games at once per match")
    ap.add_argument("--cpus", default="0-15")
    ap.add_argument("--srand", type=int, default=20261215)
    ap.add_argument("--out", default="ext-ab")
    a = ap.parse_args(argv)
    if a.games % 2:
        ap.error("--games must be even (colour pairs)")
    res = run(a.base, a.cand, a.anchor, a.games, a.concurrency, a.cpus, a.srand, Path(a.out))
    for label in ("base", "cand"):
        r = res[label]
        e, err, n, s = r["strength"]
        print(f"{label} {r['commit'][:7]}: {r['wins']}-{r['losses']}-{r['draws']} over {n} games, score {s:.4f}, "
              f"{e:+.1f} +/- {err:.1f} Elo against the {a.anchor} anchor")
    d = res["difference"]
    print(f"cand - base: {d['elo']:+.1f} +/- {d['error95']:.1f} Elo")


if __name__ == "__main__":
    main()
