#!/usr/bin/env python3
"""External A/B: two engine versions each play the same number of games against ONE Stockfish 15.1 anchor
(`UCI_Elo`), concurrently on one machine so the load is the same, and the difference of their scores says how
much stronger one is against an opponent that is neither of them.

A self-play SPRT can reward what only helps against the engine's own kind (for nets trained on data the engine made
itself, that is the worry). This measures the same pair against a different opponent; a net is accepted when its
self-play SPRT passes and this difference is positive (research/README.md, "External A/B").

    bench/ext_ab.py BASE_REV CAND_REV [--anchor 2700] [--games 1000] [--concurrency 8] [--cpus 0-15] [--srand N]
                    [--out DIR]       build both (cached), play both matches at once, print the result and write DIR/ab.json

The difference is also estimated by complete opening blocks (both colours of an opening, both versions: the games of
one opening are not independent), from the PGNs: `block_difference`. The headline numbers stay the per-game ones; the
block estimate is printed next to them and written to ab.json.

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


TAG = re.compile(r'^\[(\w+) "(.*)"\]$')


def read_games(text):
    """[(fen, white, black, result)] from PGN text (fastchess's tags: White, Black, Result, FEN)."""
    games, tags = [], {}
    for line in text.splitlines():
        m = TAG.match(line.strip())
        if m:
            if m.group(1) == "Event" and tags:
                games.append(tags)
                tags = {}
            tags[m.group(1)] = m.group(2)
    if tags:
        games.append(tags)
    return [(g.get("FEN", ""), g.get("White", ""), g.get("Black", ""), g.get("Result", "*")) for g in games]


def opening_scores(games, name="v"):
    """{fen: [scores of `name` in that opening's games]} (1 win, 0.5 draw, 0 loss). A game of another pairing or
    without a result is an error: a partial or mixed PGN must not be scored."""
    out = {}
    for fen, white, black, res in games:
        if name not in (white, black) or res not in ("1-0", "0-1", "1/2-1/2"):
            raise ValueError(f"unusable game: {white} vs {black}: {res}")
        s = 0.5 if res == "1/2-1/2" else float((res == "1-0") == (white == name))
        out.setdefault(fen, []).append(s)
    return out


def _g(p):
    return 400 * math.log10(p / (1 - p))


def _dg(p):
    return 400 / (math.log(10) * p * (1 - p))


def block_difference(base, cand):
    """(cand - base in Elo, 95% half-width, number of openings) by complete opening blocks. `base` and `cand` are
    `opening_scores` results; only openings in both count and each opening's games are averaged (every opening has the
    same number of games in a seeded run). Delta method on the opening means: with a_i, b_i the openings' mean scores
    and A, B their means, z_i = g'(B)(b_i - B) - g'(A)(a_i - A), half-width 1.96 sd(z) / sqrt(n)."""
    fens = sorted(set(base) & set(cand))
    n = len(fens)
    if n < 2:
        raise ValueError("fewer than two shared openings")
    a = [sum(base[f]) / len(base[f]) for f in fens]
    b = [sum(cand[f]) / len(cand[f]) for f in fens]
    A, B = sum(a) / n, sum(b) / n
    if not (0 < A < 1 and 0 < B < 1):
        raise ValueError("a score of 0 or 1: no Elo")
    z = [_dg(B) * (bi - B) - _dg(A) * (ai - A) for ai, bi in zip(a, b)]
    mean = sum(z) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in z) / (n - 1))
    return _g(B) - _g(A), 1.96 * sd / math.sqrt(n), n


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
    codes = {label: p.wait() for label, (_commit, p) in procs.items()}
    if any(codes.values()):
        raise SystemExit(f"a match failed: exit codes {codes}; nothing scored (logs in {out})")
    res = {}
    for label, (commit, _p) in procs.items():
        w, l, d = parse_results((out / f"{label}.log").read_text(errors="replace"))
        if w + l + d != games:
            raise SystemExit(f"{label} played {w + l + d} games, expected {games}: partial run, nothing scored")
        res[label] = {"commit": commit, "wins": w, "losses": l, "draws": d, "strength": strength(w, l, d)}
    diff = difference(res["cand"]["strength"], res["base"]["strength"])
    res["difference"] = {"elo": diff[0], "error95": diff[1]}
    try:
        blocks = {label: opening_scores(read_games((out / f"{label}.pgn").read_text(errors="replace")))
                  for label in ("base", "cand")}
        be = block_difference(blocks["base"], blocks["cand"])
        res["difference_by_opening_blocks"] = {"elo": be[0], "error95": be[1], "openings": be[2]}
    except (OSError, ValueError) as exc:
        res["difference_by_opening_blocks"] = {"error": str(exc)}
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
    print(f"cand - base: {d['elo']:+.1f} +/- {d['error95']:.1f} Elo (per-game errors)")
    b = res["difference_by_opening_blocks"]
    if "elo" in b:
        print(f"cand - base: {b['elo']:+.2f} +/- {b['error95']:.2f} Elo (by {b['openings']} complete opening blocks)")
    else:
        print(f"opening-block estimate not available: {b['error']}")


if __name__ == "__main__":
    main()
