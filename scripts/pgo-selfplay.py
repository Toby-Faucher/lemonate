#!/usr/bin/env python3
"""Fixed-node self-play through one UCI engine, as the training workload of a PGO build.

Usage: pgo-selfplay.py ENGINE [--nodes N] [--plies N] [--suite FILE]

One engine process plays both sides of one game per FEN in the suite (default
bench/suite.epd), `go nodes N` per move, at most --plies plies per game, ending early on mate or
stalemate. Fixed nodes keep the work the same on every run and every machine. The engine is
asked to quit at the end, so a profile-generate build writes its profile on a normal exit.
Standard library only.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_SUITE = Path(__file__).resolve().parent.parent / "bench" / "suite.epd"


def read_fens(path):
    fens = []
    for line in Path(path).read_text().splitlines():
        line = line.split(";")[0].strip()
        if line and not line.startswith("#"):
            fens.append(line)
    return fens


class Engine:
    def __init__(self, path):
        self.proc = subprocess.Popen(
            [path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1
        )

    def send(self, line):
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def wait_for(self, prefix):
        """Read lines until one starts with `prefix`; return it."""
        for line in self.proc.stdout:
            if line.startswith(prefix):
                return line.strip()
        sys.exit(f"pgo-selfplay: engine ended before it printed '{prefix}'")

    def quit(self):
        self.send("quit")
        self.proc.stdin.close()
        self.proc.wait(timeout=60)


def play_game(eng, fen, nodes, max_plies):
    """Play one game from `fen`; return the number of plies played."""
    eng.send("ucinewgame")
    eng.send("isready")
    eng.wait_for("readyok")
    moves = []
    for _ in range(max_plies):
        eng.send(f"position fen {fen}" + (" moves " + " ".join(moves) if moves else ""))
        eng.send(f"go nodes {nodes}")
        parts = eng.wait_for("bestmove").split()
        move = parts[1] if len(parts) > 1 else "0000"
        if move in ("0000", "(none)"):
            break
        moves.append(move)
    return len(moves)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("engine")
    ap.add_argument("--nodes", type=int, default=20000, help="nodes per move (default 20000)")
    ap.add_argument("--plies", type=int, default=60, help="plies per game at most (default 60)")
    ap.add_argument("--suite", default=str(DEFAULT_SUITE), help="FEN file, one start position per game")
    args = ap.parse_args()
    fens = read_fens(args.suite)
    if not fens:
        sys.exit(f"pgo-selfplay: no positions in {args.suite}")
    eng = Engine(args.engine)
    eng.send("uci")
    eng.wait_for("uciok")
    eng.send("setoption name Threads value 1")
    start = time.monotonic()
    total = 0
    for fen in fens:
        total += play_game(eng, fen, args.nodes, args.plies)
    eng.quit()
    print(f"self-play: {len(fens)} games, {total} plies, {args.nodes} nodes each, {time.monotonic() - start:.1f} s")


if __name__ == "__main__":
    main()
