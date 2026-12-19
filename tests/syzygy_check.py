#!/usr/bin/env python3
"""Compare lemonate's Syzygy prober with python-chess on random 3-5 piece positions.

    python3 tests/syzygy_check.py [--tb DIR] [--n 10000] [--seed 1] [--bin PATH]

Random legal positions (random material, kings and up to three more pieces, about one in five
with an en passant capture available) are probed for WDL and DTZ by python-chess's
`chess.syzygy` and by `examples/syzygy_probe.rs`; the script prints the mismatches and exits
non-zero on any. It skips (exit 0) when the tables or python-chess are missing. python-chess is
a separate GPL test tool here: install it with `pip install chess`, never vendor it.

The tables come from `--tb`, else `$LEMONATE_SYZYGY`, else `~/data/syzygy`.
"""

import argparse
import os
import random
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def skip(why):
    print(f"SKIP: {why}")
    sys.exit(0)


def random_position(chess, rng):
    """A random legal position with 3 to 5 pieces and no castling rights."""
    while True:
        board = chess.Board(None)
        squares = rng.sample(range(64), 5)
        board.set_piece_at(squares[0], chess.Piece(chess.KING, chess.WHITE))
        board.set_piece_at(squares[1], chess.Piece(chess.KING, chess.BLACK))
        extra = rng.randint(1, 3)
        ok = True
        for sq in squares[2 : 2 + extra]:
            kind = rng.choice([chess.PAWN, chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN])
            if kind == chess.PAWN and chess.square_rank(sq) in (0, 7):
                ok = False
                break
            board.set_piece_at(sq, chess.Piece(kind, rng.random() < 0.5))
        if not ok:
            continue
        board.turn = rng.random() < 0.5
        if board.is_valid():
            return board


def en_passant_position(chess, rng):
    """A random legal position right after a double pawn push that can be taken en passant."""
    for _ in range(1000):
        board = chess.Board(None)
        mover = rng.random() < 0.5  # side that just pushed
        file = rng.randrange(8)
        side_file = file + rng.choice([-1, 1])
        if not 0 <= side_file < 8:
            continue
        to_rank, ep_rank = (3, 2) if mover == chess.WHITE else (4, 5)
        board.set_piece_at(chess.square(file, to_rank), chess.Piece(chess.PAWN, mover))
        board.set_piece_at(chess.square(side_file, to_rank), chess.Piece(chess.PAWN, not mover))
        taken = {chess.square(file, to_rank), chess.square(side_file, to_rank)}
        # The squares the pawn passed must be empty.
        start_rank = 1 if mover == chess.WHITE else 6
        blocked = {chess.square(file, ep_rank), chess.square(file, start_rank)}
        free = [s for s in range(64) if s not in taken | blocked]
        picks = rng.sample(free, 3)
        board.set_piece_at(picks[0], chess.Piece(chess.KING, chess.WHITE))
        board.set_piece_at(picks[1], chess.Piece(chess.KING, chess.BLACK))
        if rng.random() < 0.7:
            kind = rng.choice([chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN])
            if not (kind == chess.PAWN and chess.square_rank(picks[2]) in (0, 7)):
                board.set_piece_at(picks[2], chess.Piece(kind, rng.random() < 0.5))
        board.turn = not mover
        board.ep_square = chess.square(file, ep_rank)
        if board.is_valid() and board.has_legal_en_passant():
            return board
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tb", default=os.environ.get("LEMONATE_SYZYGY", str(Path.home() / "data" / "syzygy")))
    parser.add_argument("--n", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--bin", help="syzygy_probe binary (default: build the example)")
    args = parser.parse_args()

    tb_dir = Path(args.tb)
    if not (tb_dir / "KQvK.rtbw").is_file():
        skip(f"no Syzygy tables in {tb_dir}")
    try:
        import chess
        import chess.syzygy
    except ImportError:
        skip("python-chess is not installed (pip install chess)")

    binary = args.bin
    if binary is None:
        subprocess.run(
            ["cargo", "build", "--release", "--quiet", "--example", "syzygy_probe"], cwd=REPO, check=True
        )
        binary = str(REPO / "target" / "release" / "examples" / "syzygy_probe")

    rng = random.Random(args.seed)
    boards = []
    while len(boards) < args.n:
        board = en_passant_position(chess, rng) if rng.random() < 0.2 else None
        boards.append(board or random_position(chess, rng))

    expected = []
    with chess.syzygy.open_tablebase(str(tb_dir)) as tablebase:
        for board in boards:
            expected.append((tablebase.probe_wdl(board), tablebase.probe_dtz(board)))

    fens = "".join(board.fen() + "\n" for board in boards)
    run = subprocess.run([binary, str(tb_dir)], input=fens, capture_output=True, text=True, check=True)
    lines = run.stdout.splitlines()
    if len(lines) != len(boards):
        print(f"FAIL: {len(lines)} answers for {len(boards)} positions")
        sys.exit(1)

    bad = 0
    with_ep = sum(1 for b in boards if b.has_legal_en_passant())
    for board, (wdl, dtz), line in zip(boards, expected, lines):
        got = line.split()
        if got != [str(wdl), str(dtz)]:
            bad += 1
            if bad <= 20:
                print(f"MISMATCH {board.fen()}: python-chess wdl {wdl} dtz {dtz}, lemonate {line}")
    print(f"{len(boards)} positions ({with_ep} with en passant), {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
