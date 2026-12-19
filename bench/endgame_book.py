#!/usr/bin/env python3
"""Build an opening book of balanced 6-7 piece endgames from lemonate training records (32-byte records, see
src/nnue/data.rs; e.g. the shards that `import-binpack` writes from Stockfish's binpack data).

    endgame_book.py OUT.epd SHARD.bin... [--count 6000] [--min-score 0] [--max-score 150] [--pieces 6,7] [--seed 1]

A record is side-to-move relative: the side to move is always White, so the EPD is "board w - - 0 1". A position is kept
when it has the wanted number of pieces (kings included), its stored score has MIN_SCORE <= |score| <= MAX_SCORE (in
the units of the records: Stockfish binpack units are about 3x Stockfish 15.1 centipawns, so the default 150 is about 50
cp; `--min-score 250 --max-score 900` is a clear but not trivial advantage for one side, 80 to 300 cp) and its board is
new. Records come in file order and the output is shuffled by `--seed`, so the same inputs give the same
book. Used with `bench/sprt.py start ... --book OUT.epd` for endgame-only tests such as tablebases.
"""
import argparse
import random
import struct
import sys

PIECES = "pnbrqk"


def fen_board(occ, pcs):
    """The board field of the FEN of one record: (occ u64, pcs 16 bytes of nibbles, bit 3 = opponent, 0-5 = p n b r q k)."""
    board = [""] * 64
    idx = 0
    for sq in range(64):
        if occ >> sq & 1:
            nib = (pcs[idx // 2] >> (4 * (idx & 1))) & 0xF
            ch = PIECES[nib & 7]
            board[sq] = ch if nib & 8 else ch.upper()  # the side to move is White
            idx += 1
    rows = []
    for rank in range(7, -1, -1):
        row, empty = "", 0
        for f in range(8):
            c = board[rank * 8 + f]
            if c:
                row += (str(empty) if empty else "") + c
                empty = 0
            else:
                empty += 1
        rows.append(row + (str(empty) if empty else ""))
    return "/".join(rows)


def positions(path, pieces, max_score, min_score=0):
    """Yield (board key, FEN board) of the qualifying records of one file."""
    with open(path, "rb") as fh:
        while chunk := fh.read(32 * 65536):
            for off in range(0, len(chunk) - 31, 32):
                occ = struct.unpack_from("<Q", chunk, off)[0]
                n = occ.bit_count()
                if n not in pieces:
                    continue
                score = struct.unpack_from("<h", chunk, off + 24)[0]
                if not min_score <= abs(score) <= max_score:
                    continue
                pcs = chunk[off + 8:off + 24]
                yield chunk[off:off + 24], fen_board(occ, pcs)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("shards", nargs="+")
    ap.add_argument("--count", type=int, default=6000)
    ap.add_argument("--min-score", type=int, default=0)
    ap.add_argument("--max-score", type=int, default=150)
    ap.add_argument("--pieces", default="6,7")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    pieces = {int(x) for x in a.pieces.split(",")}
    seen, kept = set(), []
    for path in a.shards:
        for key, fen in positions(path, pieces, a.max_score, a.min_score):
            if key in seen:
                continue
            seen.add(key)
            kept.append(fen)
        if len(kept) >= 4 * a.count:
            break
    random.Random(a.seed).shuffle(kept)
    kept = kept[:a.count]
    with open(a.out, "w") as fh:
        for fen in kept:
            fh.write(f"{fen} w - - 0 1\n")
    print(f"{len(kept)} positions of {len(seen)} candidates, pieces {sorted(pieces)}, {a.min_score} <= |score| <= {a.max_score}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
