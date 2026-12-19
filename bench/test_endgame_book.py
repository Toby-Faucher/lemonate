#!/usr/bin/env python3
"""Tests of endgame_book.py: records to EPD endgames."""
import os
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import endgame_book  # noqa: E402


def record(pieces, score=0, result=1):
    """A 32-byte record from [(square, nibble)]: occ, the nibbles in square order (bit 3 = opponent, 0-5 = p n b r q k)."""
    pieces = sorted(pieces)
    occ = 0
    pcs = bytearray(16)
    for i, (sq, nib) in enumerate(pieces):
        occ |= 1 << sq
        pcs[i // 2] |= nib << (4 * (i & 1))
    return struct.pack("<Q", occ) + bytes(pcs) + struct.pack("<h", score) + bytes([result, 0, 0, 0, 0, 0])


K, P, R = 5, 0, 3
OPP = 8


class EndgameBook(unittest.TestCase):
    def test_fen_board_reads_squares_and_colours(self):
        # White (side to move) K e1, R a1, P e2; Black k e8
        r = record([(4, K), (0, R), (12, P), (60, OPP | K)])
        occ = struct.unpack_from("<Q", r, 0)[0]
        self.assertEqual(endgame_book.fen_board(occ, r[8:24]), "4k3/8/8/8/8/8/4P3/R3K3")

    def test_filters_and_output(self):
        recs = [
            record([(4, K), (60, OPP | K), (12, P), (11, P), (0, R), (63, OPP | R)], score=40),  # 6 pieces, kept
            record([(4, K), (60, OPP | K), (12, P)], score=0),  # 3 pieces
            record([(4, K), (60, OPP | K), (12, P), (11, P), (0, R), (63, OPP | R)], score=900),  # too lopsided
            record([(4, K), (60, OPP | K), (12, P), (11, P), (0, R), (63, OPP | R)], score=40),  # the same board again
            record([(4, K), (60, OPP | K), (12, P), (11, P), (0, R), (63, OPP | R), (30, OPP | P)], score=-100),  # 7
        ]
        with tempfile.TemporaryDirectory() as t:
            shard, out = os.path.join(t, "s.bin"), os.path.join(t, "o.epd")
            with open(shard, "wb") as fh:
                fh.write(b"".join(recs))
            self.assertEqual(endgame_book.main([out, shard, "--count", "10"]), 0)
            lines = open(out).read().splitlines()
        self.assertEqual(len(lines), 2)
        for line in lines:
            self.assertTrue(line.endswith(" w - - 0 1"))
        counts = sorted(sum(c.isalpha() for c in ln.split(" ")[0]) for ln in lines)
        self.assertEqual(counts, [6, 7])

    def test_min_score_keeps_only_the_clearly_better_or_worse_positions(self):
        recs = [record([(4, K), (60, OPP | K), (12 + i, P), (0, R), (63, OPP | R), (20, OPP | P)], score=sc)
                for i, sc in enumerate([10, 300, -400, 1200])]
        with tempfile.TemporaryDirectory() as t:
            shard, out = os.path.join(t, "s.bin"), os.path.join(t, "o.epd")
            open(shard, "wb").write(b"".join(recs))
            endgame_book.main([out, shard, "--count", "10", "--min-score", "250", "--max-score", "900"])
            self.assertEqual(len(open(out).read().splitlines()), 2)  # 300 and -400

    def test_the_same_inputs_give_the_same_book(self):
        recs = b"".join(record([(4, K), (60, OPP | K), (12 + i, P), (0, R), (63, OPP | R), (20, OPP | P)], score=i) for i in range(30))
        with tempfile.TemporaryDirectory() as t:
            shard = os.path.join(t, "s.bin")
            open(shard, "wb").write(recs)
            a, b = os.path.join(t, "a.epd"), os.path.join(t, "b.epd")
            endgame_book.main([a, shard, "--count", "10"])
            endgame_book.main([b, shard, "--count", "10"])
            self.assertEqual(open(a).read(), open(b).read())


if __name__ == "__main__":
    unittest.main()
