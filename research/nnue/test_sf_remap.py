#!/usr/bin/env python3
"""Tests of sf_remap.py: the monotone score map from Stockfish binpack units to the scale of our Stockfish 15.1 relabels."""
import os
import struct
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sf_remap  # noqa: E402


def record(score, fill=7):
    return bytes([fill]) * 24 + struct.pack("<h", score) + bytes([2, 3, 4, 5, 6, 7])


class Remap(unittest.TestCase):
    def test_map_is_odd_monotone_and_bounded(self):
        t = sf_remap.f
        self.assertEqual(t(0), 0)
        last = -10**9
        for s in range(-4000, 4001):
            v = t(s)
            self.assertEqual(v, -t(-s))
            self.assertGreaterEqual(v, last)
            self.assertLessEqual(abs(v), 1000)
            last = v

    def test_known_points(self):
        # the fitted bins (binpack score -> relabel score): 358 -> 138, 1433 -> 444, 2792 -> 752
        self.assertEqual(sf_remap.f(358), 138)
        self.assertEqual(sf_remap.f(-1433), -444)
        self.assertEqual(sf_remap.f(2792), 752)
        self.assertEqual(sf_remap.f(4000), 1000)

    def test_only_the_score_bytes_change(self):
        data = b"".join(record(s, fill) for s, fill in [(0, 1), (358, 2), (-2792, 3), (4000, 4)])
        out = sf_remap.remap(data)
        self.assertEqual(len(out), len(data))
        for i, want in enumerate([0, 138, -752, 1000]):
            a, b = data[i * 32:(i + 1) * 32], out[i * 32:(i + 1) * 32]
            self.assertEqual(struct.unpack_from("<h", b, 24)[0], want)
            self.assertEqual(a[:24], b[:24])
            self.assertEqual(a[26:], b[26:])

    def test_a_partial_record_is_refused(self):
        with self.assertRaises(AssertionError):
            sf_remap.remap(b"\0" * 31)


if __name__ == "__main__":
    unittest.main()
