#!/usr/bin/env python3
"""Unit tests for the pure parts of scripts/pgo-ab.py and scripts/pgo-selfplay.py."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ab = load("pgo_ab", "pgo-ab.py")
selfplay = load("pgo_selfplay", "pgo-selfplay.py")


class SpeedupTest(unittest.TestCase):
    def test_equal_ratios_give_a_point_interval(self):
        mean, lo, hi = ab.speedup([1.05, 1.05, 1.05, 1.05])
        self.assertAlmostEqual(mean, 5.0, places=6)
        self.assertAlmostEqual(lo, 5.0, places=6)
        self.assertAlmostEqual(hi, 5.0, places=6)

    def test_interval_brackets_the_mean(self):
        mean, lo, hi = ab.speedup([1.02, 1.06, 1.04, 1.08, 1.00, 1.05])
        self.assertLess(lo, mean)
        self.assertLess(mean, hi)
        self.assertAlmostEqual(mean, 4.1, delta=0.2)

    def test_slowdown_is_negative(self):
        mean, _, _ = ab.speedup([0.9, 0.9, 0.9])
        self.assertAlmostEqual(mean, -10.0, places=6)

    def test_t_quantile_matches_the_table(self):
        self.assertAlmostEqual(ab.t_quantile(29), 2.045, delta=0.005)


class ReadFensTest(unittest.TestCase):
    def test_skips_comments_and_depth_overrides(self):
        text = "# header\n\nrnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 ; d=8\n8/8/8/8/8/8/8/K6k w - - 0 1\n"
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "suite.epd"
            path.write_text(text)
            self.assertEqual(
                selfplay.read_fens(path),
                ["rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "8/8/8/8/8/8/8/K6k w - - 0 1"],
            )


if __name__ == "__main__":
    unittest.main()
