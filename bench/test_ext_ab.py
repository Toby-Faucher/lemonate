"""Unit tests for bench/ext_ab.py (no engines, no network)."""
import math
import unittest

import ext_ab

LOG = """Finished game 1 (v vs sf2700): 1-0 {White mates}
Finished game 2 (sf2700 vs v): 1-0 {White mates}
Finished game 3 (v vs sf2700): 1/2-1/2 {Draw by adjudication}
Finished game 4 (sf2700 vs v): 0-1 {Black wins}
Started game 5 of 1000
"""


class Parse(unittest.TestCase):
    def test_counts_wins_losses_draws_of_v(self):
        self.assertEqual(ext_ab.parse_results(LOG), (2, 1, 1))

    def test_other_name(self):
        self.assertEqual(ext_ab.parse_results(LOG, "sf2700"), (1, 2, 1))


class Maths(unittest.TestCase):
    def test_even_score_is_zero_elo(self):
        e, err, n, s = ext_ab.strength(40, 40, 20)
        self.assertAlmostEqual(e, 0.0)
        self.assertEqual((n, s), (100, 0.5))
        self.assertGreater(err, 0)

    def test_known_score(self):
        # the net 11b match of the night: 280-427-293 -> score 0.4265 -> -51.4 Elo
        e, err, n, s = ext_ab.strength(280, 427, 293)
        self.assertAlmostEqual(e, -51.4, places=1)
        self.assertAlmostEqual(err, 18.2, places=1)
        self.assertEqual(n, 1000)

    def test_difference(self):
        a, b = ext_ab.strength(280, 427, 293), ext_ab.strength(223, 489, 288)
        d, err = ext_ab.difference(a, b)
        self.assertAlmostEqual(d, 43.25, places=1)
        self.assertAlmostEqual(err, math.hypot(a[1], b[1]))
        self.assertAlmostEqual(err, 26.0, places=1)

    def test_no_games(self):
        self.assertIsNone(ext_ab.strength(0, 0, 0))


if __name__ == "__main__":
    unittest.main()
