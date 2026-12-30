"""Unit tests for bench/ext_ab.py (no engines, no network)."""
import math
import unittest

import ext_ab
import ext_ab_pool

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


def pgn(*games):
    out = []
    for i, (fen, white, black, res) in enumerate(games):
        out.append(f'[Event "Fastchess Tournament"]\n[Round "{i + 1}"]\n[White "{white}"]\n[Black "{black}"]\n'
                   f'[Result "{res}"]\n[SetUp "1"]\n[FEN "{fen}"]\n\n1. e4 e5 {res}\n')
    return "\n".join(out)


class Blocks(unittest.TestCase):
    def games(self, results):
        """Two games per opening (v white, v black) from {opening: (result as v white, result as v black)}."""
        g = []
        for fen, (rw, rb) in results.items():
            g.append((fen, "v", "sf", rw))
            g.append((fen, "sf", "v", rb))
        return g

    def test_read_games_and_scores(self):
        text = pgn(("f1", "v", "sf", "1-0"), ("f1", "sf", "v", "1/2-1/2"), ("f2", "sf", "v", "1-0"))
        games = ext_ab.read_games(text)
        self.assertEqual(games[0], ("f1", "v", "sf", "1-0"))
        self.assertEqual(ext_ab.opening_scores(games), {"f1": [1.0, 0.5], "f2": [0.0]})

    def test_unusable_games_are_refused(self):
        with self.assertRaises(ValueError):
            ext_ab.opening_scores([("f", "a", "b", "1-0")])          # another pairing
        with self.assertRaises(ValueError):
            ext_ab.opening_scores([("f", "v", "sf", "*")])           # unfinished

    def test_identical_arms_have_zero_difference(self):
        res = {f"f{i}": (r, r2) for i, (r, r2) in enumerate([("1-0", "0-1"), ("1/2-1/2", "1/2-1/2"), ("0-1", "1-0")] * 4)}
        s = ext_ab.opening_scores(self.games(res))
        d, err, n = ext_ab.block_difference(s, s)
        self.assertAlmostEqual(d, 0.0)
        self.assertAlmostEqual(err, 0.0)
        self.assertEqual(n, 12)

    def test_better_candidate_is_positive(self):
        base = {f"f{i}": ("1/2-1/2", "0-1") for i in range(10)}
        cand = {f"f{i}": ("1-0", "0-1") if i % 2 else ("1/2-1/2", "0-1") for i in range(10)}
        d, err, n = ext_ab.block_difference(ext_ab.opening_scores(self.games(base)), ext_ab.opening_scores(self.games(cand)))
        self.assertGreater(d, 0)
        self.assertGreater(err, 0)
        self.assertEqual(n, 10)

    def test_only_shared_openings_count(self):
        a = ext_ab.opening_scores(self.games({"f1": ("1-0", "0-1"), "f2": ("1/2-1/2", "1/2-1/2"), "f3": ("0-1", "1-0")}))
        b = ext_ab.opening_scores(self.games({"f2": ("1-0", "0-1"), "f3": ("0-1", "1-0"), "f9": ("1-0", "1-0")}))
        self.assertEqual(ext_ab.block_difference(a, b)[2], 2)

    def test_degenerate_inputs(self):
        s = ext_ab.opening_scores(self.games({"f1": ("1-0", "0-1")}))
        with self.assertRaises(ValueError):
            ext_ab.block_difference(s, s)        # one opening
        win = ext_ab.opening_scores(self.games({"f1": ("1-0", "0-1"), "f2": ("1-0", "0-1")}))
        with self.assertRaises(ValueError):
            ext_ab.block_difference(win, win)    # a score of 1: no Elo


class PoolTest(unittest.TestCase):
    @staticmethod
    def side(results):
        """(log, PGN) of a run: {opening: (result as White, result as Black)}."""
        log, pgn = [], []
        for fen, pair in results.items():
            for (white, black), res in zip((("v", "sf"), ("sf", "v")), pair):
                log.append(f"Finished game {len(log) + 1} ({white} vs {black}): {res} {{x}}")
                pgn += ['[Event "e"]', f'[White "{white}"]', f'[Black "{black}"]', f'[Result "{res}"]', f'[FEN "{fen}"]', ""]
        return "\n".join(log), "\n".join(pgn)

    def test_an_opening_drawn_by_two_seeds_is_two_blocks(self):
        win, draw, loss = ("1-0", "0-1"), ("1/2-1/2", "1/2-1/2"), ("0-1", "1-0")
        run = {"base": self.side({"f1": loss, "f2": draw}), "cand": self.side({"f1": draw, "f2": win})}
        other = {"base": self.side({"f1": loss, "f3": win}), "cand": self.side({"f1": draw, "f3": draw})}
        r = ext_ab_pool.pool([run, other])
        self.assertEqual(r["W"], {"base": [2, 4, 2], "cand": [2, 0, 6]})
        self.assertEqual(r["blocks"][2], 4)
        # Every game weighs the same, so the blocks give the per-game difference.
        self.assertAlmostEqual(r["blocks"][0], r["diff"][0])


if __name__ == "__main__":
    unittest.main()
