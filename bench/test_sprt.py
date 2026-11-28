#!/usr/bin/env python3
"""Tests for the pieces of sprt.py that decide what a match result means."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sprt

META = {"elo0": 0, "elo1": 5}
LOG = """Score of new vs old: 10 - 5 - 5  [0.625] 20
Elo difference: 88.7 +/- 90.0, LOS: 98.9 %, DrawRatio: 25.0 %
Score of new vs old: 30 - 10 - 20  [0.667] 60
Elo difference: 120.4 +/- 60.0, LOS: 99.9 %, DrawRatio: 33.3 %
SPRT: llr 2.95 (100.3%), lbound -2.94, ubound 2.94 - H1 was accepted
"""


class Parse(unittest.TestCase):
    def test_uses_last_score_and_verdict(self):
        r = sprt.parse(LOG, META)
        self.assertEqual((r["w"], r["l"], r["d"], r["games"]), (30, 10, 20, 60))
        self.assertEqual((r["elo"], r["err"]), (120.4, 60.0))
        self.assertEqual((r["llr"], r["verdict"]), (2.95, "H1"))

    def test_empty_log_has_no_games(self):
        r = sprt.parse("", META)
        self.assertEqual(r["games"], 0)
        self.assertIsNone(r["verdict"])

    def test_running_log_gives_estimate_not_verdict(self):
        r = sprt.parse(LOG.rsplit("SPRT:", 1)[0], META)
        self.assertIsNone(r["verdict"])
        self.assertIn("llr_est", r)


def fc_block(games, w, l, d, ptnml, llr, elo="12.30 +/- 8.10"):
    return f"""--------------------------------------------------
Results of new vs old (10+0.1, 1t, 64MB, UHO_Lichess_4852_v1.epd):
Elo: {elo}, nElo: 20.10 +/- 13.20
LOS: 99.85 %, DrawRatio: 41.20 %, PairsRatio: 1.31
Games: {games}, Wins: {w}, Losses: {l}, Draws: {d}, Points: {w + d / 2} (52.0 %)
Ptnml(0-2): [{', '.join(map(str, ptnml))}], WL/DD Ratio: 0.90
LLR: {llr} (77.0%) (-2.94, 2.94) [0.00, 5.00]
--------------------------------------------------
"""


FC_RUNNING = ("Started game 1 of 16000 (new vs old)\n" + fc_block(20, 8, 6, 6, [1, 2, 4, 2, 1], "0.10")
              + "Finished game 21 (new vs old): 1-0 {White wins by adjudication}\n"
              + fc_block(40, 16, 10, 14, [1, 4, 8, 5, 2], "0.42"))
# What fastchess 1.8.3 prints when the game cap is reached with the LLR still inside the bounds:
# the closing line claims H1 although nothing was decided.
FC_CAP = (FC_RUNNING + fc_block(16000, 5000, 4800, 6200, [500, 1900, 3200, 1950, 450], "2.10")
          + "SPRT ([0.00, 5.00]) completed - H1 was accepted\nFinished match\n"
          "Total Time: 04:31:07 (hours:minutes:seconds)\n")
FC_H1 = (FC_RUNNING + fc_block(5200, 1800, 1500, 1900, [100, 600, 1100, 700, 100], "2.95")
         + "SPRT ([0.00, 5.00]) completed - H1 was accepted\nFinished match\nTotal Time: 01:02:03 (hours:minutes:seconds)\n")
FC_H0 = FC_RUNNING + fc_block(3000, 900, 1000, 1100, [120, 400, 600, 300, 80], "-2.96", "-11.60 +/- 9.00")


class ParseFastchess(unittest.TestCase):
    def test_running_uses_last_block_and_has_no_verdict(self):
        r = sprt.parse(FC_RUNNING, META)
        self.assertEqual((r["games"], r["w"], r["l"], r["d"]), (40, 16, 10, 14))
        self.assertEqual(r["penta"], [1, 4, 8, 5, 2])
        self.assertEqual((r["llr"], r["llr_bounds"]), (0.42, [-2.94, 2.94]))
        self.assertEqual((r["elo"], r["err"]), (12.3, 8.1))
        self.assertIsNone(r["verdict"])

    def test_llr_over_the_upper_bound_is_h1(self):
        r = sprt.parse(FC_H1, META)
        self.assertEqual((r["verdict"], r["llr"], r["games"], r["wall_s"]), ("H1", 2.95, 5200, 3723))

    def test_llr_under_the_lower_bound_is_h0(self):
        r = sprt.parse(FC_H0, META)
        self.assertEqual((r["verdict"], r["elo"]), ("H0", -11.6))

    def test_cap_reached_is_not_h1_despite_the_closing_line(self):
        r = sprt.parse(FC_CAP, META)
        self.assertEqual((r["games"], r["llr"]), (16000, 2.1))
        self.assertIsNone(r["verdict"])


class FastchessCommand(unittest.TestCase):
    def setUp(self):
        self.cmd = sprt.fastchess_cmd("/fc", "/cand", "/base", "/book.epd", "/out/games.pgn", 8000, 0, 5, "4+0.04")

    def test_pairs_and_pentanomial_logistic_sprt(self):
        c = self.cmd
        self.assertEqual(c[0], "/fc")
        self.assertIn("-repeat", c)
        self.assertEqual(c[c.index("-games") + 1], "2")
        self.assertEqual(c[c.index("-rounds") + 1], "8000")
        self.assertEqual(c[c.index("-report") + 1], "penta=true")
        i = c.index("-sprt")
        self.assertEqual(c[i + 1:i + 6], ["elo0=0", "elo1=5", "alpha=0.05", "beta=0.05", "model=logistic"])

    def test_candidate_is_new_and_base_is_old(self):
        c = self.cmd
        self.assertEqual(c[c.index("-engine") + 1:c.index("-engine") + 3], ["name=new", "cmd=/cand"])
        self.assertIn("cmd=/base", c)
        self.assertIn("tc=4+0.04", c)

    def test_at_most_16_games_at_once(self):
        self.assertLessEqual(int(self.cmd[self.cmd.index("-concurrency") + 1]), 16)


class LocalScript(unittest.TestCase):
    def test_match_waits_on_the_shared_lock_and_runs_niced_on_the_p_cores(self):
        script = sprt.local_script(Path("/w/sprt/m"), ["/fc", "-x"], lock=Path("/h/.cache/lemonate-sprt.lock"))
        lock = script.index("flock /h/.cache/lemonate-sprt.lock")
        self.assertLess(lock, script.index("echo started="))  # started only once the lock is held
        self.assertIn("taskset -c 0-15 nice -n 10 /fc -x > log", script)
        self.assertTrue(script.rstrip().endswith("> finished"))

    def test_default_lock_is_the_machine_wide_one(self):
        self.assertEqual(sprt.LOCAL_LOCK, Path.home() / ".cache" / "lemonate-sprt.lock")


class Cancel(unittest.TestCase):
    def test_never_targets_its_own_shell(self):
        # A caller's shell line can name the match directory (`... cancel m; tail sprt/m/log`).
        import os
        self.assertTrue({os.getpid(), os.getppid()} <= sprt.ancestors())


class Wait(unittest.TestCase):
    def test_a_cancelled_match_ends_the_wait(self):
        import argparse
        with tempfile.TemporaryDirectory() as d:
            old = sprt.WORK
            sprt.WORK = Path(d)
            (Path(d) / "m.cancelled").write_text("{}")
            try:
                with self.assertRaises(SystemExit) as cm:
                    sprt.wait(argparse.Namespace(name="m"))
                self.assertIn("no such match", str(cm.exception.code))
            finally:
                sprt.WORK = old


class Names(unittest.TestCase):
    def test_rejects_paths_and_dots(self):
        for bad in ("../x", "a/b", "", "-x", "a b", "a;rm", ".."):
            with self.assertRaises(SystemExit, msg=bad):
                sprt.check_name(bad)

    def test_accepts_normal_names(self):
        for ok in ("0029-lmp-improving-stack", "pipeline-check", "a.b_c"):
            self.assertEqual(sprt.check_name(ok), ok)


class LocalState(unittest.TestCase):
    """status_many reads a local (bawn) match from its directory: finished + rc decide the state."""

    def state(self, files):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            for name, text in files.items():
                (d / name).write_text(text)
            old = sprt.WORK
            sprt.WORK = d
            try:
                (d / "m.json").write_text(
                    '{"name": "m", "dir": "%s", "runner": "bawn", "elo0": 0, "elo1": 5}' % t)
                return sprt.status_many(["m"])[0]
            finally:
                sprt.WORK = old

    def test_queued_running_finished(self):
        self.assertEqual(self.state({})["state"], "QUEUED")
        self.assertEqual(self.state({"started": "x"})["state"], "RUNNING")
        done = self.state({"started": "x", "finished": "finished=1 rc=0\n", "log": LOG})
        self.assertEqual((done["state"], done["verdict"]), ("FINISHED", "H1"))

    def test_crash_is_failed_not_inconclusive(self):
        r = self.state({"started": "x", "finished": "finished=1 rc=137\n"})
        self.assertEqual(r["state"], "FAILED")
        self.assertEqual(r["verdict"], "match process failed")

    def test_fastchess_cap_reached_reads_inconclusive(self):
        r = self.state({"started": "started=100", "finished": "finished=400 rc=0\n", "log": FC_CAP})
        self.assertEqual((r["state"], r["verdict"]), ("FINISHED", "inconclusive (game cap reached)"))
        self.assertEqual(r["wall_s"], 300)

    def test_finished_with_no_games_is_not_a_cap_result(self):
        r = self.state({"started": "x", "finished": "finished=1 rc=0\n"})
        self.assertEqual(r["verdict"], "no games played")


if __name__ == "__main__":
    unittest.main()
