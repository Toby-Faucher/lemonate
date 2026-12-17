#!/usr/bin/env python3
"""Tests for bench/race.py (`sprt.py race`): no real games. The controller runs in-process with a fake batch
player that writes PGNs, and end to end (detached, on a private lock) with a fake fastchess."""
import argparse
import contextlib
import io
import json
import os
import random
import signal
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import batch
import race
import sprt

SETTINGS = (0, 10, 0.05, 0.2)
# Cycles of pair results (the candidate's two games). The [0, 10] LLR grows with the mean score, about +2.8
# after 100 pairs of GOOD (H1 near pair 98), -1.56 (H0) near pair 54 of BAD; FLAT stays near 0.
GOOD = ["WW", "WD", "DD", "WL", "LD", "WW", "WD", "WW"]
BAD = ["LL", "LD", "DD", "WL", "WD", "LL", "LD", "LL"]
FLAT = ["WW", "LL"]


def pgn_game(rnd, white, black, result):
    return (f'[Event "x"]\n[Site "y"]\n[Round "{rnd}"]\n[White "{white}"]\n[Black "{black}"]\n'
            f'[Result "{result}"]\n\n1. e4 e5 {{+0.1/10 0.5s}} {result}\n\n')


def pgn_pair(rnd, first, second):
    """A pair of the candidate ('new'): its results in game 1 (white) and game 2 (black), as W / D / L."""
    res = {"W": ("1-0", "0-1"), "D": ("1/2-1/2", "1/2-1/2"), "L": ("0-1", "1-0")}
    return pgn_game(rnd, "new", "old", res[first][0]) + pgn_game(rnd, "old", "new", res[second][1])


def quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return fn(*a, **kw)


class Player:
    """A fake batch player: each arm's pairs follow a fixed cycle of results (by pair index, so a batch played
    again gives the same pairs). Records every call. `fail(arm, start, n)` -> error text, or None."""

    def __init__(self, outcomes, fail=None, on_call=None):
        self.outcomes, self.fail, self.on_call = outcomes, fail, on_call
        self.calls = []

    def __call__(self, rc, job, bdir):
        book = race.batch_book(rc, job, bdir)
        n = len(self.calls)
        self.calls.append((job["arm"], job["start"], job["pairs"], book.read_text()))
        if self.on_call:
            self.on_call(rc, job, n)
        if self.fail and (err := self.fail(job["arm"], job["start"], n)):
            return "", err
        pat = self.outcomes[job["arm"]]
        return "".join(pgn_pair(r + 1, *pat[(job["start"] + r) % len(pat)]) for r in range(job["pairs"])), None


class RaceCase(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.root = Path(self.t.name)
        self.patches = [mock.patch.object(sprt, "WORK", self.root / "sprt"),
                        mock.patch.object(sprt, "LOCAL_LOCK", self.root / "lock"),
                        mock.patch.object(sprt, "FC", dict(sprt.FC, cpus="")),  # no pinning: a CI runner has few cores
                        mock.patch.object(race, "BACKOFF_S", 0)]
        for p in self.patches:
            p.start()
        sprt.WORK.mkdir()
        self.book = self.root / "book.epd"
        self.book.write_text("".join(f"8/8/8/8/8/8/8/{i % 8 + 1}K w - - 0 {i}\n" for i in range(1, 400)))

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.t.cleanup()

    def make(self, arms, games=400, budget=None, batch_pairs=2, workers=1, players=None, name="r"):
        arms = [(a, f"{i + 1}" * 40) for i, a in enumerate(arms)]
        players = players or {"fastchess": "/fc", "base": "/b", "arms": {a: f"/bin/{a}" for a, _ in arms}}
        return race.create(name, "0" * 40, arms, SETTINGS, "bawn", games, budget, "1+0.01", batch_pairs, workers, 7,
                           self.book, players)

    def play(self, d, player):
        rc = race.Race.load(d, player)
        err = quiet(rc.run)
        return rc, err

    def status(self, names):
        with mock.patch.object(sprt, "match_alive", return_value=False):
            return {r["name"]: r for r in sprt.status_many(names, cancelled=True)}


class Arms(unittest.TestCase):
    def test_names_and_counts(self):
        self.assertEqual(race.parse_arms(["a=x", "b=y"]), [("a", "x"), ("b", "y")])
        for bad in (["a=x"], ["a=x"] * 7, ["a=x", "a=y"], ["a=x", "b"], ["a=x", "../b=y"], ["a=x", "b="]):
            with self.assertRaises(SystemExit, msg=bad):
                race.parse_arms(bad)

    def test_six_arms_is_the_most(self):
        self.assertEqual(len(race.parse_arms([f"a{i}=x" for i in range(6)])), 6)


class Verdicts(RaceCase):
    def test_each_arm_ends_at_its_own_verdict_and_is_a_normal_match(self):
        d = self.make(["good", "bad", "flat"], budget=240)
        player = Player({"good": GOOD, "bad": BAD, "flat": FLAT})
        rc, err = self.play(d, player)
        self.assertIsNone(err)
        res = self.status(["good", "bad", "flat"])
        self.assertEqual({n: (r["state"], r["verdict"]) for n, r in res.items()},
                         {"good": ("FINISHED", "H1"), "bad": ("FINISHED", "H0"),
                          "flat": ("FINISHED", "stopped at budget (240 games)")})
        for n, r in res.items():
            # The score status reads (config.json) is the arm's games.pgn, pair for pair.
            digits = sprt.pair_digits((sprt.WORK / n / "games.pgn").read_text())
            self.assertEqual([digits.count(str(i)) for i in range(5)], r["penta"], n)
            self.assertEqual(r["games"], 2 * len(digits))
            self.assertEqual(r["games"], 2 * rc.state["arms"][n]["pairs"])
        self.assertEqual(res["flat"]["games"], 240)
        self.assertLess(res["good"]["llr"], 3.5)
        self.assertGreaterEqual(res["good"]["llr"], res["good"]["llr_bounds_exact"][1])
        self.assertLessEqual(res["bad"]["llr"], res["bad"]["llr_bounds_exact"][0])
        self.assertIn("race=H1", (sprt.WORK / "good" / "finished").read_text())

    def test_an_arm_is_checked_after_every_batch_not_only_at_the_end(self):
        d = self.make(["good", "flat"], batch_pairs=1)
        rc, _ = self.play(d, Player({"good": GOOD, "flat": FLAT}))
        st = rc.state["arms"]["good"]
        self.assertEqual(st["status"], "H1")
        # One pair fewer and the LLR was still inside the bounds.
        cells = dict(st["cells"], WW=st["cells"]["WW"] - 1)
        self.assertIsNone(race.judge(cells, rc.cfg)[0])

    def test_the_verdict_is_the_one_status_reads(self):
        cells = dict.fromkeys(race.CELLS, 0)
        cells.update(LL=3, LD=10, WL=8, DD=12, WD=9, WW=4)
        cfg = dict(zip(("elo0", "elo1", "alpha", "beta"), SETTINGS))
        st = sprt.penta_stats(race.penta(cells), *SETTINGS)
        self.assertAlmostEqual(race.judge(cells, cfg)[1], st["llr"])
        self.assertEqual(race.wld(cells), (8 + 9 + 8, 6 + 10 + 8, 10 + 24 + 9))


class Scheduling(RaceCase):
    def test_arms_move_in_lockstep_on_the_same_openings(self):
        d = self.make(["a", "b", "c"], budget=40)
        player = Player({"a": ["WW", "LL"], "b": ["WL", "DD"], "c": ["LL", "WW"]})
        self.play(d, player)
        order = [(a, s) for a, s, _, _ in player.calls]
        self.assertEqual(order[:6], [("a", 0), ("b", 0), ("c", 0), ("a", 2), ("b", 2), ("c", 2)])
        books = {}
        for arm, start, pairs, text in player.calls:
            books.setdefault(start, set()).add(text)
            self.assertEqual(len(text.splitlines()), pairs)
        self.assertTrue(all(len(v) == 1 for v in books.values()))  # every arm got pair k's opening k
        openings = (d / "openings.epd").read_text().splitlines()
        self.assertEqual(books[2], {"\n".join(openings[2:4]) + "\n"})

    def test_an_arm_that_ends_frees_its_share_for_the_others(self):
        d = self.make(["good", "bad", "flat"], budget=240)
        player = Player({"good": GOOD, "bad": BAD, "flat": FLAT})
        rc, _ = self.play(d, player)
        arms = [a for a, *_ in player.calls]
        last_bad = max(i for i, a in enumerate(arms) if a == "bad")
        self.assertNotIn("bad", arms[last_bad + 1:])
        self.assertGreater(len(arms) - last_bad - 1, 0)
        self.assertEqual(arms.count("bad") * 2, rc.state["arms"]["bad"]["pairs"])
        self.assertEqual(rc.state["arms"]["flat"]["pairs"], 120)

    def test_batches_of_a_decided_arm_in_play_are_stopped_and_not_counted(self):
        d = self.make(["a", "b"], batch_pairs=2, workers=2)
        rc = race.Race.load(d, None)
        j1, j2 = rc.dispatch(), rc.dispatch()
        self.assertEqual((j1["arm"], j2["arm"]), ("a", "b"))
        j3 = rc.dispatch()  # a's second batch, in play while its first decides it
        self.assertEqual(j3["arm"], "a")
        rc.state["arms"]["a"]["cells"].update(LL=24, LD=16, DD=8, WL=8, WD=8)  # 64 pairs of BAD: past H0 already
        quiet(rc.finish, j1, pgn_pair(1, "L", "L") + pgn_pair(2, "L", "L"), None)
        self.assertEqual(rc.state["arms"]["a"]["status"], "H0")
        self.assertTrue(j3["cancel"].is_set())
        before = dict(rc.state["arms"]["a"]["cells"])
        quiet(rc.finish, j3, pgn_pair(1, "W", "W") + pgn_pair(2, "W", "W"), None)
        self.assertEqual(rc.state["arms"]["a"]["cells"], before)
        self.assertFalse(j2["cancel"].is_set())
        self.assertEqual(rc.dispatch()["arm"], "b")  # only b is left

    def test_a_failed_batch_is_played_again_on_the_same_openings(self):
        d = self.make(["a", "b"], budget=20)
        player = Player({"a": ["WW", "LL"], "b": ["WL"]}, fail=lambda arm, start, n: "boom" if n == 0 else None)
        rc, err = self.play(d, player)
        self.assertIsNone(err)
        self.assertEqual(player.calls[0][:2], ("a", 0))
        again = [c for c in player.calls[1:] if c[:2] == ("a", 0)]
        self.assertEqual(len(again), 1)
        self.assertEqual(again[0][3], player.calls[0][3])
        self.assertEqual(rc.state["arms"]["a"]["pairs"], 10)
        events = [json.loads(x) for x in (d / "events.jsonl").read_text().splitlines()]
        self.assertTrue(any(e.get("error") == "boom" for e in events))

    def test_five_failures_in_a_row_stop_the_race(self):
        d = self.make(["a", "b"])
        rc, err = self.play(d, Player({"a": ["WW"], "b": ["WW"]}, fail=lambda *_: "no games"))
        self.assertIn("5 batches in a row failed", err)
        self.assertFalse((sprt.WORK / "a" / "finished").exists())

    def test_a_short_pgn_is_a_failed_batch(self):
        d = self.make(["a", "b"], batch_pairs=2)
        rc = race.Race.load(d, None)
        job = rc.dispatch()
        quiet(rc.finish, job, pgn_pair(1, "W", "W"), None)
        self.assertEqual(rc.state["arms"]["a"]["pairs"], 0)
        self.assertEqual(rc.state["arms"]["a"]["retry"], [[0, 2]])

    def test_an_arm_cancelled_by_hand_leaves_the_race(self):
        d = self.make(["a", "b", "c"], budget=40)

        def cancel_b(rc, job, n):
            if n == 4:
                quiet(sprt.cancel, argparse.Namespace(name="b"))
        player = Player({"a": ["WW", "LL"], "b": ["WW", "LL"], "c": ["WW", "LL"]}, on_call=cancel_b)
        rc, err = self.play(d, player)
        self.assertIsNone(err)
        self.assertEqual(rc.state["arms"]["b"]["status"], "cancelled")
        self.assertFalse((sprt.WORK / "b" / "finished").exists())
        res = self.status(["a", "b", "c"])
        self.assertEqual(res["b"]["state"], "CANCELLED")
        self.assertEqual((res["a"]["games"], res["c"]["games"]), (40, 40))
        self.assertLess(res["b"]["games"], 40)


class Resume(RaceCase):
    def test_a_killed_race_resumes_and_counts_each_pair_once(self):
        d = self.make(["a", "b"], budget=40, workers=2)
        outcomes = {"a": ["WW", "LL", "WD"], "b": ["LD", "WL", "WW"]}

        def kill_at_7(rc, job, n):
            if n == 7:
                rc.stop.set()  # what SIGTERM does
        rc, err = self.play(d, Player(outcomes, on_call=kill_at_7))
        self.assertIsNone(err)
        self.assertTrue(rc.stop.is_set())
        saved = json.loads((d / "state.json").read_text())
        self.assertTrue(any(st["retry"] for st in saved["arms"].values()))  # batches in play, given back
        # A batch appended to games.pgn after the last save (a kill between the two) is cut off on load.
        with open(sprt.WORK / "a" / "games.pgn", "a") as f:
            f.write(pgn_pair(99, "W", "W"))
        rc2, err = self.play(d, Player(outcomes))
        self.assertIsNone(err)
        res = self.status(["a", "b"])
        for n in ("a", "b"):
            digits = sprt.pair_digits((sprt.WORK / n / "games.pgn").read_text())
            self.assertEqual(len(digits), 20, n)
            self.assertEqual([digits.count(str(i)) for i in range(5)], res[n]["penta"])
            self.assertEqual(res[n]["verdict"], "stopped at budget (40 games)")
            # every pair index 0-19 played exactly once: results cycle by pair index, so the counts are known
            score = {"W": 1, "D": 0.5, "L": 0}
            want = sorted(str(int(2 * (score[x] + score[y]))) for x, y in (outcomes[n][k % 3] for k in range(20)))
            self.assertEqual(sorted(digits), want, n)


class States(RaceCase):
    """status_many and queue read an arm from its files and its race's controller."""

    def arm(self, files, alive, race_files=None):
        d = self.make(["a", "b"])
        for name, text in files.items():
            (sprt.WORK / "a" / name).write_text(text)
        for name, text in (race_files or {}).items():
            (d / name).write_text(text)
        with mock.patch.object(sprt, "match_alive", return_value=alive) as ma:
            res = sprt.status_many(["a"])[0]
        if ma.called:  # asked about the race's directory, not the arm's
            self.assertEqual(ma.call_args.args[0], d)
        return res

    def test_queued_running_stopped_failed_finished(self):
        self.assertEqual(self.arm({}, True)["state"], "QUEUED")
        self.assertEqual(self.arm({"started": "started=1"}, True)["state"], "RUNNING")
        self.assertEqual(self.arm({"started": "started=1"}, False)["state"], "STOPPED")
        self.assertEqual(self.arm({"started": "started=1"}, False, {"finished": "finished=2 rc=130\n"})["state"], "STOPPED")
        failed = self.arm({"started": "started=1"}, False, {"finished": "finished=2 rc=1\n"})
        self.assertEqual((failed["state"], failed["verdict"]), ("FAILED", "match process failed"))
        done = self.arm({"started": "started=1", "finished": "finished=2 rc=0 race=cap\n"}, False)
        self.assertEqual((done["state"], done["verdict"]), ("FINISHED", "no games played"))

    def test_queue_flags_an_arm_whose_controller_is_gone(self):
        d = self.make(["a", "b"])
        (sprt.WORK / "a" / "started").write_text("started=1")
        meta = sprt.read_meta("a")
        res = {"name": "a", "state": "RUNNING", "games": 0}
        alive = sprt.queue_row(res, meta, self.root, {1: f"python3 sprt.py race _run {d}"})
        self.assertEqual((alive["state"], alive["race"]), ("running", "r"))
        gone = sprt.queue_row(res, meta, self.root, {1: "bash"})
        self.assertEqual(gone["state"], "stalled")
        self.assertIn("race resume r", gone["note"])

    def test_an_arm_cannot_be_paused_or_resumed_alone(self):
        self.make(["a", "b"])
        with self.assertRaises(SystemExit) as cm:
            sprt.local_meta("a", "be paused")
        self.assertIn("race cancel r", str(cm.exception.code))


class Commands(RaceCase):
    def test_a_batch_plays_one_game_at_a_time_with_no_sprt_of_its_own(self):
        cfg = {"fastchess": "/fc", "base_bin": "/b", "elo0": 0, "elo1": 10, "alpha": 0.05, "beta": 0.2,
               "tc": "10+0.1", "cpus": "0-15"}
        cmd = race.local_cmd(cfg, "/c", "/w/book.epd", "/w/games.pgn", 4)
        self.assertEqual(cmd[:6], ["taskset", "-c", "0-15", "nice", "-n", "10"])
        self.assertNotIn("-sprt", cmd)
        self.assertEqual(cmd[cmd.index("-concurrency") + 1], "1")
        self.assertEqual(cmd[cmd.index("-rounds") + 1], "4")
        self.assertIn("order=sequential", cmd)
        self.assertIn("cmd=/c", cmd[cmd.index("name=new") + 1])
        self.assertIn("cmd=/b", cmd[cmd.index("name=old") + 1])
        normal = sprt.fastchess_cmd("/fc", "/c", "/b", "/book", "/g.pgn", 8000, 0, 10)
        self.assertIn("-sprt", normal)
        self.assertIn("order=random", normal)
        self.assertEqual(normal[normal.index("-concurrency") + 1], "16")

    def test_a_batch_host_batch_has_no_sprt_of_its_own(self):
        cmd = batch.remote_cmd("c", "b", "book.epd", 32, 0, 10, 0.05, 0.2, "logistic", "10+0.1",
                               sprt_test=False, order="sequential")
        self.assertNotIn("-sprt", cmd)
        self.assertIn("order=sequential", cmd)
        self.assertIn("-sprt", batch.remote_cmd("c", "b", "book.epd", 32, 0, 10, 0.05, 0.2, "logistic", "10+0.1"))

    def start(self, arms=("a=x", "b=y"), **kw):
        args = dict(name="r", base="base", arms=list(arms), elo0=None, elo1=None, alpha=None, beta=None, guard=False,
                    games=None, arm_games=None, tc=None, runner="bawn", batch_pairs=None, workers=None, seed=3,
                    force=False)
        args.update(kw)
        players = {"fastchess": "/fc", "base": "/b", "arms": {a.split("=")[0]: f"/bin/{a}" for a in arms}}
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(sprt, "resolve", lambda r: r.ljust(40, "0")), \
                mock.patch.object(race, "build_players", return_value=players), \
                mock.patch.object(sprt, "ensure_book", return_value=self.book), \
                mock.patch.object(race, "launch") as launch, \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            race.start(argparse.Namespace(**args))
        return launch, out.getvalue(), err.getvalue()

    def test_start_writes_the_race_and_one_normal_match_per_arm(self):
        launch, out, _ = self.start(arm_games=3000)
        d = sprt.WORK / race.RACES / "r"
        launch.assert_called_once_with(d)
        cfg = json.loads((d / "race.json").read_text())
        self.assertEqual((cfg["elo0"], cfg["elo1"], cfg["alpha"], cfg["beta"], cfg["game_cap"], cfg["budget"]),
                         (0, 10, 0.05, 0.2, 16000, 3000))
        self.assertEqual((cfg["workers"], cfg["batch_pairs"], cfg["lock"]), (16, 4, str(sprt.LOCAL_LOCK)))
        self.assertEqual(len((d / "openings.epd").read_text().splitlines()), 8000)
        meta = sprt.read_meta("a")
        self.assertEqual((meta["race"], meta["runner"], meta["budget"], meta["dir"]), ("r", "bawn", 3000, str(sprt.WORK / "a")))
        self.assertIn("each arm's power card: SPRT [0, 10] alpha 0.05 beta 0.2", out)
        self.assertIn("chance that one of them reads H1 is about 10%", out)
        self.assertIn("confirm it with a normal SPRT", out)
        with self.assertRaises(SystemExit):  # the same names again
            self.start()

    def test_batch_runner_plays_one_batch_at_a_time_and_waits_for_plain_batch_matches(self):
        self.start(runner="batch", name="r1")
        cfg = json.loads((sprt.WORK / race.RACES / "r1" / "race.json").read_text())
        self.assertEqual((cfg["workers"], cfg["batch_pairs"], cfg["lock"]), (1, 32, str(race.BATCH_LOCK)))
        (sprt.WORK / "m").mkdir()
        sprt.write_meta({"name": "m", "runner": "batch", "dir": str(sprt.WORK / "m")})
        with self.assertRaises(SystemExit) as cm:
            self.start(runner="batch", name="r2", arms=("c=x", "d=y"))
        self.assertIn("one match process at a time", str(cm.exception.code))

    def test_record_writes_sprt_json_and_pairs_like_any_match(self):
        d = self.make(["good", "bad"])
        self.play(d, Player({"good": GOOD, "bad": BAD}))
        with mock.patch.object(sprt, "ROOT", self.root), mock.patch.object(sprt, "match_alive", return_value=False):
            quiet(sprt.record_match, "good", "0300-good")
        out = self.root / "research" / "experiments" / "0300-good"
        s = json.loads((out / "sprt.json").read_text())
        r = json.loads((out / "result.json").read_text())
        self.assertEqual((s["verdict"], s["race"]["name"], s["race"]["arms"]), ("H1", "r", ["good", "bad"]))
        self.assertEqual((s["alpha"], s["beta"], s["bounds"]), (0.05, 0.2, [0, 10]))
        self.assertIn("confirm with a normal SPRT", r["reason"])
        digits = (out / "pairs.txt").read_text().strip()
        self.assertEqual([digits.count(str(i)) for i in range(5)], s["penta"])


class Power(unittest.TestCase):
    def sim(self, elo, limit=8000, runs=1500):
        return race.simulate(elo, 0, 10, 0.05, 0.2, limit, 4, runs, random.Random(f"t{elo}"), 0.05)

    def test_without_a_budget_an_arm_has_the_sprts_error_rates(self):
        p_null, _, g_null = self.sim(0)
        p_alt, _, g_alt = self.sim(10)
        self.assertLess(p_null, 0.05 / 0.8 + 0.01)
        self.assertLess(abs(p_alt - 0.8), 0.04)
        # Expected games are the power card's (a Brownian model of the same walk), within simulation noise.
        for elo, g in ((0, g_null), (10, g_alt)):
            card = sprt.power_row(elo, 0, 10, 0.05, 0.2, 0.05)[1]
            self.assertLess(abs(g - card) / card, 0.1, (elo, g, card))

    def test_a_budget_saves_games_and_costs_power_but_never_adds_false_winners(self):
        for elo in (0, 5, 10):
            p, _, g = self.sim(elo)
            q, _, h = race.simulate(elo, 0, 10, 0.05, 0.2, 1000, 4, 1500, random.Random(f"t{elo}"), 0.05)
            self.assertLessEqual(q, p, elo)
            self.assertLess(h, g, elo)
        self.assertLess(race.simulate(10, 0, 10, 0.05, 0.2, 1000, 4, 1500, random.Random("t10"), 0.05)[0], 0.75)

    def test_the_power_command_prints_both_columns_and_the_family_line(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            race.power(argparse.Namespace(elo0=None, elo1=None, alpha=None, beta=None, guard=False, games=None,
                                          arm_games=4000, batch_pairs=None, arms=6, runs=200, seed=1))
        text = out.getvalue()
        self.assertIn("arm budget 4000 games", text)
        self.assertIn("| no budget", text)
        self.assertIn("with 6 arms at elo0", text)


# Stands in for fastchess in the end-to-end tests: writes `-rounds` game pairs to the -pgnout file, the
# candidate's results chosen by its binary's name (a cycle per batch: batches of 8 pairs play GOOD and BAD whole),
# FAKE_DELAY seconds per pair; exits 0.
FAKE_FASTCHESS = r"""#!/usr/bin/env python3
import os, sys, time
argv = sys.argv[1:]
rounds = int(argv[argv.index("-rounds") + 1])
pgn = next(a.split("=", 1)[1] for a in argv if a.startswith("file=") and a.endswith(".pgn"))
book = next(a.split("=", 1)[1] for a in argv if a.startswith("file=") and a.endswith(".epd"))
assert len(open(book).read().splitlines()) == rounds, "one opening per pair"
assert "-sprt" not in argv and argv[argv.index("-concurrency") + 1] == "1"
kind = os.path.basename(argv[argv.index("name=new") + 1].split("=", 1)[1])
GOOD = ["WW", "WD", "DD", "WL", "LD", "WW", "WD", "WW"]
BAD = ["LL", "LD", "DD", "WL", "WD", "LL", "LD", "LL"]
res = {"good": GOOD, "bad": BAD, "flat": ["WW", "LL"]}[kind]
first, second = {"W": "1-0", "D": "1/2-1/2", "L": "0-1"}, {"W": "0-1", "D": "1/2-1/2", "L": "1-0"}
def game(r, w, b, result):
    return f'[Event "x"]\n[Round "{r}"]\n[White "{w}"]\n[Black "{b}"]\n[Result "{result}"]\n\n1. e4 {result}\n\n'
with open(pgn, "w") as f:
    for r in range(1, rounds + 1):
        time.sleep(float(os.environ.get("FAKE_DELAY", "0")))
        a, b = res[(r - 1) % len(res)]
        f.write(game(r, "new", "old", first[a]) + game(r, "old", "new", second[b]))
        f.flush()
"""


class EndToEnd(RaceCase):
    """The detached controller (`sprt.py race _run`) on a private lock, with the fake fastchess above."""

    def setUp(self):
        super().setUp()
        fake = self.root / "fastchess"
        fake.write_text(FAKE_FASTCHESS)
        fake.chmod(0o755)
        bins = self.root / "bin"
        bins.mkdir()
        for k in ("good", "bad", "flat", "base"):
            (bins / k).write_text("")
        self.players = {"fastchess": str(fake), "base": str(bins / "base"),
                        "arms": {k: str(bins / k) for k in ("good", "bad", "flat")}}
        self.env = mock.patch.dict(os.environ, FAKE_DELAY="0")
        self.env.start()

    def tearDown(self):
        sprt.kill_all(sprt.dir_pattern(sprt.WORK / race.RACES / "r"), signal.SIGKILL)
        self.env.stop()
        super().tearDown()

    def until(self, pred, what, timeout=60):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if pred():
                return
            time.sleep(0.1)
        log = sprt.WORK / race.RACES / "r" / "log"
        self.fail(f"timed out waiting for {what}; log: {log.read_text() if log.exists() else ''}")

    def arms(self):
        return {r["name"]: r for r in sprt.status_many(["good", "bad", "flat"], cancelled=True)}

    def test_a_race_plays_to_the_end_and_frees_the_lock(self):
        d = self.make(["good", "bad", "flat"], games=400, batch_pairs=8, workers=3, players=self.players)
        race.launch(d)
        self.until(lambda: (d / "finished").exists(), "the race to end")
        self.assertIn("rc=0", (d / "finished").read_text())
        res = self.arms()
        self.assertEqual({n: (r["state"], r["verdict"]) for n, r in res.items()},
                         {"good": ("FINISHED", "H1"), "bad": ("FINISHED", "H0"),
                          "flat": ("FINISHED", "inconclusive (game cap reached)")})
        self.assertEqual(res["flat"]["games"], 400)
        self.assertEqual(os.system(f"flock -n {sprt.LOCAL_LOCK} true"), 0)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            race.status(argparse.Namespace(names=["r"]))
        self.assertIn("race r: finished", out.getvalue())
        self.assertIn("winner good: confirm with  bench/sprt.py start good-confirm", out.getvalue())

    def test_a_race_waits_for_the_lock(self):
        d = self.make(["good", "bad"], games=40, players=self.players)
        import fcntl
        with open(sprt.LOCAL_LOCK, "a") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            race.launch(d)
            self.until(lambda: (d / "log").exists() and "waiting for" in (d / "log").read_text(), "the wait")
            self.assertEqual({r["state"] for r in self.arms().values() if r["name"] != "flat"}, {"QUEUED"})
        self.until(lambda: (d / "finished").exists(), "the race to end")

    def test_stop_resume_and_cancel(self):
        os.environ["FAKE_DELAY"] = "0.02"
        d = self.make(["good", "flat"], games=200, batch_pairs=2, workers=2, players=self.players)
        race.launch(d)
        self.until(lambda: self.arms()["flat"]["games"] >= 20, "some games")
        pid = int((d / "pid").read_text())
        os.kill(pid, signal.SIGTERM)  # an interrupt: the controller stops its batches and saves
        self.until(lambda: (d / "finished").exists(), "the controller to stop")
        self.assertIn("rc=130", (d / "finished").read_text())
        self.assertEqual(self.arms()["flat"]["state"], "STOPPED")
        quiet(race.resume, argparse.Namespace(name="r"))
        self.until(lambda: self.arms()["flat"]["state"] == "RUNNING", "the resumed race")
        quiet(race.cancel, argparse.Namespace(name="r", timeout=20))
        self.assertEqual(sprt.match_pids(sprt.dir_pattern(d)), [])
        res = self.arms()
        self.assertEqual(res["flat"]["state"], "CANCELLED")
        digits = sprt.pair_digits((sprt.WORK / "flat" / "games.pgn").read_text())
        self.assertEqual([digits.count(str(i)) for i in range(5)], res["flat"]["penta"])
        with self.assertRaises(SystemExit):
            race.resume(argparse.Namespace(name="r"))


if __name__ == "__main__":
    unittest.main()
