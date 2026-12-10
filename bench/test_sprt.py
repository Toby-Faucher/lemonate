#!/usr/bin/env python3
"""Tests for the pieces of sprt.py that decide what a match result means."""
import argparse
import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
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

    def test_one_thread_sets_no_threads_option(self):
        self.assertFalse(any(x.startswith("option.Threads") for x in self.cmd))

    def test_threads_reach_both_engines_and_keep_the_same_cores(self):
        c = sprt.fastchess_cmd("/fc", "/cand", "/base", "/book.epd", "/out/games.pgn", 8000, 0, 5, "4+0.04", 4)
        each = c.index("-each")
        self.assertIn("option.Threads=4", c[each:c.index("-games")])
        self.assertEqual(int(c[c.index("-concurrency") + 1]) * 4, sprt.FC["concurrency"])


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
                    quiet(sprt.wait, name="m")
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

    def state(self, files, alive=False):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            for name, text in files.items():
                (d / name).write_text(text)
            # A live process whose command line names the match directory, like the match's shell.
            proc = subprocess.Popen(["bash", "-c", "sleep 30", t]) if alive else None
            if proc:
                (d / "pid").write_text(str(proc.pid))
            old = sprt.WORK
            sprt.WORK = d
            try:
                (d / "m.json").write_text(
                    '{"name": "m", "dir": "%s", "runner": "bawn", "elo0": 0, "elo1": 5}' % t)
                return sprt.status_many(["m"])[0]
            finally:
                sprt.WORK = old
                if proc:
                    proc.kill()
                    proc.wait()

    def test_queued_running_finished(self):
        self.assertEqual(self.state({})["state"], "QUEUED")
        self.assertEqual(self.state({"started": "x"}, alive=True)["state"], "RUNNING")
        done = self.state({"started": "x", "finished": "finished=1 rc=0\n", "log": LOG})
        self.assertEqual((done["state"], done["verdict"]), ("FINISHED", "H1"))

    def test_started_with_no_process_left_is_stopped(self):
        # Killed from outside, shell included: no `finished` file, and the pid it wrote is gone.
        r = self.state({"started": "started=100", "pid": "999999999", "log": FC_CAP.split("Finished")[0]})
        self.assertEqual(r["state"], "STOPPED")
        self.assertIsNone(r["verdict"])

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


# Stands in for fastchess in the pause/resume test, with the behaviour of fastchess 1.8.3 that sprt.py relies
# on (checked by hand on bawn): a result block every few pairs, SIGINT saves the score to config.json in the
# working directory and exits 1 without a block, `-config file=F` continues from F's score up to its "rounds",
# and a finished match exits 0. One pair per 40 ms, results in a fixed cycle.
FAKE_FASTCHESS = r"""#!/usr/bin/env python3
import json, signal, sys, time
argv = sys.argv[1:]
if "-config" in argv:
    cfg = json.load(open(argv[argv.index("-config") + 1].split("=", 1)[1]))
else:
    cfg = {"rounds": int(argv[argv.index("-rounds") + 1]),
           "stats": {"new vs old": dict.fromkeys(["wins", "losses", "draws", "penta_WW", "penta_WD", "penta_WL",
                                                  "penta_DD", "penta_LD", "penta_LL"], 0)}}
st = cfg["stats"]["new vs old"]
def save():
    json.dump(cfg, open("config.json", "w"))
def block():
    g = st["wins"] + st["losses"] + st["draws"]
    p = [st["penta_LL"], st["penta_LD"], st["penta_WL"] + st["penta_DD"], st["penta_WD"], st["penta_WW"]]
    print("Results of new vs old (1+0.01, 1t, 16MB, book.epd):")
    print(f"Elo: 10.00 +/- 5.00, nElo: 1.00 +/- 1.00")
    print(f"Games: {g}, Wins: {st['wins']}, Losses: {st['losses']}, Draws: {st['draws']}, Points: 1 (50 %)")
    print(f"Ptnml(0-2): [{', '.join(map(str, p))}], WL/DD Ratio: 1")
    print("LLR: 0.10 (1.0%) (-2.94, 2.94) [0.00, 5.00]")
    print("-" * 50, flush=True)
def stop(*_):
    save()
    print("Tournament was interrupted. To resume the tournament, run: fastchess -config file=config.json")
    sys.exit(1)
signal.signal(signal.SIGINT, stop)
cycle = [("wins", "losses", "penta_WL"), ("wins", "wins", "penta_WW"), ("draws", "losses", "penta_LD")]
while st["wins"] + st["losses"] + st["draws"] < 2 * cfg["rounds"]:
    pair = (st["wins"] + st["losses"] + st["draws"]) // 2
    a, b, kind = cycle[pair % 3]
    time.sleep(0.04)  # a pair is counted whole, as fastchess drops the games in progress when interrupted
    st[a] += 1
    st[b] += 1
    st[kind] += 1
    if pair % 4 == 3:
        block()
block()
save()
print("Finished match", flush=True)
"""


def quiet(fn, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(argparse.Namespace(**kw))


class PauseResume(unittest.TestCase):
    """A real detached match (the fake fastchess above) on a private lock: pause frees the lock and keeps
    the games, status and wait read it as paused, resume continues to the full count."""

    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        root = Path(self.t.name)
        fake = root / "fastchess"
        fake.write_text(FAKE_FASTCHESS)
        fake.chmod(0o755)
        self.saved = sprt.WORK, sprt.LOCAL_LOCK, sprt.FC
        sprt.WORK, sprt.LOCAL_LOCK = root / "sprt", root / "lock"
        sprt.FC = dict(sprt.FC, cpus="0")  # a CI runner has fewer cores than bawn
        sprt.WORK.mkdir()
        self.rdir = sprt.WORK / "m"
        cmd = [str(fake), "-rounds", "100", "-pgnout", f"file={self.rdir}/games.pgn"]
        self.meta = {"name": "m", "base": "b", "cand": "c", "elo0": 0, "elo1": 5, "rounds": 100, "game_cap": 200,
                     "budget": None, "tc": "1+0.01", "runner": "bawn", "dir": str(self.rdir), "tool": "fastchess",
                     "fastchess": str(fake), "cmd": cmd}

    def tearDown(self):
        sprt.kill_all("sprt/m[/ ;]")
        sprt.WORK, sprt.LOCAL_LOCK, sprt.FC = self.saved
        self.t.cleanup()

    def launch(self):
        sprt.write_meta(self.meta)
        sprt.launch_local(self.rdir, self.meta["cmd"])

    def until(self, pred, timeout=30):
        deadline = time.time() + timeout
        while time.time() < deadline:
            res = sprt.status_one("m")
            if pred(res):
                return res
            time.sleep(0.05)
        self.fail(f"timed out; last status {res}")

    def lock_is_free(self):
        return subprocess.run(["flock", "-n", str(sprt.LOCAL_LOCK), "true"]).returncode == 0

    def test_pause_keeps_the_games_and_resume_continues_to_the_end(self):
        self.launch()
        self.until(lambda r: r["games"] >= 20)
        self.assertFalse(self.lock_is_free())
        quiet(sprt.pause, name="m", timeout=10)
        paused = sprt.status_one("m")
        self.assertEqual(paused["state"], "PAUSED")
        self.assertTrue(20 <= paused["games"] < 200, paused)
        self.assertEqual(sum(paused["penta"]), paused["games"] // 2)  # read from config.json, not a stale block
        self.assertIsNotNone(paused["llr"])
        self.assertTrue(self.lock_is_free())
        time.sleep(0.3)
        self.assertEqual(sprt.status_one("m")["games"], paused["games"])
        with self.assertRaises(SystemExit):  # only one pause at a time
            quiet(sprt.pause, name="m", timeout=10)

        quiet(sprt.resume, name="m", max_games=None)
        mid = self.until(lambda r: r["state"] == "RUNNING")
        self.assertGreaterEqual(mid["games"], paused["games"])
        done = self.until(lambda r: r["state"] == "FINISHED")
        self.assertEqual((done["games"], sum(done["penta"])), (200, 100))
        self.assertEqual(done["verdict"], "inconclusive (game cap reached)")
        self.assertIsNotNone(done["wall_s"])
        self.assertIn("Results of new vs old", (self.rdir / "log").read_text())  # the log was appended, not reset

    def test_a_match_killed_from_outside_reads_stopped_and_resumes(self):
        self.launch()
        self.until(lambda r: r["games"] >= 20)
        # Kill the match's shell outright (so nothing writes `finished`), then interrupt fastchess, which
        # saves its score as it would on any SIGINT.
        fc = sprt.fastchess_pid(self.rdir, "sprt/m[/ ;]")
        for pid in sprt.match_pids("sprt/m[/ ;]"):
            if pid != fc:
                os.kill(pid, signal.SIGKILL)
        os.kill(fc, signal.SIGINT)
        self.assertTrue(sprt.wait_gone("sprt/m[/ ;]", 10))
        stopped = sprt.status_one("m")
        self.assertEqual(stopped["state"], "STOPPED")
        self.assertFalse((self.rdir / "finished").exists())
        self.assertIsNotNone(stopped["wall_s"])
        with self.assertRaises(SystemExit):  # `wait` says so instead of polling forever
            quiet(sprt.wait, name="m")
        quiet(sprt.resume, name="m", max_games=None)
        done = self.until(lambda r: r["state"] == "FINISHED")
        self.assertGreaterEqual(done["games"], stopped["games"])
        self.assertEqual((done["games"], sum(done["penta"])), (200, 100))

    def test_budget_stops_cleanly_and_resume_extends_it(self):
        self.meta.update(budget=40, rounds=20)
        self.meta["cmd"][self.meta["cmd"].index("-rounds") + 1] = "20"
        self.launch()
        done = self.until(lambda r: r["state"] == "FINISHED")
        self.assertEqual((done["games"], done["verdict"]), (40, "stopped at budget (40 games)"))
        with self.assertRaises(SystemExit):  # a new budget must be above what was played
            quiet(sprt.resume, name="m", max_games=40)
        quiet(sprt.resume, name="m", max_games=60)
        done = self.until(lambda r: r["state"] == "FINISHED" and r["games"] > 40)
        self.assertEqual((done["games"], done["verdict"]), (60, "stopped at budget (60 games)"))

    def test_wait_keeps_waiting_while_paused(self):
        self.launch()
        self.until(lambda r: r["games"] >= 10)
        quiet(sprt.pause, name="m", timeout=10)
        sleeps = []

        def fake_sleep(s):
            sleeps.append(s)
            if len(sleeps) == 2:
                raise KeyboardInterrupt  # still waiting after two polls

        old = sprt.time.sleep
        sprt.time.sleep = fake_sleep
        try:
            with self.assertRaises(KeyboardInterrupt):
                quiet(sprt.wait, name="m")
        finally:
            sprt.time.sleep = old


class PentaStats(unittest.TestCase):
    def test_matches_fastchess_on_its_own_blocks(self):
        # Blocks printed by fastchess 1.8.3 on bawn (0050-nnue-pilot and an early small one).
        r = sprt.penta_stats([9, 2, 68, 15, 140], 0, 5)
        self.assertAlmostEqual(r["llr"], 2.95, delta=0.011)
        self.assertAlmostEqual(r["elo"], 234.2, delta=0.06)
        self.assertAlmostEqual(r["err"], 38.1, delta=0.06)
        r = sprt.penta_stats([8, 32, 52, 43, 22], 0, 5)
        self.assertAlmostEqual(r["llr"], 0.87, delta=0.011)
        self.assertAlmostEqual(r["elo"], 43.38, delta=0.01)
        self.assertEqual(r["llr_bounds"], [-2.94, 2.94])

    def test_config_score_overrides_an_older_block(self):
        with tempfile.TemporaryDirectory() as t:
            st = {"wins": 30, "losses": 20, "draws": 10, "penta_WW": 8, "penta_WD": 4, "penta_WL": 10,
                  "penta_DD": 2, "penta_LD": 3, "penta_LL": 3}
            (Path(t) / "config.json").write_text(json.dumps({"rounds": 8000, "stats": {"new vs old": st}}))
            r = sprt.config_result(t, META)
            self.assertEqual((r["games"], r["w"], r["penta"]), (60, 30, [3, 3, 12, 4, 8]))
            self.assertIsNone(sprt.config_result(Path(t) / "nope", META))


class RecordStopped(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        root = Path(self.t.name)
        self.saved = sprt.WORK, sprt.ROOT
        sprt.WORK, sprt.ROOT = root / "sprt", root
        sprt.WORK.mkdir()
        self.rdir = sprt.WORK / "m"
        self.rdir.mkdir()
        (self.rdir / "log").write_text(FC_RUNNING)
        (self.rdir / "started").write_text(f"started={int(time.time())}")
        self.meta = {"name": "m", "base": "b", "cand": "c", "elo0": 0, "elo1": 5, "rounds": 8000,
                     "runner": "bawn", "dir": str(self.rdir), "tool": "fastchess", "tc": "10+0.1"}

    def tearDown(self):
        sprt.WORK, sprt.ROOT = self.saved
        self.t.cleanup()

    def record(self, **kw):
        quiet(sprt.record, name="m", id="0099-x", reason=None, **{"stopped": False, **kw})
        out = sprt.ROOT / "research" / "experiments" / "0099-x"
        return json.loads((out / "result.json").read_text()), json.loads((out / "sprt.json").read_text())

    def test_record_after_cancel_is_inconclusive(self):
        # cancel renames the meta; record still finds it, with or without --stopped
        (sprt.WORK / "m.cancelled").write_text(json.dumps(self.meta))
        for stopped in (False, True):
            result, s = self.record(stopped=stopped)
            self.assertEqual((result["status"], s["verdict"], s["games"]), ("inconclusive", "inconclusive", 40))
            self.assertIn("stopped by hand at 40 games", result["reason"])
            self.assertEqual(s["game_cap"], 16000)

    def test_record_of_a_budget_stop_needs_no_flag(self):
        self.meta.update(budget=40, game_cap=16000, rounds=20)
        (self.rdir / "finished").write_text(f"finished={int(time.time())} rc=0\n")
        (sprt.WORK / "m.json").write_text(json.dumps(self.meta))
        result, s = self.record()
        self.assertEqual((result["status"], s["verdict"], s["budget"]), ("inconclusive", "inconclusive", 40))
        self.assertIn("budget of 40 games", result["reason"])

    def test_a_paused_match_needs_stopped(self):
        self.meta["paused"] = 1
        (sprt.WORK / "m.json").write_text(json.dumps(self.meta))
        with self.assertRaises(SystemExit):
            self.record()
        result, _ = self.record(stopped=True)
        self.assertEqual(result["status"], "inconclusive")


if __name__ == "__main__":
    unittest.main()
