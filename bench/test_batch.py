"""Unit tests for bench/batch.py and the batch runner's hooks in sprt.py (no network, no lab host)."""
import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import batch
import sprt

RUNNING = "@@STATE\nLoadState=loaded\nActiveState=active\nSubState=running\nExecMainStatus=0\nExitEpoch=\n@@LOG\nStarted game 1 of 400\n"
DONE = ("@@STATE\nLoadState=loaded\nActiveState=active\nSubState=exited\nExecMainStatus=0\nExitEpoch=1797000000\n"
        "@@LOG\nStarted game 1 of 400\n")
FAILED = "@@STATE\nLoadState=loaded\nActiveState=failed\nSubState=failed\nExecMainStatus=1\nExitEpoch=1797000100\n@@LOG\nboom\n"
# What systemd prints for a unit that does not exist (a rebooted host, `batch-pool rm`): rc 0 and no exit time.
GONE = "@@STATE\nLoadState=not-found\nActiveState=inactive\nSubState=dead\nExecMainStatus=0\nExitEpoch=\n@@LOG\n"


class Parse(unittest.TestCase):
    def test_states(self):
        self.assertEqual(batch.parse_state(RUNNING.split("@@STATE\n")[1])[0], "running")
        state, rc, ts, log = batch.parse_state(DONE.split("@@STATE\n")[1])
        self.assertEqual((state, rc), ("done", 0))
        self.assertIn("Started game", log)
        self.assertEqual(batch.parse_state(FAILED.split("@@STATE\n")[1])[:2], ("done", 1))
        self.assertEqual(batch.parse_state(GONE.split("@@STATE\n")[1])[0], "gone")

    def test_job_name_is_safe(self):
        self.assertEqual(batch.job_name("0085b-lmr pv/ttcap"), "sprt-x-0085b-lmr-pv-ttcap")
        a, b = batch.job_name("foo", "/wt/a/.work"), batch.job_name("foo", "/wt/b/.work")
        self.assertNotEqual(a, b)  # two worktrees may both have a match called foo
        self.assertRegex(a, r"^sprt-[0-9a-f]{6}-foo$")

    def test_remote_cmd_writes_the_pgn_into_the_job_directory_and_has_a_threads_placeholder(self):
        cmd = batch.remote_cmd("c", "b", "/home/batch/book20k.epd", 3000, 0, 5, 0.05, 0.05, "logistic", "10+0.1")
        self.assertEqual(cmd[0], "fastchess-static")
        self.assertIn("{threads}", cmd)
        self.assertEqual([a for a in cmd if "pgn" in a], ["-pgnout", "file=games.pgn"])
        self.assertIn("cmd=/home/batch/bin/c", cmd)
        self.assertIn("elo1=5", cmd)


class Sync(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        (self.d / "started").write_text("started=100\n")
        self.meta = {"name": "0090-x", "dir": str(self.d), "runner": "batch", "job": "sprt-abc123-0090-x"}
        p = mock.patch.object(batch, "fetch_pgn")  # no network in these tests
        self.fetch = p.start()
        self.addCleanup(p.stop)

    def tearDown(self):
        self.tmp.cleanup()

    def fake(self, out, rc=0):
        return mock.patch.object(batch, "ssh", return_value=mock.Mock(returncode=rc, stdout=out, stderr=""))

    def test_running_mirrors_the_log_only(self):
        with self.fake(RUNNING):
            self.assertEqual(batch.sync(self.meta), "running")
        self.assertIn("Started game", (self.d / "log").read_text())
        self.assertFalse((self.d / "finished").exists())

    def test_done_writes_finished_with_rc_and_the_real_exit_time(self):
        with self.fake(DONE):
            self.assertEqual(batch.sync(self.meta), "done")
        self.assertEqual((self.d / "finished").read_text().strip(), "finished=1797000000 rc=0")

    def test_done_fetches_the_pgn_and_running_does_not(self):
        with self.fake(RUNNING):
            batch.sync(self.meta)
        self.fetch.assert_not_called()
        with self.fake(DONE):
            batch.sync(self.meta)
        self.fetch.assert_called_once_with(self.meta)

    def test_a_missing_unit_is_gone_not_finished(self):
        with self.fake(GONE):
            self.assertEqual(batch.sync(self.meta), "gone")
        self.assertFalse((self.d / "finished").exists())

    def test_failed_job_records_its_rc(self):
        with self.fake(FAILED):
            batch.sync(self.meta)
        self.assertIn("rc=1", (self.d / "finished").read_text())

    def test_unreachable_host_is_not_running(self):
        with self.fake("", rc=255):
            self.assertEqual(batch.sync(self.meta), "unreachable")


class FetchPgn(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.meta = {"dir": str(self.d), "job": "sprt-abc123-0090-x"}

    def tearDown(self):
        self.tmp.cleanup()

    def test_copies_the_games_once_with_scp(self):
        def scp(*args, **kw):
            Path(args[-1]).write_text("[Event \"x\"]\n")
            return mock.Mock(returncode=0)
        with mock.patch.object(batch, "run", side_effect=scp) as run:
            batch.fetch_pgn(self.meta)
            batch.fetch_pgn(self.meta)  # the second call finds the file and does nothing
        self.assertEqual(run.call_count, 1)
        self.assertEqual(run.call_args.args[0], "scp")
        self.assertIn("jobs/sprt-abc123-0090-x/games.pgn", run.call_args.args[-2])
        self.assertEqual((self.d / "games.pgn").read_text(), "[Event \"x\"]\n")
        self.assertFalse((self.d / "games.pgn.tmp").exists())

    def test_a_job_without_games_leaves_nothing_behind(self):
        with mock.patch.object(batch, "run", return_value=mock.Mock(returncode=1)):
            batch.fetch_pgn(self.meta)
        self.assertEqual(sorted(p.name for p in self.d.iterdir()), [])


class StatusHook(unittest.TestCase):
    def test_batch_match_reads_running_finished_and_unreachable(self):
        with tempfile.TemporaryDirectory() as t:
            work = Path(t)
            d = work / "m"
            d.mkdir()
            (d / "started").write_text("started=100\n")
            meta = {"name": "m", "base": "a" * 40, "cand": "b" * 40, "elo0": 0, "elo1": 5, "rounds": 100,
                    "game_cap": 200, "budget": None, "tc": "10+0.1", "runner": "batch", "tool": "fastchess",
                    "dir": str(d)}
            (work / "m.json").write_text(json.dumps(meta))
            with mock.patch.object(sprt, "WORK", work):
                with mock.patch.object(batch, "sync", return_value="running"):
                    self.assertEqual(sprt.status_many(["m"])[0]["state"], "RUNNING")
                with mock.patch.object(batch, "sync", return_value="unreachable"):
                    self.assertEqual(sprt.status_many(["m"])[0]["state"], "UNREACHABLE")
                with mock.patch.object(batch, "sync", return_value="gone"):
                    self.assertEqual(sprt.status_many(["m"])[0]["state"], "STOPPED")
                (d / "finished").write_text("finished=200 rc=0\n")
                self.assertEqual(sprt.status_many(["m"])[0]["state"], "FINISHED")


class CancelSyncsTheFinalLog(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.work = Path(self.t.name)
        self.d = self.work / "m"
        self.d.mkdir()
        (self.d / "started").write_text("started=100\n")
        (self.d / "log").write_text("Started game 1 of 400\n")
        self.meta = {"name": "m", "base": "a" * 40, "cand": "b" * 40, "elo0": 0, "elo1": 5, "rounds": 100,
                     "game_cap": 200, "budget": None, "tc": "10+0.1", "runner": "batch", "tool": "fastchess",
                     "dir": str(self.d), "job": "sprt-x-m"}
        (self.work / "m.json").write_text(json.dumps(self.meta))

    def tearDown(self):
        self.t.cleanup()

    def cancel(self, sync):
        calls = []
        with mock.patch.object(sprt, "WORK", self.work), \
                mock.patch.object(batch, "stop_job", side_effect=lambda j: calls.append("stop")), \
                mock.patch.object(batch, "sync", side_effect=lambda m: (calls.append("sync"), sync(m))[1]):
            sprt.cancel(argparse.Namespace(name="m"))
        return calls

    def test_the_last_log_is_copied_after_the_stop_and_before_it_is_marked_cancelled(self):
        def sync(meta):
            self.assertTrue((self.work / "m.json").exists())  # not marked cancelled yet
            (self.d / "log").write_text("Started game 1 of 400\nResults of new vs old\nGames: 40\n")
            (self.d / "finished").write_text("finished=300 rc=143\n")  # the stopped unit's exit
            return "done"
        self.assertEqual(self.cancel(sync), ["stop", "sync"])
        self.assertIn("Games: 40", (self.d / "log").read_text())
        self.assertFalse((self.d / "finished").exists())  # a stop is a cancel, not a failure
        self.assertTrue((self.work / "m.cancelled").exists())
        self.assertFalse((self.work / "m.json").exists())

    def test_an_unreachable_host_still_cancels_with_a_warning(self):
        with mock.patch.object(sprt.time, "sleep"):
            self.assertEqual(self.cancel(lambda m: "unreachable"), ["stop", "sync", "sync", "sync"])
        self.assertTrue((self.work / "m.cancelled").exists())


if __name__ == "__main__":
    unittest.main()
