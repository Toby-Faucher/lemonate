"""Unit tests for bench/batch.py and the batch runner's hooks in sprt.py (no network, no lab host)."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import batch
import sprt

RUNNING = "@@STATE\nActiveState=active\nSubState=running\nExecMainStatus=0\nExecMainExitTimestamp=\n@@LOG\nStarted game 1 of 400\n"
DONE = ("@@STATE\nActiveState=active\nSubState=exited\nExecMainStatus=0\nExecMainExitTimestamp=Sun 2026-12-13 06:20:01 MST\n"
        "@@LOG\nStarted game 1 of 400\n")
FAILED = "@@STATE\nActiveState=failed\nSubState=failed\nExecMainStatus=1\nExecMainExitTimestamp=x\n@@LOG\nboom\n"
GONE = "@@STATE\nActiveState=inactive\nSubState=dead\n@@LOG\n"


class Parse(unittest.TestCase):
    def test_states(self):
        self.assertEqual(batch.parse_state(RUNNING.split("@@STATE\n")[1])[0], "running")
        state, rc, ts, log = batch.parse_state(DONE.split("@@STATE\n")[1])
        self.assertEqual((state, rc), ("done", 0))
        self.assertIn("Started game", log)
        self.assertEqual(batch.parse_state(FAILED.split("@@STATE\n")[1])[:2], ("done", 1))
        self.assertEqual(batch.parse_state(GONE.split("@@STATE\n")[1])[0], "gone")

    def test_job_name_is_safe(self):
        self.assertEqual(batch.job_name("0085b-lmr pv/ttcap"), "sprt-0085b-lmr-pv-ttcap")

    def test_remote_cmd_has_no_pgn_and_a_threads_placeholder(self):
        cmd = batch.remote_cmd("c", "b", "/home/batch/book20k.epd", 3000, 0, 5, 0.05, 0.05, "logistic", "10+0.1")
        self.assertEqual(cmd[0], "fastchess-static")
        self.assertIn("{threads}", cmd)
        self.assertFalse([a for a in cmd if "pgn" in a])
        self.assertIn("cmd=/home/batch/bin/c", cmd)
        self.assertIn("elo1=5", cmd)


class Sync(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        (self.d / "started").write_text("started=100\n")
        self.meta = {"name": "0090-x", "dir": str(self.d), "runner": "batch"}

    def tearDown(self):
        self.tmp.cleanup()

    def fake(self, out, rc=0):
        return mock.patch.object(batch, "ssh", return_value=mock.Mock(returncode=rc, stdout=out, stderr=""))

    def test_running_mirrors_the_log_only(self):
        with self.fake(RUNNING):
            self.assertEqual(batch.sync(self.meta), "running")
        self.assertIn("Started game", (self.d / "log").read_text())
        self.assertFalse((self.d / "finished").exists())

    def test_done_writes_finished_with_rc(self):
        with self.fake(DONE):
            self.assertEqual(batch.sync(self.meta), "done")
        self.assertRegex((self.d / "finished").read_text(), r"finished=\d+ rc=0")

    def test_failed_job_records_its_rc(self):
        with self.fake(FAILED):
            batch.sync(self.meta)
        self.assertIn("rc=1", (self.d / "finished").read_text())

    def test_unreachable_host_is_not_running(self):
        with self.fake("", rc=255):
            self.assertEqual(batch.sync(self.meta), "unreachable")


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
                (d / "finished").write_text("finished=200 rc=0\n")
                self.assertEqual(sprt.status_many(["m"])[0]["state"], "FINISHED")


if __name__ == "__main__":
    unittest.main()
