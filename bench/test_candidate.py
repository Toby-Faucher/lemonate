#!/usr/bin/env python3
"""Tests for candidate.py: a temporary git repo, a fake engine script instead of cargo."""
import contextlib
import io
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import candidate

REAL_LOAD_AVERAGE = candidate.load_average  # Fixture replaces the module's

GIT_ENV = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.com",
               GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@example.com")


def write_engine(path, nodes):
    """A stand-in for the engine: answers `bench` with the node count."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!{sys.executable}\nimport sys\nsys.stdin.read()\n"
                    f"print('\\n===========================\\nTotal time (ms) : 5\\n"
                    f"Nodes searched  : {nodes}\\n{nodes} nodes 1 nps')\n")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


class Fixture(unittest.TestCase):
    """main (nodes 1000) <- feat (nodes 1100) and speed (nodes 1000, other file changed); origin/main = main."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="test-candidate-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.root = self.tmp / "repo"
        self.root.mkdir()
        self.git("init", "-q", "-b", "main")
        (self.root / "research" / "experiments" / "0001-old").mkdir(parents=True)
        (self.root / "research" / "experiments" / "0001-old" / "result.json").write_text("{}")
        self.commit("nodes.txt", "1000")
        self.git("update-ref", "refs/remotes/origin/main", "HEAD")
        self.git("checkout", "-q", "-b", "feat")
        self.commit("nodes.txt", "1100")
        self.git("checkout", "-q", "-b", "speed", "main")
        self.commit("other.txt", "faster")
        self.git("checkout", "-q", "main")
        self.out, self.err, self.calls = io.StringIO(), io.StringIO(), []
        patches = mock.patch.multiple(candidate, ROOT=self.root, cargo_build=self.fake_build,
                                      cargo_test=self.fake_test, queue_start=self.fake_queue,
                                      load_average=lambda: self.load)
        patches.start()
        self.addCleanup(patches.stop)
        self.load, self.test_error, self.queue_rc = 1.0, None, 0

    def git(self, *args):
        r = subprocess.run(["git", "-C", str(self.root), *args], capture_output=True, text=True, env=GIT_ENV)
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout

    def commit(self, name, text):
        (self.root / name).write_text(text)
        self.git("add", "-A")
        self.git("commit", "-q", "-m", f"{name} {text}")

    # replacements for the cargo calls: the "build" writes an engine that reports nodes.txt
    def fake_build(self, worktree, target):
        self.calls.append(("build", Path(worktree).name))
        self.assertTrue((Path(worktree) / "nodes.txt").exists())
        out = Path(target) / "release" / "lemonate"
        write_engine(out, (Path(worktree) / "nodes.txt").read_text().strip())
        return out

    def fake_test(self, worktree, target):
        self.calls.append(("test", Path(worktree).name))
        if self.test_error:
            raise candidate.Fail(self.test_error)

    def fake_queue(self, cmd):
        self.calls.append(("queue", list(cmd)))
        return self.queue_rc

    def main(self, *argv):
        with contextlib.redirect_stdout(self.out), contextlib.redirect_stderr(self.err):
            return candidate.main(list(argv))

    def kinds(self):
        return [c[0] for c in self.calls]

    def rev(self, ref):
        return self.git("rev-parse", ref).strip()

    def worktrees(self):
        return [l for l in self.git("worktree", "list").splitlines() if l.strip()]


class Names(unittest.TestCase):
    def test_accepts_number_letter_slug(self):
        self.assertEqual(candidate.check_name("0086-lmr"), "0086-lmr")
        self.assertEqual(candidate.check_name("0086b-lmr-fine"), "0086-lmr-fine")
        self.assertEqual(candidate.check_name("12-a.b_c"), "12-a.b_c")

    def test_rejects_other_shapes(self):
        for bad in ("lmr", "0086", "0086-", "0086bb-x", "0086B-x", "b0086-x", "0086_x", "0086-../x",
                    "0086-a/b", "0086-a..b", "-0086-x", "0086-x y", "../0086-x", ""):
            with self.subTest(bad=bad), self.assertRaises(candidate.Fail):
                candidate.check_name(bad)


class Step1(Fixture):
    def test_bad_name_stops_before_git(self):
        self.assertEqual(self.main("lmr", "feat", "--dry-run"), 1)
        self.assertIn("NUMBER[letter]-slug", self.err.getvalue())

    def test_existing_experiment_directory(self):
        self.assertEqual(self.main("0001-old", "feat", "--dry-run"), 1)
        self.assertIn("research/experiments/0001-old already exists", self.err.getvalue())

    def test_rerun_letter_maps_to_existing_directory(self):
        self.assertEqual(self.main("0001b-old", "feat", "--dry-run"), 1)
        self.assertIn("research/experiments/0001-old already exists", self.err.getvalue())

    def test_unknown_branch(self):
        self.assertEqual(self.main("0002-x", "nope"), 1)
        self.assertIn("branch 'nope' does not exist", self.err.getvalue())
        self.assertEqual(self.calls, [])

    def test_unknown_base(self):
        self.assertEqual(self.main("0002-x", "feat", "--base", "upstream/main"), 1)
        self.assertIn("base 'upstream/main' does not exist", self.err.getvalue())

    def test_not_a_descendant(self):
        self.git("checkout", "-q", "-b", "stray", "main~0")
        self.commit("x.txt", "stray")
        self.git("checkout", "-q", "main")
        self.commit("main-moved.txt", "1")   # main has a commit that stray lacks
        self.git("update-ref", "refs/remotes/origin/main", "main")
        self.assertEqual(self.main("0002-x", "stray"), 1)
        self.assertIn("stray is not a descendant of origin/main", self.err.getvalue())
        self.assertEqual(self.calls, [])

    def test_branch_equal_to_base(self):
        self.assertEqual(self.main("0002-x", "main"), 1)
        self.assertIn("nothing to test", self.err.getvalue())

    def test_dirty_tree_tracked_change(self):
        (self.root / "nodes.txt").write_text("changed")
        self.assertEqual(self.main("0002-x", "feat"), 1)
        self.assertIn("working tree is not clean", self.err.getvalue())
        self.assertIn("nodes.txt", self.err.getvalue())
        self.assertEqual(self.calls, [])

    def test_dirty_tree_untracked_file(self):
        (self.root / "forgotten.rs").write_text("fn main() {}")
        self.assertEqual(self.main("0002-x", "feat"), 1)
        self.assertIn("forgotten.rs", self.err.getvalue())

    def test_clean_tree_passes_step_one(self):
        self.assertEqual(self.main("0002-x", "feat", "--dry-run"), 0)
        self.assertIn("tree clean", self.out.getvalue())


class NodeDiff(unittest.TestCase):
    def test_identical_is_speed_only(self):
        pct, msg = candidate.classify(1000, 1000)
        self.assertEqual(pct, 0)
        self.assertEqual(msg, "nodes identical: speed-only change, needs `bench.py check`")

    def test_different_is_tree_change(self):
        pct, msg = candidate.classify(1000, 1100)
        self.assertAlmostEqual(pct, 10.0)
        self.assertEqual(msg, "nodes differ: tree change, needs an SPRT")
        self.assertAlmostEqual(candidate.classify(2000, 1990)[0], -0.5)

    def test_zero_base_is_an_error(self):
        with self.assertRaises(candidate.Fail):
            candidate.classify(0, 5)

    def test_parse_nodes(self):
        out = "info depth 1\n\n====\nTotal time (ms) : 12\nNodes searched  : 123456\n123456 nodes 9 nps\n"
        self.assertEqual(candidate.parse_nodes(out, "x"), 123456)
        for bad in ("", "bench failed\n"):
            with self.assertRaises(candidate.Fail):
                candidate.parse_nodes(bad, "x")

    def test_run_bench_sends_bench_12_and_quit(self):
        with tempfile.TemporaryDirectory() as d:
            engine = Path(d) / "engine"
            engine.write_text(f"#!{sys.executable}\nimport sys\n"
                              "print('Nodes searched  : ' + str(len(sys.stdin.read().split())) )\n")
            engine.chmod(0o755)
            self.assertEqual(candidate.parse_nodes(candidate.run_bench(engine), "x"), 3)  # bench 12 quit


class Pipeline(Fixture):
    def test_tree_change_reports_both_counts_and_percent(self):
        self.assertEqual(self.main("0002-x", "feat", "--max-games", "4000"), 0, self.err.getvalue())
        out = self.out.getvalue()
        self.assertIn("1000 nodes", out)
        self.assertIn("1100 nodes  (+10.00%)", out)
        self.assertIn("nodes differ: tree change, needs an SPRT", out)
        self.assertEqual(self.kinds(), ["build", "test", "build"])
        self.assertEqual([c[1] for c in self.calls], ["branch", "branch", "base"])

    def test_speed_only_change(self):
        self.assertEqual(self.main("0002-x", "speed", "--no-queue"), 0, self.err.getvalue())
        out = self.out.getvalue()
        self.assertIn("(+0.00%)", out)
        self.assertIn("nodes identical: speed-only change, needs `bench.py check`", out)
        self.assertNotIn("sprt.py", out)

    def test_worktrees_and_scratch_removed(self):
        self.assertEqual(self.main("0002-x", "feat"), 0, self.err.getvalue())
        self.assertEqual(len(self.worktrees()), 1)
        self.assertEqual(list(candidate.scratch_root().iterdir()), [])

    def test_test_failure_stops_and_still_cleans_up(self):
        self.test_error = "cargo test --release --lib --bins --tests failed:\nboom"
        self.assertEqual(self.main("0002-x", "feat", "--queue"), 1)
        self.assertIn("boom", self.err.getvalue())
        self.assertEqual(self.kinds(), ["build", "test"])  # no bench, no queue
        self.assertEqual(len(self.worktrees()), 1)
        self.assertEqual(list(candidate.scratch_root().iterdir()), [])

    def test_build_failure_stops_and_cleans_up(self):
        def broken(worktree, target):
            raise candidate.Fail("cargo build --release failed:\nerror[E0432]")
        with mock.patch.object(candidate, "cargo_build", broken):
            self.assertEqual(self.main("0002-x", "feat"), 1)
        self.assertIn("E0432", self.err.getvalue())
        self.assertEqual(len(self.worktrees()), 1)
        self.assertEqual(list(candidate.scratch_root().iterdir()), [])

    def test_bench_without_node_line_stops(self):
        def silent(worktree, target):
            out = Path(target) / "release" / "lemonate"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(f"#!{sys.executable}\nprint('nothing useful')\n")
            out.chmod(0o755)
            return out
        with mock.patch.object(candidate, "cargo_build", silent):
            self.assertEqual(self.main("0002-x", "feat"), 1)
        self.assertIn("no 'Nodes searched' line", self.err.getvalue())
        self.assertEqual(len(self.worktrees()), 1)


class CargoCalls(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="test-cargo-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        bindir = self.tmp / "bin"
        bindir.mkdir()
        self.log = self.tmp / "cargo.log"
        cargo = bindir / "cargo"
        cargo.write_text(f"#!{sys.executable}\nimport os, sys\nfrom pathlib import Path\n"
                         f"open({str(self.log)!r}, 'a').write(' '.join(sys.argv[1:]) + ' | ' + "
                         "os.environ.get('RUSTFLAGS', '') + '\\n')\n"
                         "if os.environ.get('FAKE_CARGO_FAIL'):\n"
                         "    sys.stderr.write('error: nope\\n'); sys.exit(101)\n"
                         "if sys.argv[1] == 'build':\n"
                         "    p = Path(os.environ['CARGO_TARGET_DIR']) / 'release' / 'lemonate'\n"
                         "    p.parent.mkdir(parents=True, exist_ok=True); p.write_text('x')\n")
        cargo.chmod(0o755)
        patcher = mock.patch.dict(os.environ, {"PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_build_and_test_use_the_project_flags(self):
        binary = candidate.cargo_build(self.tmp, self.tmp / "target")
        candidate.cargo_test(self.tmp, self.tmp / "target")
        self.assertEqual(binary, self.tmp / "target" / "release" / "lemonate")
        lines = self.log.read_text().splitlines()
        self.assertEqual(lines[0], f"build --release --bin lemonate | {candidate.RUSTFLAGS}")
        self.assertEqual(lines[1], f"test --release --lib --bins --tests | {candidate.RUSTFLAGS}")
        self.assertIn("target-cpu=native", candidate.RUSTFLAGS)
        self.assertIn("+bmi2,+popcnt", candidate.RUSTFLAGS)

    def test_failures_carry_cargo_output(self):
        with mock.patch.dict(os.environ, {"FAKE_CARGO_FAIL": "1"}):
            with self.assertRaisesRegex(candidate.Fail, "cargo build --release failed:\nerror: nope"):
                candidate.cargo_build(self.tmp, self.tmp / "target")
            with self.assertRaisesRegex(candidate.Fail, "cargo test --release --lib --bins --tests failed:\nerror: nope"):
                candidate.cargo_test(self.tmp, self.tmp / "target")


class Queue(Fixture):
    def test_default_prints_the_command_and_queues_nothing(self):
        self.assertEqual(self.main("0002-x", "feat", "--max-games", "4000", "--threads", "2"), 0)
        self.assertIn(f"  bench/sprt.py start 0002-x {self.rev('origin/main')} {self.rev('feat')} "
                      "--max-games 4000 --threads 2\n", self.out.getvalue())
        self.assertIn("not queued", self.out.getvalue())
        self.assertNotIn("queue", self.kinds())

    def test_command_without_options(self):
        self.assertEqual(self.main("0002b-x", "feat", "--base", "main"), 0)
        self.assertIn(f"  bench/sprt.py start 0002b-x {self.rev('main')} {self.rev('feat')}\n", self.out.getvalue())

    def test_queue_runs_the_printed_command(self):
        self.assertEqual(self.main("0002-x", "feat", "--queue", "--max-games", "4000"), 0)
        self.assertEqual(self.calls[-1],
                         ("queue", ["bench/sprt.py", "start", "0002-x", self.rev("origin/main"), self.rev("feat"),
                                    "--max-games", "4000"]))

    def test_queue_uses_the_commits_that_were_checked_when_a_ref_moves(self):
        checked = {"base": self.rev("origin/main"), "cand": self.rev("feat")}
        moved = []

        def move_refs(worktree, target):  # the build takes minutes: someone pushes meanwhile
            if not moved:
                self.git("update-ref", "refs/heads/feat", self.rev("speed"))
                self.git("update-ref", "refs/remotes/origin/main", self.rev("feat"))
                moved.append(1)
            return self.fake_build(worktree, target)
        with mock.patch.object(candidate, "cargo_build", move_refs):
            self.assertEqual(self.main("0002-x", "feat", "--queue"), 0, self.err.getvalue())
        self.assertTrue(moved)
        cmd = self.calls[-1][1]
        self.assertEqual((cmd[3], cmd[4]), (checked["base"], checked["cand"]))
        self.assertNotEqual(checked["cand"], self.rev("feat"))
        self.assertEqual([len(c) for c in cmd[3:5]], [40, 40])

    def test_load_above_max_refuses(self):
        self.load = 25.5
        self.assertEqual(self.main("0002-x", "feat", "--queue"), 1)
        self.assertIn("load average 25.5 is above --max-load 20", self.err.getvalue())
        self.assertNotIn("queue", self.kinds())
        self.assertIn("bench/sprt.py start 0002-x", self.out.getvalue())  # the command is still printed

    def test_max_load_option_and_boundary(self):
        self.load = 20.0
        self.assertEqual(self.main("0002-x", "feat", "--queue"), 0)  # equal is not above
        self.assertEqual(self.kinds().count("queue"), 1)
        self.load = 6.0
        self.assertEqual(self.main("0003-x", "feat", "--queue", "--max-load", "5"), 1)
        self.assertEqual(self.kinds().count("queue"), 1)

    def test_force_overrides_load(self):
        self.load = 40.0
        self.assertEqual(self.main("0002-x", "feat", "--queue", "--force"), 0)
        self.assertEqual(self.kinds().count("queue"), 1)

    def test_load_is_not_checked_unless_queueing(self):
        def boom():
            raise AssertionError("uptime read")
        with mock.patch.object(candidate, "load_average", boom):
            self.assertEqual(self.main("0002-x", "feat"), 0)
            self.assertEqual(self.main("0002-x", "feat", "--no-queue"), 0)

    def test_failed_queue_command_is_an_error(self):
        self.queue_rc = 2
        self.assertEqual(self.main("0002-x", "feat", "--queue"), 1)
        self.assertIn("sprt.py start failed", self.err.getvalue())

    def test_queue_and_no_queue_conflict(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            candidate.main(["0002-x", "feat", "--queue", "--no-queue"])

    def test_option_ranges(self):
        for bad in (["--max-games", "1"], ["--threads", "0"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                candidate.main(["0002-x", "feat", *bad])


class LoadParsing(unittest.TestCase):
    def test_load_average_parsing(self):
        for text, want in (("12:00  up 3 days,  2 users,  load average: 1.23, 2.00, 3.00", 1.23),
                           ("12:00  up 3 days, load averages: 0.50 0.40 0.30", 0.5),
                           (" 12:00:01 up 1 day, load average: 21,07, 9,00, 5,00", 21.07)):
            with self.subTest(text=text), mock.patch.object(candidate, "uptime_output", lambda t=text: t):
                self.assertEqual(REAL_LOAD_AVERAGE(), want)
        with mock.patch.object(candidate, "uptime_output", lambda: "garbage"), self.assertRaises(candidate.Fail):
            REAL_LOAD_AVERAGE()


class DryRun(Fixture):
    def boom(self, *a):
        raise AssertionError("dry run ran a build")

    def test_dry_run_prints_the_command_and_builds_nothing(self):
        with mock.patch.multiple(candidate, cargo_build=self.boom, cargo_test=self.boom, run_bench=self.boom):
            self.assertEqual(self.main("0002-x", "feat", "--dry-run", "--max-games", "4000", "--threads", "4"), 0,
                             self.err.getvalue())
        out = self.out.getvalue()
        self.assertIn(f"bench/sprt.py start 0002-x {self.rev('origin/main')} {self.rev('feat')} "
                      "--max-games 4000 --threads 4", out)
        self.assertIn("would build feat", out)
        self.assertIn("would run cargo test --release --lib --bins --tests", out)
        self.assertEqual(self.calls, [])
        self.assertEqual(len(self.worktrees()), 1)

    def test_dry_run_with_queue_does_not_queue(self):
        self.assertEqual(self.main("0002-x", "feat", "--dry-run", "--queue"), 0)
        self.assertIn("dry run: would queue it now", self.out.getvalue())
        self.assertEqual(self.calls, [])

    def test_dry_run_still_checks_the_branch(self):
        (self.root / "nodes.txt").write_text("dirty")
        self.assertEqual(self.main("0002-x", "feat", "--dry-run"), 1)

    def test_dry_run_no_queue_prints_no_command(self):
        self.assertEqual(self.main("0002-x", "feat", "--dry-run", "--no-queue"), 0)
        self.assertNotIn("sprt.py start", self.out.getvalue())


if __name__ == "__main__":
    unittest.main()
