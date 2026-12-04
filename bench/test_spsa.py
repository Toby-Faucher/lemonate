#!/usr/bin/env python3
"""Tests for bench/spsa.py: the schedule, the update, PGN scoring, the params.rs patch, and whole
runs against a fake match tool (convergence toward a known optimum, resume after SIGKILL)."""
import json
import os
import random
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spsa

BENCH = Path(__file__).resolve().parent
SPEC = """LMR_BASE, int, 0.0, -100.0, 150.0, 10, 0.002
LMP_BASE, int, 3.0, 1.0, 8.0, 0.5, 0.002
not a spec line
"""

# A stand-in for fastchess: reads the options of `plus` and `minus` and writes a PGN in which a side
# closer to TARGET (in units of the spread) wins more often. FAKE_SLEEP slows each game down.
FAKE_TOOL = r'''#!/usr/bin/env python3
import json, os, random, sys, time
args = sys.argv[1:]
target = json.loads(os.environ["FAKE_TARGET"])
opts, cur, rounds, pgn, seed = {}, None, 1, None, 1
for i, a in enumerate(args):
    if a.startswith("name="):
        cur = a[5:]
        opts[cur] = {}
    elif a.startswith("option.") and cur and not a.startswith(("option.Hash", "option.Threads")):
        k, v = a[7:].split("=")
        opts[cur][k] = float(v)
    elif a == "-each":
        cur = None
    elif a == "-rounds":
        rounds = int(args[i + 1])
    elif a == "-srand":
        seed = int(args[i + 1])
    elif a.startswith("file=") and args[i - 1] == "-pgnout":
        pgn = a[5:]
rng = random.Random(seed)
def loss(side):
    return sum(abs(opts[side][k] - t) / s for k, (t, s) in target.items())
edge = max(-0.45, min(0.45, 0.25 * (loss("minus") - loss("plus"))))
out = []
for g in range(2 * rounds):
    time.sleep(float(os.environ.get("FAKE_SLEEP", "0")))
    white, black = ("plus", "minus") if g % 2 == 0 else ("minus", "plus")
    x = rng.random()
    if x < 0.3 + edge:
        res = "1-0" if white == "plus" else "0-1"
    elif x < 0.6 + edge:
        res = "1/2-1/2"
    else:
        res = "0-1" if white == "plus" else "1-0"
    out.append(f'[White "{white}"]\n[Black "{black}"]\n[Result "{res}"]\n[Termination "normal"]\n\n1. e4 e5 {res}\n')
open(pgn, "w").write("\n".join(out))
'''

FAKE_ENGINE = """#!/bin/sh
cat <<'EOF'
""" + SPEC + """EOF
"""


class Schedule(unittest.TestCase):
    P = {"name": "X", "int": True, "default": 100, "min": 0, "max": 300, "c_end": 10, "r_end": 0.002}

    def test_ends_at_c_end_and_r_end(self):
        n = 15000
        c_last, r_last = spsa.step(self.P, n, n - 1)
        self.assertAlmostEqual(c_last, 10, places=6)
        # the learning rate ends at a_end = r_end * c_end^2
        self.assertAlmostEqual(r_last * c_last ** 2, 0.002 * 10 ** 2, places=9)

    def test_steps_shrink(self):
        c0, r0 = spsa.step(self.P, 1000, 0)
        c9, r9 = spsa.step(self.P, 1000, 999)
        self.assertGreater(c0, c9)
        self.assertGreater(c0, 10)

    def test_parse_spec_skips_other_lines(self):
        ps = spsa.parse_spec(SPEC)
        self.assertEqual([p["name"] for p in ps], ["LMR_BASE", "LMP_BASE"])
        self.assertEqual(ps[1]["min"], 1.0)
        self.assertEqual(ps[1]["c_end"], 0.5)


class Update(unittest.TestCase):
    PS = spsa.parse_spec(SPEC)

    def test_moves_toward_the_winner_and_clamps(self):
        theta = {"LMR_BASE": 0.0, "LMP_BASE": 3.0}
        delta, ck, rk, plus, minus = spsa.perturb(theta, self.PS, 1000, 0, random.Random(1))
        self.assertEqual(plus["LMR_BASE"] - minus["LMR_BASE"], 2 * round(ck["LMR_BASE"]) * delta["LMR_BASE"])
        won = spsa.update(theta, self.PS, delta, ck, rk, wins=5, losses=1)
        for n in theta:
            self.assertEqual((won[n] - theta[n]) * delta[n] > 0, True, n)
        lost = spsa.update(theta, self.PS, delta, ck, rk, wins=0, losses=10 ** 6)
        for p in self.PS:
            self.assertIn(lost[p["name"]], (p["min"], p["max"]))

    def test_engine_values_are_ints_in_range(self):
        theta = {"LMR_BASE": 149.9, "LMP_BASE": 1.2}
        _, _, _, plus, minus = spsa.perturb(theta, self.PS, 100, 0, random.Random(3))
        for side in (plus, minus):
            self.assertTrue(all(isinstance(v, int) for v in side.values()))
            self.assertLessEqual(side["LMR_BASE"], 150)
            self.assertGreaterEqual(side["LMP_BASE"], 1)


class Pgn(unittest.TestCase):
    def test_scores_by_name_and_counts_time_forfeits(self):
        text = textwrap.dedent('''\
            [Event "x"]
            [White "plus"]
            [Black "minus"]
            [Result "1-0"]
            [Termination "time forfeit"]

            1. e4 1-0

            [White "minus"]
            [Black "plus"]
            [Result "1-0"]

            1. e4 1-0

            [White "minus"]
            [Black "plus"]
            [Result "1/2-1/2"]

            1. e4 1/2-1/2

            [White "minus"]
            [Black "plus"]
            [Result "*"]

            *
            ''')
        self.assertEqual(spsa.parse_pgn(text), (1, 1, 1, 1))

    def test_elo(self):
        self.assertIsNone(spsa.elo(0, 0, 0))
        self.assertIsNone(spsa.elo(3, 0, 0))
        self.assertAlmostEqual(spsa.elo(10, 10, 5), 0.0)
        self.assertGreater(spsa.elo(6, 4, 0), 0)


class Book(unittest.TestCase):
    def test_samples_whole_lines(self):
        with tempfile.TemporaryDirectory() as t:
            src, out = Path(t) / "b.epd", Path(t) / "s.epd"
            src.write_text("".join(f"fen{i} w - - 0 1\n" for i in range(50)))
            spsa.sample_book(src, 30, random.Random(2), out)
            got = out.read_text().splitlines()
            self.assertEqual(len(got), 30)
            self.assertTrue(all(g.startswith("fen") and g.endswith("w - - 0 1") for g in got), got)
            self.assertGreater(len(set(got)), 10)


class Patch(unittest.TestCase):
    def test_rewrites_only_the_default_of_named_rows(self):
        src = (BENCH.parent / "src" / "search" / "params.rs").read_text()
        out = spsa.patch_text(src, {"LMR_BASE": 37, "LMP_BASE": 99})
        self.assertIn("    LMR_BASE = 37, -100, 150, 10.0;", out)
        self.assertIn("    LMP_BASE = 8, 1, 8, 0.5;", out)  # clamped to the row's max
        self.assertEqual(len(out.splitlines()), len(src.splitlines()))
        changed = [a for a, b in zip(src.splitlines(), out.splitlines()) if a != b]
        self.assertEqual(len(changed), 2)

    def test_every_engine_tunable_has_a_row(self):
        src = (BENCH.parent / "src" / "search" / "params.rs").read_text()
        rows = {m.group(2) for m in spsa.ROW.finditer(src)}
        self.assertGreaterEqual(len(rows), 15)
        spsa.patch_text(src, {n: 1 for n in rows})  # raises if any is missing

    def test_unknown_row_is_an_error(self):
        with self.assertRaises(ValueError):
            spsa.patch_text("    A = 1, 0, 2, 0.5;\n", {"B": 1})


class EndToEnd(unittest.TestCase):
    """Real `new` / `run` / `status` / `patch` commands with a fake engine and match tool."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        self.work = t / "work"
        tool, eng, book = t / "fakechess", t / "engine", t / "book.epd"
        tool.write_text(FAKE_TOOL)
        eng.write_text(FAKE_ENGINE)
        book.write_text("8/8/8/8/8/8/8/K6k w - - 0 1\n")
        for f in (tool, eng):
            f.chmod(0o755)
        self.env = dict(os.environ, LEMONATE_SPSA_WORK=str(self.work), LEMONATE_SPSA_BACKOFF="0",
                        FAKE_TARGET=json.dumps({"LMR_BASE": [80, 10], "LMP_BASE": [3, 1]}))
        self.base = [sys.executable, str(BENCH / "spsa.py")]
        self.new = self.base + ["new", "t", "--engine", str(eng), "--tool-bin", str(tool), "--book", str(book),
                                "--seed", "5", "--workers", "3", "--batch-pairs", "4", "--no-lock"]

    def tearDown(self):
        self.tmp.cleanup()

    def sh(self, *args, env=None, check=True):
        r = subprocess.run(self.base + list(args), env=env or self.env, capture_output=True, text=True, timeout=300)
        if check and r.returncode:
            self.fail(f"{args}: rc {r.returncode}\n{r.stdout}\n{r.stderr}")
        return r

    def state(self):
        return json.loads((self.work / "t" / "state.json").read_text())

    def log(self):
        return [json.loads(x) for x in (self.work / "t" / "log.jsonl").read_text().splitlines()]

    def test_moves_toward_the_optimum_and_patches(self):
        subprocess.run(self.new + ["--games", "4000"], env=self.env, check=True, capture_output=True)
        self.sh("run", "t")
        st = self.state()
        self.assertEqual(st["games"], 4000)
        self.assertGreater(st["theta"]["LMR_BASE"], 40, st)  # started at 0, optimum 80
        rows = self.log()
        self.assertEqual(sum(r["pairs"] for r in rows), 2000)
        self.assertTrue(all("theta" in r and "elo" in r and "plus" in r for r in rows))
        self.assertIn("LMR_BASE", self.sh("status", "t").stdout)
        params = Path(self.tmp.name) / "params.rs"
        params.write_text("    LMR_BASE = 0, -100, 150, 10.0;\n    LMP_BASE = 3, 1, 8, 0.5;\n")
        self.sh("patch", "t", "--src", str(params))
        self.assertIn(f"LMR_BASE = {round(st['theta']['LMR_BASE'])}, -100, 150, 10.0;", params.read_text())

    def test_resumes_after_sigkill(self):
        subprocess.run(self.new + ["--games", "400"], env=self.env, check=True, capture_output=True)
        env = dict(self.env, FAKE_SLEEP="0.05")
        p = subprocess.Popen(self.base + ["run", "t"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.time() + 60
        while time.time() < deadline:
            if (self.work / "t" / "log.jsonl").exists() and len(self.log()) >= 3:
                break
            time.sleep(0.1)
        p.send_signal(signal.SIGKILL)
        p.wait()
        before = self.state()
        self.assertGreater(before["pairs_done"], 0)
        self.assertLess(before["pairs_done"], 200)
        self.sh("run", "t")
        after = self.state()
        self.assertEqual(after["pairs_done"], 200)
        self.assertEqual(after["games"], 400)
        rows = self.log()
        self.assertEqual(sum(r["pairs"] for r in rows if "error" not in r), 200)
        # Resumed batches continue the numbering, so every batch drew a fresh perturbation.
        batches = [r["batch"] for r in rows]
        self.assertEqual(len(batches), len(set(batches)))

    def test_waits_for_the_match_lock(self):
        lock = Path(self.tmp.name) / "match.lock"
        new = [a for a in self.new if a != "--no-lock"] + ["--lock", str(lock), "--games", "8"]
        subprocess.run(new, env=self.env, check=True, capture_output=True)
        holder = subprocess.Popen(["flock", str(lock), "sleep", "30"])
        try:
            deadline = time.time() + 10
            while subprocess.run(["flock", "-n", str(lock), "true"]).returncode == 0 and time.time() < deadline:
                time.sleep(0.05)
            p = subprocess.Popen(self.base + ["run", "t"], env=self.env, stdout=subprocess.PIPE, text=True)
            first = p.stdout.readline()
            self.assertIn("waiting for", first)
            self.assertEqual(self.state()["pairs_done"], 0)
        finally:
            holder.kill()
            holder.wait()
        p.communicate(timeout=60)
        self.assertEqual(p.returncode, 0)
        self.assertEqual(self.state()["games"], 8)

    def test_stop_then_run_resumes(self):
        subprocess.run(self.new + ["--games", "400"], env=self.env, check=True, capture_output=True)
        env = dict(self.env, FAKE_SLEEP="0.05")
        p = subprocess.Popen(self.base + ["run", "t"], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        deadline = time.time() + 60
        while time.time() < deadline and not ((self.work / "t" / "log.jsonl").exists() and len(self.log()) >= 2):
            time.sleep(0.1)
        self.sh("stop", "t")
        out, _ = p.communicate(timeout=60)
        self.assertEqual(p.returncode, 130)
        self.assertIn("interrupted", out)
        self.assertLess(self.state()["pairs_done"], 200)
        self.assertNotIn("error", "".join(json.dumps(r) for r in self.log()))  # killed batches are dropped, not failed
        self.sh("run", "t")
        self.assertEqual(self.state()["games"], 400)

    def test_a_broken_tool_stops_the_run_without_moving_theta(self):
        subprocess.run(self.new + ["--games", "40"], env=self.env, check=True, capture_output=True)
        cfg_path = self.work / "t" / "config.json"
        cfg = json.loads(cfg_path.read_text())
        cfg["tool_bin"] = "/bin/false"
        cfg_path.write_text(json.dumps(cfg))
        r = self.sh("run", "t", check=False)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("failed", r.stderr)
        st = self.state()
        self.assertEqual(st["pairs_done"], 0)
        self.assertEqual(st["theta"], {"LMR_BASE": 0.0, "LMP_BASE": 3.0})


if __name__ == "__main__":
    unittest.main()
