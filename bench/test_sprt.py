#!/usr/bin/env python3
"""Tests for the pieces of sprt.py that decide what a match result means."""
import argparse
import contextlib
import io
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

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


NEAR = [60, 193, 320, 227, 111]  # logistic [0, 5] LLR 2.941764: short of ln(19) = 2.944439, though it prints as 2.94
OVER = [60, 193, 320, 227, 112]  # LLR 2.9826


def near_block(penta, printed, w=0):
    return fc_block(2 * sum(penta), w, 0, 0, penta, printed)


class ExactVerdict(unittest.TestCase):
    """The LLR fastchess prints has two decimals; the verdict must come from the full-precision one."""

    def test_printed_2_94_that_is_really_2_9418_is_not_h1(self):
        r = sprt.parse(near_block(NEAR, "2.94"), META)
        self.assertAlmostEqual(r["llr"], 2.941764, places=5)
        self.assertIsNone(r["verdict"])
        self.assertFalse(r.get("llr_ambiguous"))

    def test_full_precision_over_the_bound_is_h1(self):
        r = sprt.parse(near_block(OVER, "2.98"), META)
        self.assertEqual(r["verdict"], "H1")

    def test_bounds_are_unrounded_and_follow_the_match_not_the_config(self):
        r = sprt.parse(near_block(NEAR, "2.94"), META)
        self.assertAlmostEqual(r["llr_bounds_exact"][1], 2.944439, places=5)
        self.assertEqual(r["llr_bounds"], [-2.94, 2.94])  # what is shown stays as it was
        # a match launched with alpha = beta = 0.01 has bounds +-4.595 whatever research/config.toml says now
        r = sprt.parse(near_block(OVER, "2.98"), dict(META, alpha=0.01, beta=0.01))
        self.assertIsNone(r["verdict"])
        self.assertAlmostEqual(r["llr_bounds_exact"][1], 4.595119, places=5)

    def test_printed_value_only_is_ambiguous_at_a_bound_and_decided_beyond_it(self):
        # counts that do not reproduce the printed LLR (so it is all there is): 2.94 may be either side
        r = sprt.parse(near_block([1, 4, 8, 5, 2], "2.94"), META)
        self.assertEqual((r["verdict"], r["llr_ambiguous"]), (None, True))
        self.assertEqual(sprt.parse(near_block([1, 4, 8, 5, 2], "2.95"), META)["verdict"], "H1")
        self.assertEqual(sprt.parse(near_block([1, 4, 8, 5, 2], "-2.95"), META)["verdict"], "H0")
        self.assertEqual(sprt.parse(near_block([1, 4, 8, 5, 2], "-2.94"), META)["llr_ambiguous"], True)
        self.assertEqual(sprt.parse(near_block([1, 4, 8, 5, 2], "2.93"), META)["llr_ambiguous"], False)

    def test_finished_match_with_an_ambiguous_llr_says_so(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            (d / "started").write_text("started=1\n")
            (d / "finished").write_text("finished=9 rc=0\n")
            (d / "log").write_text(near_block([1, 4, 8, 5, 2], "2.94"))
            (d / "m.json").write_text(json.dumps(dict(META, name="m", dir=t, runner="bawn")))
            old, sprt.WORK = sprt.WORK, d
            try:
                r = sprt.status_many(["m"])[0]
            finally:
                sprt.WORK = old
        self.assertEqual(r["verdict"], "inconclusive (LLR within rounding of a bound)")

    def test_config_result_uses_full_precision_and_unrounded_bounds(self):
        def result(penta, **meta):
            st = {"wins": 0, "losses": 0, "draws": 2 * sum(penta), "penta_LL": penta[0], "penta_LD": penta[1],
                  "penta_WL": penta[2], "penta_DD": 0, "penta_WD": penta[3], "penta_WW": penta[4]}
            with tempfile.TemporaryDirectory() as t:
                (Path(t) / "config.json").write_text(json.dumps({"stats": {"new vs old": st}}))
                return sprt.config_result(t, dict(META, **meta))
        near = result(NEAR)
        self.assertIsNone(near["verdict"])  # 2.941764 rounds to 2.94 >= 2.94, which used to read H1
        self.assertEqual(near["llr_bounds"], [-2.94, 2.94])
        self.assertEqual(result(OVER)["verdict"], "H1")
        self.assertIsNone(result(OVER, alpha=0.01, beta=0.01)["verdict"])

    def test_saved_score_with_the_same_games_beats_an_ambiguous_log(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            penta = NEAR
            st = {"wins": 0, "losses": 0, "draws": 2 * sum(penta), "penta_LL": penta[0], "penta_LD": penta[1],
                  "penta_WL": penta[2], "penta_DD": 0, "penta_WD": penta[3], "penta_WW": penta[4]}
            (d / "config.json").write_text(json.dumps({"stats": {"new vs old": st}}))
            (d / "started").write_text("started=1\n")
            (d / "finished").write_text("finished=9 rc=0\n")
            # the log's block has other counts for the same number of games and prints 2.94
            (d / "log").write_text(fc_block(2 * sum(penta), 0, 0, 0, [1, 4, 8, 5, 2], "2.94"))
            (d / "m.json").write_text(json.dumps(dict(META, name="m", dir=t, runner="bawn")))
            old, sprt.WORK = sprt.WORK, d
            try:
                r = sprt.status_many(["m"])[0]
            finally:
                sprt.WORK = old
        self.assertEqual(r["penta"], NEAR)
        self.assertEqual(r["verdict"], "inconclusive (game cap reached)")


class ProcessIdentity(unittest.TestCase):
    """pause/cancel/status find a match's processes by its whole directory, not by `sprt/NAME`."""

    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.root = Path(self.t.name)
        self.procs = []

    def tearDown(self):
        for p in self.procs:
            p.kill()
            p.wait()
        self.t.cleanup()

    def spawn(self, d):
        d.mkdir(parents=True)
        p = subprocess.Popen(["bash", "-c", "sleep 30; true", str(d)])
        self.procs.append(p)
        return p.pid

    def test_same_name_in_two_worktrees_is_two_matches(self):
        a = self.root / "wt-a" / "bench" / ".work" / "sprt" / "m"
        b = self.root / "wt-b" / "bench" / ".work" / "sprt" / "m"
        pa, pb = self.spawn(a), self.spawn(b)
        time.sleep(0.2)
        self.assertEqual(sprt.match_pids(sprt.dir_pattern(a)), [pa])
        self.assertEqual(sprt.match_pids(sprt.dir_pattern(b)), [pb])
        (a / "pid").write_text(str(pa))
        self.assertTrue(sprt.match_alive(a, "m"))
        self.procs[0].kill()
        self.procs[0].wait()
        self.assertFalse(sprt.match_alive(a, "m"))  # the other worktree's `m` does not keep it alive
        self.assertTrue(sprt.match_alive(b, "m"))

    def test_siblings_and_regex_dots_do_not_match(self):
        base = self.root / "sprt"
        m, longer, dotted, other = base / "a.b", base / "a.b-2", base / "a.bc", base / "aXb"
        pids = {d.name: self.spawn(d) for d in (m, longer, dotted, other)}
        time.sleep(0.2)
        self.assertEqual(sprt.match_pids(sprt.dir_pattern(m)), [pids["a.b"]])

    def test_pause_signals_only_its_own_worktrees_match(self):
        a, b = (self.root / w / "bench" / ".work" / "sprt" / "m" for w in ("wt-a", "wt-b"))
        pa, pb = self.spawn(a), self.spawn(b)
        time.sleep(0.2)
        pids = sprt.match_pids(sprt.dir_pattern(a))
        sprt.kill_all(sprt.dir_pattern(a))
        self.assertTrue(sprt.wait_gone(sprt.dir_pattern(a), 5))
        self.assertEqual(pids, [pa])
        self.assertEqual(sprt.match_pids(sprt.dir_pattern(b)), [pb])


FAKE_CARGO = r"""#!/bin/sh
# `cargo clean` does nothing; `cargo build` takes a while, writes the engine of the checked-out revision into
# the shared target dir and lingers before it returns, as a real build does while it links and reports.
[ "$1" = clean ] && exit 0
while [ $# -gt 0 ]; do [ "$1" = --target-dir ] && t="$2"; shift; done
sleep 0.3
mkdir -p "$t/release"
printf '#!/bin/sh\necho uciok\necho built-from-%s\n' "$(cat rev)" > "$t/release/lemonate"
chmod +x "$t/release/lemonate"
sleep 0.3
"""


class BuildRace(unittest.TestCase):
    """Two starts in one worktree build different revisions into the same cargo target dir."""

    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        root = Path(self.t.name)
        bindir = root / "bin"
        bindir.mkdir()
        (bindir / "cargo").write_text(FAKE_CARGO)
        (bindir / "cargo").chmod(0o755)
        self.work = root / "work"
        self.work.mkdir()

        def checkout(commit):
            src = self.work / "src" / commit[:12]
            src.mkdir(parents=True, exist_ok=True)
            (src / "rev").write_text(commit[:12])
            return src
        env = dict(os.environ, PATH=f"{bindir}{os.pathsep}{os.environ['PATH']}")
        patches = [mock.patch.object(sprt, "WORK", self.work), mock.patch.object(sprt, "checkout", checkout),
                   mock.patch.object(sprt, "rust_env", lambda: (env, "rustc 1.0")),
                   mock.patch.object(sprt.batch, "TARGET", "x86_64-unknown-linux-musl")]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(self.t.cleanup)

    def run_two(self, build):
        out = {}
        threads = [threading.Thread(target=lambda c=c: out.__setitem__(c, build(c))) for c in ("a" * 40, "b" * 40)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        return out

    def test_concurrent_native_builds_keep_their_own_executable(self):
        out = self.run_two(sprt.build_native)
        for commit, path in out.items():
            self.assertIn(f"built-from-{commit[:12]}", Path(path).read_text())

    def test_without_the_lock_the_race_is_real(self):
        # guards the test above: with the lock disabled, one of the two copies the other's executable
        with mock.patch.object(sprt.batch, "build_lock", lambda *a: contextlib.nullcontext()):
            out = self.run_two(sprt.build_native)
        wrong = [c for c, p in out.items() if f"built-from-{c[:12]}" not in Path(p).read_text()]
        self.assertTrue(wrong)

    def test_concurrent_musl_builds_keep_their_own_executable(self):
        build = lambda c: sprt.batch.build_static(c, sprt.rust_env, sprt.checkout, self.work, sprt.RUSTFLAGS)
        out = self.run_two(build)
        for commit, path in out.items():
            self.assertIn(f"built-from-{commit[:12]}", Path(path).read_text())

    def test_the_second_start_of_one_revision_reuses_the_first_build(self):
        calls = []
        real = sprt._build_native
        with mock.patch.object(sprt, "_build_native", lambda *a: (calls.append(1), real(*a))[1]):
            a = threading.Thread(target=sprt.build_native, args=("c" * 40,))
            a.start()
            sprt.build_native("c" * 40)
            a.join()
        self.assertEqual(len(calls), 1)


class RemoteNames(unittest.TestCase):
    def test_binary_names_carry_their_content(self):
        with tempfile.TemporaryDirectory() as t:
            a, b = Path(t) / "a", Path(t) / "b"
            a.write_bytes(b"one")
            b.write_bytes(b"two")
            self.assertEqual(sprt.batch.content_name(a, "lemonate-abc", "-musl"),
                             sprt.batch.content_name(a, "lemonate-abc", "-musl"))
            self.assertNotEqual(sprt.batch.content_name(a, "lemonate-abc", "-musl"),
                                sprt.batch.content_name(b, "lemonate-abc", "-musl"))
            self.assertRegex(sprt.batch.content_name(a, "lemonate-abc", "-musl"), r"^lemonate-abc-[0-9a-f]{10}-musl$")

    def test_ship_names_the_remote_file_by_content_and_ships_a_changed_binary(self):
        with tempfile.TemporaryDirectory() as t:
            binary = Path(t) / "lemonate-abc"
            seen = []

            def fake_sh(*cmd, **kw):
                seen.append(cmd)
                return subprocess.CompletedProcess(cmd, 0, "", "")  # nothing there yet
            with mock.patch.object(sprt, "sh", fake_sh):
                binary.write_bytes(b"one")
                first = sprt.ship(binary)
                binary.write_bytes(b"two")  # same commit name, rebuilt differently
                second = sprt.ship(binary)
        self.assertNotEqual(first, second)
        self.assertTrue(first.startswith("/root/engines/lemonate-abc-"))
        self.assertTrue(any("scp" in c for c in seen))


class FastchessCommand(unittest.TestCase):
    def setUp(self):
        self.cmd = sprt.fastchess_cmd("/fc", "/cand", "/base", "/book.epd", "/out/games.pgn", 8000, 0, 5, "4+0.04",
                                      alpha=0.05, beta=0.05)

    def test_pairs_and_pentanomial_logistic_sprt(self):
        c = self.cmd
        self.assertEqual(c[0], "/fc")
        self.assertIn("-repeat", c)
        self.assertEqual(c[c.index("-games") + 1], "2")
        self.assertEqual(c[c.index("-rounds") + 1], "8000")
        self.assertEqual(c[c.index("-report") + 1], "penta=true")
        i = c.index("-sprt")
        self.assertEqual(c[i + 1:i + 6], ["elo0=0", "elo1=5", "alpha=0.05", "beta=0.05", "model=logistic"])

    def test_alpha_and_beta_are_the_matchs_own(self):
        c = sprt.fastchess_cmd("/fc", "/cand", "/base", "/book.epd", "/out/games.pgn", 8000, 0, 10, "4+0.04",
                               alpha=0.01, beta=0.2)
        i = c.index("-sprt")
        self.assertEqual(c[i + 1:i + 6], ["elo0=0", "elo1=10", "alpha=0.01", "beta=0.2", "model=logistic"])

    def test_without_them_the_config_decides(self):
        c = sprt.fastchess_cmd("/fc", "/cand", "/base", "/book.epd", "/out/games.pgn", 8000, 0, 10)
        i = c.index("-sprt")
        self.assertEqual(c[i + 3:i + 5], [f"alpha={sprt.RESEARCH['sprt']['alpha']}", f"beta={sprt.RESEARCH['sprt']['beta']}"])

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


class SprtSettings(unittest.TestCase):
    def test_a_gain_test_defaults_to_0_10_with_beta_0_2(self):
        self.assertEqual(sprt.sprt_settings(), (0, 10, 0.05, 0.2))

    def test_the_shipped_config_says_so(self):
        s = sprt.RESEARCH["sprt"]
        self.assertEqual((s["elo0"], s["elo1"], s["alpha"], s["beta"]), (0, 10, 0.05, 0.2))
        self.assertEqual(s["guard"], {"elo0": -3, "elo1": 1, "beta": 0.05})

    def test_a_non_regression_guard_keeps_beta_0_05(self):
        self.assertEqual(sprt.sprt_settings(-3, 1), (-3, 1, 0.05, 0.05))
        self.assertEqual(sprt.sprt_settings(-4, 1), (-4, 1, 0.05, 0.05))
        self.assertEqual(sprt.sprt_settings(guard=True), (-3, 1, 0.05, 0.05))

    def test_a_negative_elo0_alone_takes_the_guards_elo1(self):
        self.assertEqual(sprt.sprt_settings(-3), (-3, 1, 0.05, 0.05))

    def test_explicit_gain_bounds_still_use_the_gain_beta(self):
        self.assertEqual(sprt.sprt_settings(0, 5), (0, 5, 0.05, 0.2))
        self.assertEqual(sprt.sprt_settings(None, 3), (0, 3, 0.05, 0.2))

    def test_alpha_and_beta_override_either_kind(self):
        self.assertEqual(sprt.sprt_settings(0, 5, 0.1, 0.05), (0, 5, 0.1, 0.05))
        self.assertEqual(sprt.sprt_settings(-3, 1, None, 0.1), (-3, 1, 0.05, 0.1))

    def test_bad_values_are_refused(self):
        for kw in ({"elo0": 5, "elo1": 5}, {"beta": 0}, {"alpha": 0.6, "beta": 0.5}, {"guard": True, "elo1": 3}):
            with self.assertRaises(SystemExit, msg=str(kw)):
                sprt.sprt_settings(**kw)

    def test_a_match_without_its_own_alpha_and_beta_is_an_old_0_05_one(self):
        self.assertEqual(sprt.sprt_params({"elo0": 0, "elo1": 5})[:2], (0.05, 0.05))
        self.assertEqual(sprt.sprt_params({"alpha": 0.01, "beta": 0.2})[:2], (0.01, 0.2))
        self.assertEqual(sprt.penta_stats([1, 2, 3, 2, 1], 0, 5)["llr_bounds"], [-2.94, 2.94])


class PowerCard(unittest.TestCase):
    def test_the_bounds_are_the_winning_and_losing_probabilities_at_the_ends(self):
        for beta in (0.05, 0.2):
            p0, _ = sprt.power_row(0, 0, 10, 0.05, beta, 0.05)
            p1, _ = sprt.power_row(10, 0, 10, 0.05, beta, 0.05)
            self.assertAlmostEqual(p0, 0.05, places=3)
            self.assertAlmostEqual(p1, 1 - beta, places=3)

    def test_expected_games_at_the_middle_is_the_most_and_at_elo0_and_elo1_are_like_wald(self):
        n = {e: sprt.power_row(e, 0, 5, 0.05, 0.05, 0.05)[1] for e in (0, 2.5, 5, 10)}
        self.assertGreater(n[2.5], n[0])
        self.assertGreater(n[0], n[10])
        self.assertAlmostEqual(n[0], n[5], delta=1)  # symmetric bounds: the same at both ends
        hi = math.log(0.95 / 0.05)
        mu = (sprt.elo_score(5) - sprt.elo_score(0)) ** 2 / (2 * 0.05)  # LLR per pair at elo1
        self.assertAlmostEqual(n[5], 2 * (0.95 * hi - 0.05 * hi) / mu, delta=n[5] * 0.01)

    def test_zero_drift_is_the_limit_of_small_drift(self):
        s0, s1 = sprt.elo_score(0), sprt.elo_score(5)
        mid = 400 * math.log10((s0 + s1) / 2 / (1 - (s0 + s1) / 2))  # the true Elo whose score is the midpoint
        p, n = sprt.power_row(mid, 0, 5, 0.05, 0.05, 0.05)
        p2, n2 = sprt.power_row(mid + 0.01, 0, 5, 0.05, 0.05, 0.05)
        self.assertAlmostEqual(p, 0.5, places=3)
        self.assertAlmostEqual(n, n2, delta=n * 0.001)

    def test_a_gain_test_at_0_10_beta_0_2_needs_far_fewer_games_than_0_5(self):
        old = sprt.power_row(5, 0, 5, 0.05, 0.05, 0.05)[1]
        new = sprt.power_row(5, 0, 10, 0.05, 0.2, 0.05)[1]  # a +5 gain, the one the old bounds were sized for
        self.assertLess(new, old * 0.3)

    def test_no_warning_when_the_cap_is_enough(self):
        text, warning = sprt.power_card(0, 10, 0.05, 0.2, 16000, 0.05)
        self.assertIsNone(warning)
        self.assertIn("SPRT [0, 10] alpha 0.05 beta 0.2", text)
        self.assertIn("-1.56 .. 2.77", text)
        self.assertNotIn("over the cap", text)

    def test_warns_when_the_cap_cannot_reach_elo1(self):
        text, warning = sprt.power_card(0, 3, 0.05, 0.2, 4000, 0.05)
        self.assertIn("cap of 4000 games", warning)
        self.assertIn("+3 Elo", warning)
        self.assertIn("(over the cap)", text)

    def test_the_default_guard_fits_its_cap_only_barely_at_the_ends(self):
        text, warning = sprt.power_card(-3, 1, 0.05, 0.05, 16000, 0.05)
        self.assertIsNone(warning)  # about 16k games at +1: the guard is the test that needs the whole cap

    def test_the_power_command_prints_the_card_and_the_warning_apart(self):
        out, err = io.StringIO(), io.StringIO()
        args = argparse.Namespace(elo0=None, elo1=3.0, alpha=None, beta=None, guard=False, games=4000)
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            sprt.power(args)
        self.assertIn("power card: SPRT [0, 3]", out.getvalue())
        self.assertTrue(err.getvalue().startswith("warning: the cap of 4000 games"))


def pgn_game(rnd, white, black, result):
    return (f'[Event "x"]\n[Site "y"]\n[Round "{rnd}"]\n[White "{white}"]\n[Black "{black}"]\n'
            f'[Result "{result}"]\n\n1. e4 e5 {{+0.1/10 0.5s}} {result}\n\n')


def pgn_pair(rnd, first, second):
    """A pair of the candidate ('new'): its results in game 1 (white) and game 2 (black), as W / D / L."""
    res = {"W": ("1-0", "0-1"), "D": ("1/2-1/2", "1/2-1/2"), "L": ("0-1", "1-0")}
    return pgn_game(rnd, "new", "old", res[first][0]) + pgn_game(rnd, "old", "new", res[second][1])


class PairDigits(unittest.TestCase):
    def test_each_pair_is_its_pentanomial_bucket_in_completion_order(self):
        pgn = "".join(pgn_pair(i + 1, *rr) for i, rr in enumerate(["LL", "LD", "DL", "WL", "LW", "DD", "WD", "DW", "WW"]))
        self.assertEqual(sprt.pair_digits(pgn), "011222334")

    def test_the_candidate_playing_black_first_is_the_same_pair(self):
        pgn = pgn_game(1, "old", "new", "0-1") + pgn_game(1, "new", "old", "1/2-1/2")
        self.assertEqual(sprt.pair_digits(pgn), "3")

    def test_pairs_arrive_interleaved_and_count_when_their_second_game_does(self):
        pgn = (pgn_game(1, "new", "old", "1-0") + pgn_game(2, "new", "old", "0-1")
               + pgn_game(2, "old", "new", "1-0") + pgn_game(1, "old", "new", "0-1"))
        self.assertEqual(sprt.pair_digits(pgn), "04")

    def test_an_unfinished_game_and_a_lone_game_make_no_pair(self):
        pgn = pgn_pair(1, "W", "W") + pgn_game(2, "new", "old", "*") + pgn_game(3, "new", "old", "1-0")
        self.assertEqual(sprt.pair_digits(pgn), "4")

    def test_an_interrupted_pair_that_was_played_again_counts_once(self):
        pgn = pgn_game(7, "new", "old", "1-0") + pgn_pair(7, "L", "L")  # the lost game, then the pair as replayed
        self.assertEqual(sprt.pair_digits(pgn), "0")

    def test_empty_and_movetext_only_input(self):
        self.assertEqual(sprt.pair_digits(""), "")
        self.assertEqual(sprt.pair_digits("1. e4 e5 *\n"), "")


class WritePairs(unittest.TestCase):
    def run_write(self, pgn, penta):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            if pgn is not None:
                (d / "games.pgn").write_text(pgn)
            out = d / "exp"
            out.mkdir()
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                sprt.write_pairs(out, {"dir": t}, {"penta": penta})
            f = out / "pairs.txt"
            return (f.read_text() if f.exists() else None), buf.getvalue()

    def test_written_when_the_counts_are_the_matchs(self):
        pgn = pgn_pair(1, "W", "W") + pgn_pair(2, "D", "D") + pgn_pair(3, "L", "L")
        text, said = self.run_write(pgn, [1, 0, 1, 0, 1])
        self.assertEqual(text, "420\n")
        self.assertEqual(said, "")

    def test_not_written_when_the_pgn_disagrees_with_the_score(self):
        text, said = self.run_write(pgn_pair(1, "W", "W"), [0, 0, 1, 0, 1])
        self.assertIsNone(text)
        self.assertIn("pairs.txt not written", said)

    def test_not_written_without_a_pgn(self):
        text, said = self.run_write(None, [0, 0, 0, 0, 1])
        self.assertIsNone(text)
        self.assertIn("pairs.txt not written", said)


class StartMatch(unittest.TestCase):
    """`start` with the builds and the match mocked out: what it records and prints."""

    def start(self, **kw):
        args = dict(name="m", base="a" * 40, cand="b" * 40, elo0=None, elo1=None, alpha=None, beta=None, guard=False,
                    games=None, max_games=None, tc=None, threads=None, force=False, runner="bawn")
        args.update(kw)
        out, err = io.StringIO(), io.StringIO()
        with tempfile.TemporaryDirectory() as t, mock.patch.object(sprt, "WORK", Path(t)), \
                mock.patch.object(sprt, "resolve", lambda r: r), mock.patch.object(sprt, "build_native", lambda c: Path("/b")), \
                mock.patch.object(sprt, "start_local", return_value={"dir": t, "fastchess": "/fc", "cmd": []}) as sl, \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            sprt.start(argparse.Namespace(**args))
            meta = json.loads((Path(t) / "m.json").read_text())
        return meta, sl, out.getvalue(), err.getvalue()

    def test_default_is_a_gain_test_with_its_card(self):
        meta, sl, out, err = self.start()
        self.assertEqual((meta["elo0"], meta["elo1"], meta["alpha"], meta["beta"]), (0, 10, 0.05, 0.2))
        self.assertEqual(sl.call_args.args[-2:], (0.05, 0.2))  # fastchess is given the match's own alpha and beta
        self.assertIn("bounds [0, 10]  alpha 0.05 beta 0.2  up to 16000 games", out)
        self.assertIn("power card: SPRT [0, 10] alpha 0.05 beta 0.2", out)
        self.assertEqual(err, "")

    def test_a_guard_keeps_beta_0_05(self):
        meta, sl, out, err = self.start(elo0=-3.0, elo1=1.0)
        self.assertEqual((meta["elo0"], meta["elo1"], meta["alpha"], meta["beta"]), (-3, 1, 0.05, 0.05))
        self.assertEqual(sl.call_args.args[-2:], (0.05, 0.05))
        self.assertIn("power card: SPRT [-3, 1] alpha 0.05 beta 0.05", out)

    def test_a_book_of_its_own_is_kept_in_the_meta_and_given_to_the_match(self):
        with tempfile.TemporaryDirectory() as t:
            book = Path(t) / "eg.epd"
            book.write_text("8/8/4k3/8/8/4K3/4P3/8 w - - 0 1\n")
            meta, sl, out, err = self.start(book=str(book))
        self.assertEqual(meta["book"], str(book.resolve()))
        self.assertEqual(sl.call_args.kwargs["book"], str(book.resolve()))

    def test_a_book_must_be_a_non_empty_file_and_needs_the_bawn_runner(self):
        with tempfile.TemporaryDirectory() as t:
            empty = Path(t) / "empty.epd"
            empty.write_text("")
            with self.assertRaises(SystemExit) as e:
                self.start(book=str(empty))
            self.assertIn("not a non-empty file", str(e.exception))
            with self.assertRaises(SystemExit) as e:
                self.start(book=str(Path(t) / "missing.epd"))
            self.assertIn("not a non-empty file", str(e.exception))

    def test_a_cap_that_cannot_reach_elo1_warns_but_still_queues(self):
        meta, sl, out, err = self.start(elo1=3.0, games=4000)
        self.assertEqual(meta["game_cap"], 4000)
        self.assertIn("queued 'm'", out)
        self.assertIn("warning: the cap of 4000 games", err)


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
            # (`; true` keeps bash from exec'ing the sleep, which would drop the directory from the command line)
            proc = subprocess.Popen(["bash", "-c", "sleep 30; true", t]) if alive else None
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


SAMPLE = Path(__file__).resolve().parent / "fixtures" / "games-sample.pgn"


def depth_game(white, black, moves, fen=None, result="1-0"):
    """A fastchess-shaped game: `moves` is the movetext as fastchess writes it (SAN, then its comment)."""
    tags = f'[Event "x"]\n[Round "1"]\n[White "{white}"]\n[Black "{black}"]\n[Result "{result}"]\n'
    return tags + (f'[SetUp "1"]\n[FEN "{fen}"]\n' if fen else "") + f"\n{moves} {result}\n\n"


class DepthDelta(unittest.TestCase):
    """The mean search depth of the candidate ('new') and the base ('old'), from the per-move comments of
    games.pgn. SAMPLE is 4 pairs (8 games) cut from the real PGN of 0077-fifty-move-scale (fastchess 1.8.3,
    10+0.1): `{+1.27/16 0.444s}` is score/depth time; it holds mate scores, a draw and a game that starts with
    black to move. The expected numbers were computed apart from sprt.py (per-game means, 95% normal interval)."""

    def sums(self, pgn):
        acc = sprt.depth_acc()
        for g in re.split(r"^(?=\[Event )", pgn, flags=re.M):
            if g.strip():
                sprt.depth_add(acc, g)
        return sprt.depth_result(acc)

    def test_a_real_sample_gives_the_delta_and_its_interval(self):
        r = self.sums(SAMPLE.read_text())
        self.assertEqual((r["games"], r["cand"], r["base"]), (8, 14.226, 14.104))
        self.assertEqual((r["delta"], r["delta_err"]), (0.122, 0.326))

    def test_a_game_gives_each_engines_mean_whichever_colour_it_has(self):
        moves = "1. e4 {+0.30/10 0.1s} e5 {-0.20/20 0.1s} 2. Nf3 {+0.30/12 0.1s} Nc6 {-0.20/18 0.1s}"
        self.assertEqual(sprt.game_depths(depth_game("new", "old", moves)), (11, 19))
        self.assertEqual(sprt.game_depths(depth_game("old", "new", moves)), (19, 11))

    def test_the_fen_decides_who_moves_first(self):
        fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1"
        moves = "1... e5 {-0.20/10 0.1s} 2. Nf3 {+0.30/20 0.1s}"
        self.assertEqual(sprt.game_depths(depth_game("new", "old", moves, fen)), (20, 10))

    def test_mate_scores_and_the_ending_note_still_count_their_depth(self):
        moves = ("1. e4 {+M5/17 0.1s} e5 {-M4/18 0.1s} 2. Qh5 {+M3/17 0.1s} "
                 "Ke7 {-M2/20 0.1s, White wins by adjudication}")
        self.assertEqual(sprt.game_depths(depth_game("new", "old", moves)), (17, 19))

    def test_a_move_without_a_comment_counts_for_nothing(self):
        moves = "1. e4 e5 {-0.20/10 0.1s} 2. Nf3 {+0.30/20 0.1s} Nc6"
        self.assertEqual(sprt.game_depths(depth_game("new", "old", moves)), (20, 10))

    def test_games_that_cannot_say_are_left_out(self):
        self.assertIsNone(sprt.game_depths(depth_game("new", "old", "1. e4 e5")))  # no comments
        self.assertIsNone(sprt.game_depths(depth_game("new", "old", "1. e4 {+0.3/10 0.1s} e5")))  # one side only
        self.assertIsNone(sprt.game_depths(depth_game("a", "b", "1. e4 {+0.3/10 0.1s} e5 {-0.2/9 0.1s}")))
        self.assertIsNone(sprt.depth_result(sprt.depth_acc()))
        self.assertEqual(self.sums(""), None)

    def test_the_interval_needs_two_games(self):
        moves = "1. e4 {+0.30/10 0.1s} e5 {-0.20/8 0.1s}"
        r = self.sums(depth_game("new", "old", moves))
        self.assertEqual((r["games"], r["delta"], "delta_err" in r), (1, 2.0, False))
        r = self.sums(depth_game("new", "old", moves) + depth_game("old", "new", moves))
        self.assertEqual((r["games"], r["delta"], r["delta_err"]), (2, 0.0, 3.92))  # +2 and -2: sd 2.83

    def test_the_cache_reads_only_what_was_added_and_agrees_with_a_full_read(self):
        text = SAMPLE.read_text()
        games = [g for g in re.split(r"^(?=\[Event )", text, flags=re.M) if g]
        cut = len("".join(games[:3])) + 40  # the 4th game is cut mid-line: still being written
        with tempfile.TemporaryDirectory() as t:
            meta, pgn = {"dir": t}, Path(t) / "games.pgn"
            pgn.write_text(text[:cut])
            self.assertEqual(sprt.match_depth(meta)["games"], 3)
            saved = json.loads((Path(t) / "depth.json").read_text())
            self.assertEqual(saved["offset"], len("".join(games[:3]).encode()))
            with mock.patch.object(sprt, "depth_add", wraps=sprt.depth_add) as add:
                pgn.write_text(text)
                full = sprt.match_depth(meta)
                self.assertEqual(add.call_count, 5)  # games 4-8 only
            self.assertEqual(full, self.sums(text))
            self.assertEqual(sprt.match_depth(meta, cache=False), full)

    def test_a_match_started_over_is_not_read_from_the_old_cache(self):
        games = [g for g in re.split(r"^(?=\[Event )", SAMPLE.read_text(), flags=re.M) if g]
        with tempfile.TemporaryDirectory() as t:
            meta, pgn = {"dir": t}, Path(t) / "games.pgn"
            pgn.write_text("".join(games[:6]))
            sprt.match_depth(meta)
            pgn.write_text("".join(games[4:]))  # another file, still longer than the cached offset's prefix
            self.assertEqual(sprt.match_depth(meta), self.sums("".join(games[4:])))
            pgn.write_text("".join(games[:1]))  # shorter than the offset
            self.assertEqual(sprt.match_depth(meta), self.sums("".join(games[:1])))

    def test_no_pgn_is_no_depth(self):
        with tempfile.TemporaryDirectory() as t:
            self.assertIsNone(sprt.match_depth({"dir": t}))

    def test_the_line_shows_it_beside_the_score(self):
        res = {"name": "m", "state": "RUNNING", "games": 8, "w": 3, "l": 2, "d": 3, "verdict": None,
               "depth": {"games": 8, "cand": 14.226, "base": 14.104, "delta": 0.122, "delta_err": 0.326}}
        self.assertIn("  depth +0.12 +/- 0.33 (cand 14.23, base 14.10)", sprt.fmt(res))
        del res["depth"]["delta_err"]
        self.assertIn("  depth +0.12 (cand 14.23, base 14.10)", sprt.fmt(res))
        del res["depth"]
        self.assertNotIn("depth", sprt.fmt(res))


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

    def test_record_keeps_the_depth_delta_and_status_shows_it(self):
        (self.rdir / "games.pgn").write_text(SAMPLE.read_text())
        (sprt.WORK / "m.json").write_text(json.dumps(self.meta))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            sprt.status(argparse.Namespace(names=["m"]))
        self.assertIn("depth +0.12 +/- 0.33 (cand 14.23, base 14.10)", out.getvalue())
        _, s = self.record(stopped=True)
        self.assertEqual(s["depth"], {"games": 8, "cand": 14.226, "base": 14.104, "delta": 0.122, "delta_err": 0.326})

    def test_record_without_a_pgn_has_no_depth_and_says_so(self):
        (sprt.WORK / "m.json").write_text(json.dumps(self.meta))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            sprt.record(argparse.Namespace(name="m", id="0099-x", reason=None, stopped=True))
        self.assertIn("no depth in sprt.json", out.getvalue())
        self.assertNotIn("depth", json.loads((sprt.ROOT / "research/experiments/0099-x/sprt.json").read_text()))


class Pace(unittest.TestCase):
    def test_eta_to_the_cap_at_the_pace_so_far(self):
        gpm, eta = sprt.pace(2000, 3600, 16000)  # 2000 games in an hour: 14000 left, 7 hours
        self.assertAlmostEqual(gpm, 100 / 3)
        self.assertAlmostEqual(eta, 7 * 3600)

    def test_eta_to_a_budget_and_at_the_target(self):
        gpm, eta = sprt.pace(500, 1800, 1000)  # half way in half an hour
        self.assertAlmostEqual(gpm, 500 / 30)
        self.assertAlmostEqual(eta, 1800)
        self.assertEqual(sprt.pace(1000, 1800, 1000)[1], 0)
        self.assertEqual(sprt.pace(1200, 1800, 1000)[1], 0)  # never negative

    def test_no_pace_before_games_or_a_minute_of_play(self):
        self.assertEqual(sprt.pace(0, 3600, 16000), (None, None))
        self.assertEqual(sprt.pace(10, 59, 16000), (None, None))
        self.assertEqual(sprt.pace(10, None, 16000), (None, None))

    def test_durations(self):
        self.assertEqual(sprt.fmt_dur(25200), "7h00m")
        self.assertEqual(sprt.fmt_dur(3599), "59m")
        self.assertEqual(sprt.fmt_dur(150), "2m")


class LlrTrend(unittest.TestCase):
    LOG = "".join(fc_block(g, g // 2, g // 3, g - g // 2 - g // 3, [1, 2, 3, 4, 5], llr)
                  for g, llr in ((1000, "0.50"), (1600, "1.00"), (1700, "1.20"), (2000, "1.50")))

    def test_compares_with_the_last_block_at_least_ten_minutes_of_play_back(self):
        # 33.3 games a minute: ten minutes back from 2000 games is game 1667, so the 1600 block.
        self.assertEqual(sprt.llr_trend(self.LOG, 100 / 3), (1.5, 1.0))
        # 200 games a minute: back to game 0, before any block.
        self.assertIsNone(sprt.llr_trend(self.LOG, 200))

    def test_not_derivable_gives_none(self):
        self.assertIsNone(sprt.llr_trend(self.LOG, None))
        self.assertIsNone(sprt.llr_trend(fc_block(40, 16, 10, 14, [1, 4, 8, 5, 2], "0.42"), 4))  # one block
        self.assertIsNone(sprt.llr_trend("", 4))
        self.assertIsNone(sprt.llr_trend(LOG, 4))  # a cutechess log has no blocks


def fake_proc(*words):
    """A live process whose command line holds `words` (a stand-in for fastchess or a waiting shell)."""
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", *map(str, words)])


class QueueFixture(unittest.TestCase):
    """Matches of two worktrees in a tempdir, each with bench/.work/sprt, read by queue_rows."""

    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.root = Path(self.t.name).resolve()
        self.wts = [self.root / "wt-a", self.root / "wt-b"]
        for wt in self.wts:
            (wt / "bench" / ".work" / "sprt").mkdir(parents=True)
        self.procs = []
        self.saved = sprt.WORK, sprt.ROOT
        sprt.WORK, sprt.ROOT = self.wts[0] / "bench" / ".work" / "sprt", self.wts[0]

    def tearDown(self):
        sprt.WORK, sprt.ROOT = self.saved
        for p in self.procs:
            p.kill()
            p.wait()
        self.t.cleanup()

    def proc(self, *words):
        p = fake_proc(*words)
        self.procs.append(p)
        return p

    def mk(self, name, files=None, wt=0, cancelled=False, **meta):
        work = self.wts[wt] / "bench" / ".work" / "sprt"
        rdir = work / name
        rdir.mkdir()
        for f, text in (files or {}).items():
            (rdir / f).write_text(text)
        m = {"name": name, "base": "b", "cand": "c", "elo0": 0, "elo1": 5, "rounds": 8000, "game_cap": 16000,
             "budget": None, "tc": "10+0.1", "runner": "bawn", "dir": str(rdir), "tool": "fastchess",
             "queued": 1000}
        m.update(meta)
        (work / f"{name}{'.cancelled' if cancelled else '.json'}").write_text(json.dumps(m))
        return rdir

    def rows(self):
        rows, remote = sprt.queue_rows(worktrees=self.wts, procs=sprt.process_cmdlines())
        self.remote = remote
        return {(Path(r["worktree"]).name, r["name"]): r for r in rows}


class Queue(QueueFixture):
    def test_running_match_has_pace_eta_and_llr_trend(self):
        rdir = self.wts[0] / "bench" / ".work" / "sprt" / "r"
        fc = self.proc("fastchess", "-pgnout", f"file={rdir}/games.pgn")
        self.mk("r", {"started": f"started={int(time.time()) - 3600}", "pid": str(fc.pid), "log": LlrTrend.LOG})
        r = self.rows()[("wt-a", "r")]
        self.assertEqual((r["state"], r["games"], r["target"]), ("running", 2000, 16000))
        self.assertAlmostEqual(r["games_per_min"], 100 / 3, delta=0.05)
        self.assertAlmostEqual(r["eta_s"], 7 * 3600, delta=60)
        self.assertEqual((r["llr"], r["llr_bounds"]), (1.5, [-2.94, 2.94]))
        self.assertEqual((r["llr_10m_ago"], r["llr_change_10m"]), (1.0, 0.5))
        self.assertIn("running", sprt.queue_table(list(self.rows().values())))

    def test_eta_runs_to_the_budget_when_there_is_one(self):
        rdir = self.wts[0] / "bench" / ".work" / "sprt" / "r"
        fc = self.proc("fastchess", f"file={rdir}/games.pgn")
        self.mk("r", {"started": f"started={int(time.time()) - 3600}", "pid": str(fc.pid), "log": LlrTrend.LOG},
                budget=4000)
        r = self.rows()[("wt-a", "r")]
        self.assertEqual((r["target"], r["budget"]), (4000, 4000))
        self.assertAlmostEqual(r["eta_s"], 3600, delta=60)

    def test_young_match_has_no_trend_and_says_na(self):
        rdir = self.wts[0] / "bench" / ".work" / "sprt" / "r"
        fc = self.proc("fastchess", f"file={rdir}/games.pgn")
        self.mk("r", {"started": f"started={int(time.time()) - 300}", "pid": str(fc.pid),
                      "log": fc_block(20, 8, 6, 6, [1, 2, 4, 2, 1], "0.1") + fc_block(40, 16, 10, 14, [1, 4, 8, 5, 2], "0.4")})
        r = self.rows()[("wt-a", "r")]
        self.assertEqual(r["state"], "running")
        self.assertIsNone(r["llr_change_10m"])
        self.assertTrue(sprt.queue_table([r]).splitlines()[1].endswith("n/a"))

    def test_dead_pid_without_finished_is_stalled(self):
        # What a server restart leaves: started, a pid that is gone, no `finished`.
        self.mk("s", {"started": "started=100", "pid": "999999999", "log": LlrTrend.LOG})
        r = self.rows()[("wt-a", "s")]
        self.assertEqual((r["state"], r["games"]), ("stalled", 2000))
        self.assertIn("sprt.py resume s", r["note"])
        self.assertIsNone(r["eta_s"])
        self.assertIn("stalled (!)", sprt.queue_table([r]))

    def test_a_live_pid_that_is_not_fastchess_is_stalled(self):
        rdir = self.wts[0] / "bench" / ".work" / "sprt" / "s"
        other = self.proc("tail", "-f", f"{rdir}/log")  # names the match directory, is not fastchess
        self.mk("s", {"started": "started=100", "pid": str(other.pid)})
        self.assertEqual(self.rows()[("wt-a", "s")]["state"], "stalled")

    def test_same_name_alive_in_another_worktree_does_not_save_a_dead_match(self):
        live = self.wts[1] / "bench" / ".work" / "sprt" / "x"
        fc = self.proc("fastchess", f"file={live}/games.pgn")
        self.mk("x", {"started": "started=100", "pid": "999999999"}, wt=0)
        self.mk("x", {"started": "started=100", "pid": str(fc.pid), "log": LlrTrend.LOG}, wt=1)
        rows = self.rows()
        self.assertEqual((rows[("wt-a", "x")]["state"], rows[("wt-b", "x")]["state"]), ("stalled", "running"))

    def test_queued_is_a_waiting_process_and_without_one_it_is_stalled(self):
        rdir = self.wts[1] / "bench" / ".work" / "sprt" / "q"
        self.proc("bash", "-c", f"cd {rdir}; flock /l bash -c x")
        self.mk("q", wt=1)
        self.mk("q2", wt=1)  # its sibling name must not count as waiting
        self.mk("lost", wt=0)
        rows = self.rows()
        self.assertEqual(rows[("wt-b", "q")]["state"], "queued")
        self.assertEqual((rows[("wt-b", "q")]["games"], rows[("wt-b", "q")]["eta_s"]), (0, None))
        self.assertEqual(rows[("wt-b", "q2")]["state"], "stalled")
        self.assertEqual(rows[("wt-a", "lost")]["state"], "stalled")
        self.assertIn("nothing is waiting", rows[("wt-a", "lost")]["note"])

    def test_finished_h1_and_h0_keep_their_verdict_and_have_no_eta(self):
        self.mk("h1", {"started": "started=1000", "finished": "finished=4000 rc=0\n", "log": FC_H1})
        self.mk("h0", {"started": "started=1000", "finished": "finished=4000 rc=0\n", "log": FC_H0})
        rows = self.rows()
        h1 = rows[("wt-a", "h1")]
        self.assertEqual((h1["state"], h1["verdict"], h1["games"], h1["eta_s"]), ("finished", "H1", 5200, None))
        self.assertAlmostEqual(h1["games_per_min"], 5200 / 50)  # 3000 s of play
        self.assertEqual(rows[("wt-a", "h0")]["verdict"], "H0")
        self.assertEqual(sprt.state_text(h1), "finished H1")

    def test_budget_stop_and_cap_stop_are_finished_and_say_so(self):
        self.mk("b", {"started": "started=1000", "finished": "finished=4000 rc=0\n", "log": FC_RUNNING},
                budget=40, rounds=20)
        self.mk("c", {"started": "started=1000", "finished": "finished=4000 rc=0\n", "log": FC_CAP})
        rows = self.rows()
        self.assertEqual((rows[("wt-a", "b")]["verdict"], rows[("wt-a", "b")]["target"]), ("stopped at budget (40 games)", 40))
        self.assertEqual(sprt.state_text(rows[("wt-a", "b")]), "finished (budget)")
        self.assertEqual(sprt.state_text(rows[("wt-a", "c")]), "finished (cap)")

    def test_paused_and_cancelled_and_failed(self):
        self.mk("p", {"log": FC_RUNNING}, paused=1)
        self.mk("k", {"log": FC_RUNNING}, cancelled=True)
        self.mk("f", {"started": "started=1", "finished": "finished=9 rc=137\n"})
        rows = self.rows()
        self.assertEqual((rows[("wt-a", "p")]["state"], rows[("wt-a", "p")]["games"]), ("paused", 40))
        self.assertIsNone(rows[("wt-a", "p")]["eta_s"])
        self.assertEqual(rows[("wt-a", "k")]["state"], "cancelled")
        self.assertEqual((rows[("wt-a", "f")]["state"], rows[("wt-a", "f")]["verdict"]), ("failed", "match process failed"))

    def test_chess_test_matches_are_counted_not_read(self):
        self.mk("remote", runner="chess-test", dir="/root/sprt/remote")
        old = sprt.sh
        sprt.sh = lambda *a, **k: self.fail("queue must not ssh")
        try:
            rows = self.rows()
        finally:
            sprt.sh = old
        self.assertEqual((rows, self.remote), ({}, 1))

    def test_rows_are_ordered_running_queued_paused_stalled_finished_cancelled(self):
        rdir = self.wts[0] / "bench" / ".work" / "sprt" / "r"
        fc = self.proc("fastchess", f"file={rdir}/games.pgn")
        self.proc("bash", "-c", f"cd {self.wts[1] / 'bench' / '.work' / 'sprt' / 'q'}; flock /l x")
        self.mk("done", {"started": "started=1", "finished": "finished=9 rc=0\n", "log": FC_H1})
        self.mk("k", cancelled=True)
        self.mk("s", {"started": "started=1", "pid": "999999999"})
        self.mk("p", paused=1)
        self.mk("r", {"started": f"started={int(time.time()) - 100}", "pid": str(fc.pid)})
        self.mk("q", wt=1)
        rows, _ = sprt.queue_rows(worktrees=self.wts, procs=sprt.process_cmdlines())
        self.assertEqual([r["name"] for r in rows], ["r", "q", "p", "s", "done", "k"])

    def test_json_output_has_every_field(self):
        self.mk("s", {"started": "started=100", "pid": "999999999", "log": LlrTrend.LOG})
        out = io.StringIO()
        old = sprt.worktree_dirs
        sprt.worktree_dirs = lambda: self.wts
        try:
            with contextlib.redirect_stdout(out):
                sprt.queue(argparse.Namespace(json=True))
        finally:
            sprt.worktree_dirs = old
        doc = json.loads(out.getvalue())
        (row,) = doc["matches"]
        for key in ("name", "worktree", "dir", "state", "verdict", "games", "target", "elo", "elo_err", "llr",
                    "llr_bounds", "games_per_min", "eta_s", "llr_10m_ago", "llr_change_10m", "wall_s"):
            self.assertIn(key, row)
        self.assertEqual((row["state"], row["worktree"]), ("stalled", str(self.wts[0])))
        self.assertEqual(doc["chess_test_not_shown"], 0)


class WorktreeDirs(unittest.TestCase):
    def test_finds_sibling_worktrees_that_have_matches(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t).resolve()
            repo = root / "repo"
            git = lambda *a, cwd=repo: subprocess.run(
                ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *a], cwd=cwd, check=True,
                capture_output=True)
            repo.mkdir()
            git("init", "-q", "-b", "main")
            git("commit", "-q", "--allow-empty", "-m", "x")
            git("worktree", "add", "-q", str(root / "with"), "-b", "w1")
            git("worktree", "add", "-q", str(root / "without"), "-b", "w2")
            for d in (repo, root / "with"):
                (d / "bench" / ".work" / "sprt").mkdir(parents=True)
            old = sprt.ROOT
            sprt.ROOT = root / "with"  # asked from a linked worktree, it still sees the main one
            try:
                self.assertEqual(sprt.worktree_dirs(), [root / "with", repo])
            finally:
                sprt.ROOT = old


class ExperimentId(unittest.TestCase):
    def test_letter_of_a_rerun_is_dropped(self):
        self.assertEqual(sprt.experiment_id("0085b-lmr-pv-ttcap"), ("0085-lmr-pv-ttcap", None))
        self.assertEqual(sprt.experiment_id("0085-lmr-pv-ttcap"), ("0085-lmr-pv-ttcap", None))

    def test_names_without_number_slug_have_no_id(self):
        for bad in ("smoke", "0085", "0085b", "0085bc-x", "x-0085-y", "pipeline-check"):
            self.assertIsNone(sprt.experiment_id(bad)[0], bad)


class Autorecord(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.root = Path(self.t.name).resolve()
        self.saved = sprt.WORK, sprt.ROOT
        sprt.WORK, sprt.ROOT = self.root / "bench" / ".work" / "sprt", self.root
        sprt.WORK.mkdir(parents=True)
        self.exp = self.root / "research" / "experiments"
        self.exp.mkdir(parents=True)

    def tearDown(self):
        sprt.WORK, sprt.ROOT = self.saved
        self.t.cleanup()

    def mk(self, name, finished=True, log=FC_H1, **meta):
        rdir = sprt.WORK / name
        rdir.mkdir()
        files = {"started": "started=1000", "log": log}
        if finished:
            files["finished"] = "finished=4000 rc=0\n"
        for f, text in files.items():
            (rdir / f).write_text(text)
        m = {"name": name, "base": "b1", "cand": f"c-{name}", "elo0": 0, "elo1": 5, "rounds": 8000,
             "game_cap": 16000, "budget": None, "tc": "10+0.1", "runner": "bawn", "dir": str(rdir),
             "tool": "fastchess"}
        m.update(meta)
        (sprt.WORK / f"{name}.json").write_text(json.dumps(m))

    def experiment(self, id_, **files):
        (self.exp / id_).mkdir()
        for f, text in files.items():
            (self.exp / id_ / f).write_text(text)

    def run_auto(self, dry_run):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            sprt.autorecord(argparse.Namespace(dry_run=dry_run))
        return out.getvalue()

    def snapshot(self):
        return {str(p.relative_to(self.root)): p.read_text() for p in self.root.rglob("*") if p.is_file()
                and "bench/.work" not in str(p)}

    def fixtures(self):
        self.mk("0085b-lmr-pv-ttcap")                      # re-run: id 0085-lmr-pv-ttcap is free
        self.mk("0086-simple")
        self.mk("0087-hyp")
        self.experiment("0087-hyp", **{"hypothesis.md": "written first\n"})
        self.mk("0088-done")
        self.experiment("0088-done", **{"result.json": "{}"})
        self.mk("0089b-rerun")
        self.experiment("0089-rerun", **{"result.json": "{}"})
        self.mk("0090b-twin"), self.mk("0090c-twin")
        self.mk("smoke")
        self.mk("0091-patch")
        self.experiment("0091-patch", **{"patch.diff": "keep me\n"})
        self.mk("0092-nogames", log="")
        self.mk("0093-queued", finished=False)

    def test_dry_run_lists_what_it_would_do_and_writes_nothing(self):
        self.fixtures()
        before = self.snapshot()
        out = self.run_auto(dry_run=True)
        self.assertIn("would record 0085b-lmr-pv-ttcap -> 0085-lmr-pv-ttcap: H1, 5200 games", out)
        self.assertIn("would record 0086-simple -> 0086-simple: H1", out)
        self.assertIn("would record 0087-hyp -> 0087-hyp: H1", out)  # a hypothesis.md alone is not a record
        self.assertNotIn("0088-done", out)  # recorded already: nothing to say
        self.assertIn("skip 0089b-rerun: research/experiments/0089-rerun already exists", out)
        self.assertIn("skip 0090b-twin: ambiguous: 0090b-twin, 0090c-twin all map to 0090-twin", out)
        self.assertIn("skip 0090c-twin: ambiguous", out)
        self.assertIn("skip smoke: its name is not NUMBER[letter]-slug", out)
        self.assertIn("skip 0091-patch: research/experiments/0091-patch already has patch.diff", out)
        self.assertIn("skip 0092-nogames: it played no games", out)
        self.assertNotIn("0093-queued", out)  # not finished
        self.assertIn("would record 3, skipped 6, already recorded 1", out)
        self.assertEqual(self.snapshot(), before)

    def test_records_the_same_as_record_and_never_overwrites(self):
        self.fixtures()
        before = self.snapshot()
        out = self.run_auto(dry_run=False)
        self.assertIn("recorded 3, skipped 6, already recorded 1", out)
        new = self.exp / "0085-lmr-pv-ttcap"
        result = json.loads((new / "result.json").read_text())
        self.assertEqual((result["status"], result["candidate_commit"]), ("accepted", "c-0085b-lmr-pv-ttcap"))
        for f in sprt.RECORD_FILES:
            self.assertTrue((new / f).exists(), f)
        self.assertEqual((self.exp / "0087-hyp" / "hypothesis.md").read_text(), "written first\n")
        self.assertTrue((self.exp / "0087-hyp" / "result.json").exists())
        after = self.snapshot()
        for path, text in before.items():  # every file that existed is as it was
            self.assertEqual(after[path], text, path)
        self.assertFalse((self.exp / "0090-twin").exists())
        self.assertFalse((self.exp / "0092-nogames").exists())

    def test_second_run_finds_nothing_left_to_record(self):
        self.fixtures()
        self.run_auto(dry_run=False)
        before = self.snapshot()
        out = self.run_auto(dry_run=False)
        self.assertIn("recorded 0, skipped 6, already recorded 4", out)
        self.assertNotIn("write hypothesis.md", out)
        self.assertEqual(self.snapshot(), before)

    def test_a_rerun_recorded_by_hand_under_its_id_counts_as_recorded(self):
        self.mk("0085b-x")
        self.experiment("0085-x", **{"result.json": json.dumps({"baseline_commit": "b1", "candidate_commit": "c-0085b-x"})})
        out = self.run_auto(dry_run=True)
        self.assertIn("would record 0, skipped 0, already recorded 1", out)

    def test_record_match_refuses_to_overwrite_when_asked_not_to(self):
        self.mk("0094-x")
        self.experiment("0094-x", **{"sprt.json": "keep\n"})
        with self.assertRaises(SystemExit) as cm:
            sprt.record_match("0094-x", "0094-x", overwrite=False)
        self.assertIn("already has sprt.json", str(cm.exception.code))
        self.assertEqual((self.exp / "0094-x" / "sprt.json").read_text(), "keep\n")
        self.assertFalse((self.exp / "0094-x" / "result.json").exists())
        with contextlib.redirect_stdout(io.StringIO()):
            sprt.record_match("0094-x", "0094-x")  # `record` itself still re-records
        self.assertTrue((self.exp / "0094-x" / "result.json").exists())


if __name__ == "__main__":
    unittest.main()
