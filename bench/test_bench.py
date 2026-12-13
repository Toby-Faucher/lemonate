import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from unittest import mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402
import elo  # noqa: E402


def pts(*vals):
    return [{"commit": f"c{i}", "short": f"c{i}", "ts": 1000 + i * 86400, "author": "a", "subject": f"s{i}", "value": v}
            for i, v in enumerate(vals)]


class Records(unittest.TestCase):
    def test_lower_is_better_tracks_running_minimum(self):
        recs = bench.records(pts(10, 12, 8, 9, 5), True)
        self.assertEqual([r["value"] for r in recs], [10, 8, 5])
        self.assertAlmostEqual(recs[1]["improvement_pct"], 20.0)
        self.assertIsNone(recs[0]["improvement_pct"])

    def test_higher_is_better(self):
        recs = bench.records(pts(100, 90, 150), False)
        self.assertEqual([r["value"] for r in recs], [100, 150])
        self.assertAlmostEqual(recs[1]["improvement_pct"], 50.0)

    def test_held_days_and_current(self):
        recs = bench.records(pts(10, 9, 5), True)
        self.assertEqual(recs[0]["held_days"], 1.0)
        self.assertTrue(recs[-1]["current"])

    def test_equal_value_is_not_a_new_record(self):
        self.assertEqual(len(bench.records(pts(5, 5, 5), True)), 1)

    def test_noise_floor_ignores_tiny_improvements(self):
        # 100 -> 99.5 (-0.5%) is noise at a 1.5% floor; 100 -> 97 (-3%) is a record.
        old = dict(bench.RECORD_MIN_PCT)
        bench.RECORD_MIN_PCT["x"] = 1.5
        try:
            recs = bench.records(pts(100, 99.5, 97), True, "x")
        finally:
            bench.RECORD_MIN_PCT.clear()
            bench.RECORD_MIN_PCT.update(old)
        self.assertEqual([r["value"] for r in recs], [100, 97])
        self.assertAlmostEqual(recs[1]["improvement_pct"], 3.0)

    def test_drift_correction_moves_timings_towards_the_calibration_machine(self):
        # Machine 10% slower than at calibration (drift 0.9): the raw time is too long, so the
        # corrected time is shorter and the corrected nps higher.
        slow = {"ttd_ms": 1000.0, "ttd_light_ms": 100.0, "nps": 900_000}
        bench.normalise(slow, 0.9)
        self.assertAlmostEqual(slow["ttd_norm_ms"], 900.0)
        self.assertAlmostEqual(slow["ttd_light_norm_ms"], 90.0)
        self.assertEqual(slow["nps_norm"], 1_000_000)
        fast = {"ttd_ms": 1000.0, "ttd_light_ms": 100.0, "nps": 1_100_000}
        bench.normalise(fast, 1.1)
        self.assertAlmostEqual(fast["ttd_norm_ms"], 1100.0)
        self.assertEqual(fast["nps_norm"], 1_000_000)

    def test_elo_record_needs_a_gain_beyond_the_combined_error(self):
        def e(v, err, ts):
            return {"value": v, "err": err, "ts": ts}
        # +33 with +/-40 on both is inside the combined +/-57; +72 is outside it.
        recs = bench.records([e(1644, 46, 1), e(1716, 41, 2), e(1749, 39, 3), e(1757, 45, 4)], False, "elo")
        self.assertEqual([r["value"] for r in recs], [1644, 1716])

    def test_empty(self):
        self.assertEqual(bench.records([], True), [])


class Points(unittest.TestCase):
    def row(self, i, status="ok", dup=None, ttd=10.0):
        r = {"commit": f"c{i}", "short": f"c{i}", "ts": 100 + i, "author": "a", "subject": "s", "status": status,
             "ttd_norm_ms": ttd, "ttd_ms": ttd}
        if dup:
            r["dup_of"] = dup
        return r

    def test_skips_duplicates_and_failures(self):
        rows = [self.row(0), self.row(1, dup="c0"), self.row(2, status="build-failed"), self.row(3, ttd=None)]
        self.assertEqual([p["short"] for p in bench.points(rows, "ttd_ms")], ["c0"])

    def test_sorted_by_time(self):
        rows = [self.row(2), self.row(0), self.row(1)]
        self.assertEqual([p["short"] for p in bench.points(rows, "ttd_ms")], ["c0", "c1", "c2"])


class Parsing(unittest.TestCase):
    def test_last_info_with_nodes_wins(self):
        lines = ["info depth 3 nodes 10 time 1", "info string hi", "info depth 4 seldepth 6 nodes 99 nps 5", "bestmove e2e4"]
        self.assertEqual(bench.parse_info(lines), {"depth": 4, "nodes": 99})

    def test_no_info(self):
        self.assertEqual(bench.parse_info(["bestmove e2e4"]), {"nodes": 0, "depth": 0})


class Stats(unittest.TestCase):
    def test_bootstrap_ci_brackets_true_ratio(self):
        a = [200 + (i % 5) for i in range(12)]
        b = [100 + (i % 5) for i in range(12)]
        lo, hi = bench.bootstrap_ratio(a, b, n=500)
        self.assertLess(lo, 2.0)
        self.assertGreater(hi, 1.9)
        self.assertGreater(lo, 1.0)


class EloFit(unittest.TestCase):
    def test_half_the_points_rates_at_the_anchor(self):
        rating, err, games = elo.fit_rating({2000: (40, 40, 20)})
        self.assertAlmostEqual(rating, 2000, places=1)
        self.assertEqual(games, 100)
        self.assertGreater(err, 0)

    def test_three_quarters_of_the_points_is_400_log10_3_above(self):
        rating, _, _ = elo.fit_rating({2000: (60, 10, 30)})
        self.assertAlmostEqual(rating, 2000 + 400 * 1.0 * __import__("math").log10(3), places=1)

    def test_recovers_a_known_rating_from_two_anchors(self):
        results = {}
        for anchor in (1800, 2100):
            wins = round(elo.expected(1900 - anchor) * 100000)
            results[anchor] = (wins, 100000 - wins, 0)
        self.assertAlmostEqual(elo.fit_rating(results)[0], 1900, delta=1)

    def test_more_games_shrink_the_error(self):
        small = elo.fit_rating({2000: (20, 20, 10)})[1]
        large = elo.fit_rating({2000: (200, 200, 100)})[1]
        self.assertLess(large, small)

    def test_a_clean_sweep_is_flagged_as_outside_the_anchors(self):
        self.assertTrue(elo.saturated(elo.fit_rating({1500: (0, 100, 0)})[0]))
        self.assertTrue(elo.saturated(elo.fit_rating({1500: (100, 0, 0)})[0]))
        self.assertFalse(elo.saturated(elo.fit_rating({1500: (60, 20, 20)})[0]))

    def test_no_games_gives_no_rating(self):
        self.assertIsNone(elo.fit_rating({}))

    def test_log_parsing_counts_games_from_either_colour(self):
        log = (
            "Finished game 1 (v vs sf1500): 1-0 {White wins by adjudication}\n"
            "Finished game 2 (sf1500 vs v): 0-1 {Black wins by adjudication}\n"   # v wins both
            "Finished game 3 (v vs sf1800): 1/2-1/2 {Draw by 3-fold repetition}\n"
            "Finished game 4 (sf1800 vs v): 1-0 {White wins by adjudication}\n"   # v loses
            "Finished game 5 (sf2100 vs v): 1/2-1/2 {Draw by adjudication}\n"
            "Rank Name Elo +/- Games Score Draw\nnoise\n"
        )
        self.assertEqual(elo.parse_log(log), {1500: (2, 0, 0), 1800: (0, 1, 1), 2100: (0, 0, 1)})

    def test_games_between_two_anchors_are_ignored(self):
        self.assertEqual(elo.parse_log("Finished game 1 (sf1500 vs sf1800): 1-0 {x}\n"), {})


class Check(unittest.TestCase):
    def test_t_quantile_matches_the_table(self):
        for df, t in ((5, 2.571), (15, 2.131), (30, 2.042), (1000, 1.962)):
            self.assertAlmostEqual(bench.t_quantile(df), t, delta=0.01)

    def test_identical_sides_pass(self):
        st = bench.check_stats([1.0, 1.002, 0.998, 1.001, 0.999] * 4, 1.0)
        self.assertEqual(st["verdict"], "PASS")
        self.assertAlmostEqual(st["est_pct"], 0.0, places=1)
        self.assertLess(st["lo_pct"], 0)
        self.assertGreater(st["hi_pct"], 0)

    def test_clear_slowdown_regresses(self):
        st = bench.check_stats([1.03, 1.031, 1.029, 1.032, 1.028] * 4, 1.0)
        self.assertEqual(st["verdict"], "REGRESS")
        self.assertAlmostEqual(st["est_pct"], 3.0, places=1)

    def test_ci_straddling_the_tolerance_is_undecided(self):
        st = bench.check_stats([0.99, 1.03, 1.00, 1.02], 1.0)
        self.assertIsNone(st["verdict"])

    def test_one_pair_never_decides(self):
        self.assertIsNone(bench.check_stats([1.5], 1.0)["verdict"])

    def test_undecided_at_the_limit_fails_only_when_significant(self):
        # Slower than the tolerance but the CI includes zero: noise must not block a push.
        self.assertEqual(bench.final_verdict({"verdict": None, "est_pct": 1.4, "lo_pct": -0.2}, 1.0), ("PASS", True))
        self.assertEqual(bench.final_verdict({"verdict": None, "est_pct": 1.4, "lo_pct": 0.3}, 1.0), ("REGRESS", True))
        self.assertEqual(bench.final_verdict({"verdict": "PASS"}, 1.0), ("PASS", False))


class Sts(unittest.TestCase):
    LINE = ('1kr5/3n4/q3p2p/p2n2p1/PppB1P2/5BP1/1P2Q2P/3R2K1 w - - bm f5; id "STS(v12.0) Center Control.001"; '
            'c0 "f5=10, Be5+=2"; c7 "f5 Be5+"; c8 "10 2"; c9 "f4f5 d4e5";')

    def test_parse_reads_fen_theme_and_uci_points(self):
        [p] = bench.parse_sts(self.LINE + "\n\n")
        self.assertEqual(p["fen"], "1kr5/3n4/q3p2p/p2n2p1/PppB1P2/5BP1/1P2Q2P/3R2K1 w - -")
        self.assertEqual(p["theme"], 12)
        self.assertEqual(p["points"], {"f4f5": 10, "d4e5": 2})
        self.assertEqual(p["best"], "f4f5")

    def test_score_counts_solutions_and_partial_points(self):
        ps = bench.parse_sts("\n".join([self.LINE] * 3))
        sc = bench.sts_score(ps, ["f4f5", "d4e5", "a1a2"])
        self.assertEqual((sc["solved"], sc["points"], sc["max_points"], sc["by_theme"]), (1, 12, 30, [12]))

    def test_the_suite_file_parses_and_the_ci_subset_is_ten_per_theme(self):
        ps = bench.parse_sts(bench.STS_FILE.read_text())
        self.assertEqual(len(ps), 1500)
        self.assertTrue(all(p["points"][p["best"]] == 10 for p in ps))
        ci = bench.sts_select(ps, "ci")
        self.assertEqual([sum(p["theme"] == t for p in ci) for t in range(1, 16)], [10] * 15)


class Notes(unittest.TestCase):
    CHECK = {"cand": "c" * 40, "base": "b" * 40, "cand_srchash": "x", "base_srchash": "y", "verdict": "PASS",
             "tol_pct": 1.0, "est_pct": 0.1, "lo_pct": -0.2, "hi_pct": 0.4, "cand_ms": 4270.0, "pairs": 16,
             "measured": 1795000000}
    STS = {"commit": "c" * 40, "subset": "full", "nodes": 100000, "solved": 596, "positions": 1500,
           "points": 7838, "max_points": 15000}

    def test_rows_of_another_schema_are_skipped(self):
        text = "\n".join([json.dumps(self.CHECK), json.dumps(self.STS), "not json", "5", json.dumps({"verdict": "PASS"})])
        self.assertEqual(bench.parse_note_rows(text, bench.CHECK_FIELDS), [self.CHECK])
        self.assertEqual(bench.parse_note_rows(text, bench.STS_FIELDS), [self.STS])

    def test_checks_lists_check_and_sts_rows_and_skips_the_rest(self):
        with tempfile.TemporaryDirectory() as d:
            def g(*a):
                subprocess.run(["git", "-C", d, *a], check=True, capture_output=True)
            g("init", "-q")
            g("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "subject one")
            # The crash: a non-check row in refs/notes/bench (here an STS row and junk) next to a check row.
            for row in (json.dumps(self.CHECK), json.dumps(self.STS), "junk"):
                g("-c", "user.name=t", "-c", "user.email=t@t", "notes", "--ref", "refs/notes/bench", "append", "-m", row)
            g("-c", "user.name=t", "-c", "user.email=t@t", "notes", "--ref", "refs/notes/sts", "append", "-m", json.dumps(self.STS))
            out = io.StringIO()
            with mock.patch.object(bench, "ROOT", Path(d)), contextlib.redirect_stdout(out):
                bench.cmd_checks(Namespace(rev="HEAD", limit=10, no_sts=False))
                lines = out.getvalue().splitlines()
                self.assertEqual(len(lines), 2, lines)
                self.assertIn("PASS", lines[0])
                self.assertIn("STS full", lines[1])
                self.assertIn("596/1500", lines[1])
                out.truncate(0)
                out.seek(0)
                bench.cmd_checks(Namespace(rev="HEAD", limit=10, no_sts=True))
                self.assertEqual(len(out.getvalue().splitlines()), 1)
                self.assertEqual(bench.previous_check("WORKTREE")["verdict"], "PASS")


class EloAnchors(unittest.TestCase):
    def test_anchors_are_parsed_sorted_and_checked_against_stockfish_range(self):
        self.assertEqual(elo.parse_anchors(None), elo.ANCHORS)
        self.assertEqual(elo.parse_anchors("2850,2100, 2400,2700"), (2100, 2400, 2700, 2850))
        for bad in ("2100,3000", "1000", "x,2100"):
            with self.assertRaises(SystemExit):
                elo.parse_anchors(bad)

    def test_the_gauntlet_plays_the_chosen_anchors_and_old_metas_keep_the_default(self):
        cmd = elo.gauntlet_cmd("e", "sf", "b.epd", "g.pgn", 4, (2100, 2850))
        self.assertIn("name=sf2100", cmd)
        self.assertIn("option.UCI_Elo=2850", cmd)
        self.assertNotIn("sf1500", cmd)
        fc = elo.fastchess_gauntlet_cmd("fastchess", "e", "sf", "b.epd", "g.pgn", (2700, 2850))
        self.assertEqual(fc[1:5], ["-tournament", "gauntlet", "-seeds", "1"])
        self.assertIn("name=sf2850", fc)
        self.assertIn("option.UCI_Elo=2700", fc)
        self.assertIn(f"timemargin={elo.TIME_MARGIN_MS}", fc)
        self.assertEqual(elo.anchors_of({}), elo.ANCHORS)
        self.assertEqual(elo.anchors_of({"anchors": [2400, 2700]}), (2400, 2700))


class SourceHash(unittest.TestCase):
    """The build cache and the reused check and STS results are keyed by src_hash."""

    def test_a_new_net_changes_the_hash_and_docs_do_not(self):
        with tempfile.TemporaryDirectory() as d:
            def g(*a):
                return subprocess.run(["git", "-C", d, *a], check=True, capture_output=True, text=True).stdout
            def commit(path, text):
                (Path(d) / path).parent.mkdir(parents=True, exist_ok=True)
                (Path(d) / path).write_text(text)
                g("add", "-A")
                g("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", path)
                return g("rev-parse", "HEAD").strip()
            g("init", "-q")
            base = commit("src/lib.rs", "fn main() {}")
            net1 = commit("nets/net.nnue", "one")
            net2 = commit("nets/net.nnue", "two")
            docs = commit("readme.md", "words")
            with mock.patch.object(bench, "ROOT", Path(d)):
                hashes = [bench.src_hash(c) for c in (base, net1, net2, docs)]
                self.assertEqual(len(set(hashes[:3])), 3, "the net file must be part of the source hash")
                self.assertEqual(hashes[2], hashes[3], "a docs-only commit keeps its parent's hash")
                (Path(d) / "nets/net.nnue").write_text("three")
                with mock.patch.object(bench, "WORK", Path(d) / ".work"):
                    wip, _ = bench.snapshot_worktree()
                (Path(d) / "nets/net.nnue").write_text("two")
                with mock.patch.object(bench, "WORK", Path(d) / ".work2"):
                    clean, _ = bench.snapshot_worktree()
                self.assertNotEqual(wip, clean, "an uncommitted net change must change the WORKTREE hash")


class Series(unittest.TestCase):
    def test_the_podman_series_keeps_its_hash_and_native_builds_start_their_own(self):
        cfgs = {r["cfg"] for r in bench.read_history() if r.get("env", {}).get("image") == bench.CONFIG["image"]}
        self.assertEqual(cfgs, {bench.suite_hash(bench.CONFIG["image"])})
        self.assertNotEqual(bench.suite_hash("native rustc 1.99.1"), bench.suite_hash(bench.CONFIG["image"]))
        self.assertNotEqual(bench.suite_hash("native rustc 1.99.1"), bench.suite_hash("native rustc 1.100.0"))

    def test_list_and_report_show_only_the_newest_series(self):
        rows = [{"cfg": "a", "n": 1}, {"cfg": "b", "n": 2}, {"cfg": "a", "n": 3}, {"cfg": "b", "n": 4}]
        self.assertEqual([r["n"] for r in bench.series_rows(rows)], [2, 4])
        self.assertEqual(bench.series_rows([]), [])

    def test_native_binaries_are_cached_per_toolchain(self):
        self.assertNotEqual(bench.native_bin_dir("rustc 1.99.1"), bench.native_bin_dir("rustc 1.98.1"))


def fake_builder(tmp, kind="native", cfg="s1"):
    b = object.__new__(bench.Builder)
    b.kind, b.cfg, b.ident, b.env = kind, cfg, "native rustc test", {}
    b.bindir, b.anchor_file = Path(tmp) / "bin", Path(tmp) / "anchor-native.json"
    b.bindir.mkdir(exist_ok=True)
    return b


class Builders(unittest.TestCase):
    def test_podman_without_podman_exits_with_a_hint(self):
        with mock.patch.object(bench.shutil, "which", return_value=None):
            with self.assertRaises(SystemExit) as cm:
                bench.Builder("podman")
        self.assertIn("--builder native", str(cm.exception))

    def test_native_build_skips_cached_and_failed_and_pins_one_core_each(self):
        with tempfile.TemporaryDirectory() as d:
            b = fake_builder(d)
            (b.bindir / "cached").write_text("")
            (b.bindir / "broken.fail").write_text("")
            with mock.patch.object(bench, "native_build_many") as nbm, contextlib.redirect_stdout(io.StringIO()):
                b.build([("cached", "c1", None), ("broken", "c2", None), ("new", "c3" * 20, None)])
            sides = nbm.call_args.args[0]
            self.assertEqual([s["srchash"] for s in sides], ["new"])
            self.assertEqual(nbm.call_args.kwargs["cpus"], bench.CONFIG["build_cpus"])
            self.assertEqual(nbm.call_args.kwargs["jobs"], 1)

    def test_anchor_belongs_to_its_series_and_must_be_a_commit(self):
        with tempfile.TemporaryDirectory() as d:
            b = fake_builder(d)
            m = {"status": "ok", "ttd_ms": 1000.0, "nps": 5}
            bench.set_anchor(b, {"commit": "WORKTREE", "srchash": "wip-1"}, m)
            self.assertIsNone(b.anchor())
            bench.set_anchor(b, {"commit": "abc", "srchash": "h1"}, m)
            self.assertEqual((b.anchor()["srchash"], b.anchor()["commit"]), ("h1", "abc"))
            bench.set_anchor(b, {"commit": "def", "srchash": "h2"}, m)  # the first one stays
            self.assertEqual(b.anchor()["srchash"], "h1")
            other = fake_builder(d, cfg="s2")  # a new toolchain: new series, new anchor
            self.assertIsNone(other.anchor())

    def test_a_missing_anchor_binary_is_rebuilt_from_its_commit(self):
        with tempfile.TemporaryDirectory() as d:
            b = fake_builder(d)
            b.anchor_file.write_text(json.dumps({"srchash": "h1", "commit": "abc", "cfg": "s1", "ttd_ms": 1000.0}))
            built = []
            b.build = lambda jobs: built.extend(jobs)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(bench.measure_anchor(b), 1.0)  # still missing after the fake build
            self.assertEqual(built, [("h1", "abc", None)])


class LoadGuard(unittest.TestCase):
    def fake_clock(self):
        t = [0.0]
        return t, (lambda: t[0]), (lambda s: t.__setitem__(0, t[0] + s))

    def test_starts_at_once_when_quiet(self):
        _, clock, sleep = self.fake_clock()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(bench.wait_for_quiet(1.0, 60, read_load=lambda: 0.4, sleep=sleep, clock=clock), 0.4)

    def test_waits_until_load_drops(self):
        t, clock, sleep = self.fake_clock()
        loads = iter([3.0, 2.0, 0.9])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(bench.wait_for_quiet(1.0, 600, read_load=lambda: next(loads), sleep=sleep, clock=clock), 0.9)
        self.assertEqual(t[0], 30)
        self.assertIn("waiting for a quiet machine: 1-min load 3.00", out.getvalue())

    def test_times_out_with_its_own_exit_code(self):
        _, clock, sleep = self.fake_clock()
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err), \
                self.assertRaises(SystemExit) as cm:
            bench.wait_for_quiet(1.0, 60, read_load=lambda: 2.5, sleep=sleep, clock=clock)
        self.assertEqual(cm.exception.code, bench.EXIT_BUSY)
        self.assertIn("gave up after 60s", err.getvalue())

    def test_monitor_subtracts_our_own_engines(self):
        # 16 engines busy plus 2 CPUs of someone else's build, then the build stops.
        t, busy, own = [0.0], [0.0], [0.0]
        m = bench.LoadMonitor(lambda: own[0], busy_ms=lambda: busy[0], clock=lambda: t[0], count_self=False)
        m.sample()
        for outside in (2.0, 2.0, 0.0, 0.0, 0.0):
            t[0] += 1
            own[0] += 16 * 1000
            busy[0] += (16 + outside) * 1000
            m.sample()
        self.assertEqual(m.summary(), {"min": 0.0, "median": 0.0, "max": 2.0, "n": 5})

    def test_monitor_skips_a_short_tail_unless_it_is_the_only_window(self):
        t, busy = [0.0], [0.0]
        m = bench.LoadMonitor(lambda: 0, busy_ms=lambda: busy[0], clock=lambda: t[0], count_self=False)
        m.sample()
        t[0], busy[0] = 0.2, 800.0  # 4 CPUs for 0.2 s: a blip
        m.sample(force=True)
        self.assertEqual(m.samples, [4.0])
        t[0], busy[0] = 5.2, 1800.0
        m.sample()
        t[0], busy[0] = 5.4, 2600.0
        m.sample(force=True)
        self.assertEqual(m.samples, [4.0, 0.2])

    def test_report_warns_only_over_the_threshold(self):
        lines, noisy = bench.load_report({"min": 0.1, "median": 0.3, "max": 0.8, "n": 9}, 1.0)
        self.assertFalse(noisy)
        self.assertEqual(len(lines), 1)
        lines, noisy = bench.load_report({"min": 0.1, "median": 1.4, "max": 2.8, "n": 9}, 1.0)
        self.assertTrue(noisy)
        self.assertIn("NOISY", "\n".join(lines))

    def test_options_flags_beat_env_beat_config(self):
        a = Namespace(max_load=None, noisy_load=None, no_wait=False, wait_timeout=None)
        with mock.patch.dict(bench.os.environ, {}, clear=True):
            self.assertEqual(bench.load_opts(a), (bench.CONFIG["quiet_load"], bench.CONFIG["noisy_load"], True,
                                                  bench.CONFIG["quiet_wait_s"]))
        env = {"LEMONATE_BENCH_MAX_LOAD": "3", "LEMONATE_BENCH_NOISY_LOAD": "4", "LEMONATE_BENCH_NO_WAIT": "1",
               "LEMONATE_BENCH_WAIT_TIMEOUT": "5"}
        with mock.patch.dict(bench.os.environ, env, clear=True):
            self.assertEqual(bench.load_opts(a), (3.0, 4.0, False, 5.0))
            self.assertEqual(bench.load_opts(Namespace(max_load=2.0, noisy_load=6.0, no_wait=False, wait_timeout=9)),
                             (2.0, 6.0, False, 9))

    def test_start_and_noisy_thresholds_are_separate(self):
        # Defaults: start below 1.0, but an idle spike to 1.6 during the run is not NOISY; 2.4 is.
        self.assertEqual((bench.CONFIG["quiet_load"], bench.CONFIG["noisy_load"]), (1.0, 2.0))
        self.assertFalse(bench.load_report({"min": 0.2, "median": 0.6, "max": 1.6, "n": 9}, bench.CONFIG["noisy_load"])[1])
        self.assertTrue(bench.load_report({"min": 0.2, "median": 1.8, "max": 2.4, "n": 9}, bench.CONFIG["noisy_load"])[1])


if __name__ == "__main__":
    unittest.main()
