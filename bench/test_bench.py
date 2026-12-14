import contextlib
import io
import json
import subprocess
import sys
import tempfile
import time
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

    def test_both_runners_play_with_the_same_time_margin(self):
        cc = elo.gauntlet_cmd("e", "sf", "b.epd", "g.pgn", 4)
        fc = elo.fastchess_gauntlet_cmd("fastchess", "e", "sf", "b.epd", "g.pgn")
        self.assertIn(f"timemargin={elo.TIME_MARGIN_MS}", cc)
        self.assertIn(f"timemargin={elo.TIME_MARGIN_MS}", fc)

    def test_settings_of_names_the_tool_tc_and_margin(self):
        tc = elo.sprt.RESEARCH["match"]["tc"]
        self.assertEqual(elo.settings_of("bawn"), {"tool": "fastchess", "tc": tc, "timemargin_ms": 500})
        self.assertEqual(elo.settings_of("chess-test", {"tool": "cutechess", "tc": "1+0.1", "timemargin_ms": 500}),
                         {"tool": "cutechess", "tc": "1+0.1", "timemargin_ms": 500})
        # an old meta from before the settings were recorded: what its runner used then
        self.assertEqual(elo.settings_of("chess-test", {"runner": "chess-test"}),
                         {"tool": "cutechess", "tc": tc, "timemargin_ms": 0})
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


def proc_stat(**cpus):
    """A /proc/stat snapshot: cpu<N>=(user, nice, system, idle, iowait, irq, softirq, steal) jiffies, plus the
    aggregate line the parser must not count."""
    lines = ["cpu  999999 0 999999 999999 0 0 0 0 0 0"]
    for name, f in cpus.items():
        lines.append(name + " " + " ".join(str(v) for v in f) + " 0 0")
    return "\n".join(lines + ["intr 1 2 3", "ctxt 4"]) + "\n"


class EfficiencyGate(unittest.TestCase):
    """`check --cores efficiency`: measure on the E-cores, wait on and sample only their load."""

    def setUp(self):
        sysconf = mock.patch.object(bench.os, "sysconf", return_value=100)  # 100 jiffies per second: 10 ms each
        sysconf.start()
        self.addCleanup(sysconf.stop)

    def test_busy_time_counts_only_the_asked_cpus_and_only_busy_fields(self):
        text = proc_stat(cpu0=(500, 0, 500, 0, 0, 0, 0, 0), cpu15=(500, 0, 500, 0, 0, 0, 0, 0),
                         cpu16=(10, 20, 30, 4000, 5000, 1, 2, 3), cpu17=(1, 0, 0, 7, 8, 0, 0, 0),
                         cpu18=(0,) * 8, cpu19=(0,) * 8)
        # cpu16: user+nice+system+irq+softirq+steal = 66 jiffies (idle and iowait are not busy); cpu17: 1.
        self.assertEqual(bench.proc_stat_cpus_busy_ms([16, 17], text), 670.0)
        self.assertEqual(bench.proc_stat_cpus_busy_ms([16, 17, 18, 19], text), 670.0)
        self.assertEqual(bench.proc_stat_cpus_busy_ms([0], text), 10000.0)

    def test_a_missing_cpu_is_an_error_not_a_quiet_machine(self):
        with self.assertRaisesRegex(ValueError, "cpu19"):
            bench.proc_stat_cpus_busy_ms([18, 19], proc_stat(cpu18=(1,) * 8))

    def test_busy_over_a_window_from_two_snapshots(self):
        t = [100.0]
        snaps = iter([
            proc_stat(cpu0=(0,) * 8, cpu16=(1000, 0, 0, 5000, 0, 0, 0, 0), cpu17=(0, 0, 0, 5000, 0, 0, 0, 0)),
            # 5 s later: cpu16 busy 3.0 s, cpu17 busy 0.5 s (idle grows too); the P-core 0 ran flat out
            # (an SPRT) and must not count.
            proc_stat(cpu0=(500,) * 8, cpu16=(1300, 0, 0, 5200, 0, 0, 0, 0), cpu17=(50, 0, 0, 5450, 0, 0, 0, 0)),
        ])
        busy = lambda cpus: bench.proc_stat_cpus_busy_ms(cpus, next(snaps))  # noqa: E731
        sleep = lambda s: t.__setitem__(0, t[0] + s)  # noqa: E731
        got = bench.read_cpus_busy([16, 17], 5.0, busy_ms=busy, sleep=sleep, clock=lambda: t[0])
        self.assertAlmostEqual(got, 0.7)  # (3.0 + 0.5) busy CPU-seconds in 5 s

    def test_quiet_wait_ignores_the_load_average_and_a_busy_p_core_set(self):
        t = [0.0]
        windows = iter([1.4, 0.3])  # E-core busy: a stray build, then quiet
        out = io.StringIO()
        with mock.patch.object(bench.os, "getloadavg", side_effect=AssertionError("global load used")), \
                contextlib.redirect_stdout(out):
            got = bench.wait_for_quiet(1.0, 600, read_load=lambda: next(windows), sleep=lambda s: t.__setitem__(0, t[0] + s),
                                       clock=lambda: t[0], label="E-core busy (CPUs 16-19)")
        self.assertEqual(got, 0.3)
        self.assertIn("waiting for a quiet machine: E-core busy (CPUs 16-19) 1.40, need < 1.0", out.getvalue())

    def test_monitor_flags_a_stray_build_on_the_e_cores_but_not_our_engines_or_an_sprt(self):
        def run(stray):
            t, own, busy = [0.0], [0.0], [0.0]
            m = bench.LoadMonitor(lambda: own[0], busy_ms=lambda: busy[0], clock=lambda: t[0], count_self=False)
            m.sample()
            for _ in range(3):  # 5 s windows: 4 of our engines on the E-cores, plus `stray` CPUs of someone else
                t[0] += 5
                own[0] += 4 * 5000
                busy[0] += (4 + stray) * 5000  # the SPRT's 16 P-core CPUs are not in this figure at all
                m.sample()
            return bench.load_report(m.summary(), bench.CONFIG["noisy_load"])[1]
        self.assertFalse(run(stray=0.0))
        self.assertFalse(run(stray=1.5))
        self.assertTrue(run(stray=2.5))

    def test_each_draw_puts_base_and_candidate_on_different_cores_and_uses_both_orders(self):
        rng = bench.random.Random(7)
        draws = [bench.draw_cpus(rng) for _ in range(200)]
        self.assertTrue(all(sorted(d) == [0, 1] for d in draws))
        self.assertEqual({d for d in draws}, {(0, 1), (1, 0)})

    def test_the_default_draw_is_the_old_single_randrange(self):
        a, b = bench.random.Random(3), bench.random.Random(3)
        for _ in range(50):
            slot_a = a.randrange(2)
            self.assertEqual(bench.draw_cpus(b), (slot_a, 1 - slot_a))

    def test_slots_must_be_distinct_pairs_and_the_config_is_valid(self):
        self.assertEqual(bench.efficiency_cores([[16, 17], [18, 19]]), [[16, 17], [18, 19]])
        for bad in ([], [[16]], [[16, 16]], [[16, 17], [17, 18]], [[16, 17, 18]]):
            with self.assertRaises(SystemExit):
                bench.efficiency_cores(bad)
        eff = {c for slot in bench.efficiency_cores(bench.CONFIG["check_cores_efficiency"]) for c in slot}
        perf = {c for slot in bench.CONFIG["check_cores"] for c in slot}
        self.assertEqual(eff, {16, 17, 18, 19})
        self.assertFalse(eff & perf)

    def test_cores_flag_parses_pairs_or_the_word(self):
        self.assertEqual(bench.parse_cores("efficiency"), "efficiency")
        self.assertEqual(bench.parse_cores("0+1,2+3"), [[0, 1], [2, 3]])

    def test_a_stored_pass_is_reused_only_by_the_same_mode(self):
        def row(cores=None, **kw):
            r = {"cand_srchash": "c", "base_srchash": "b", "tol_pct": 1.0, "verdict": "PASS", "est_pct": 0.1,
                 "cand": "x" * 40, **kw}
            if cores:
                r["cores"] = cores
            return r
        pcore, eff = row(), row("efficiency")
        self.assertIs(bench.check_reuse([pcore], "c", "b", 1.0, None), pcore)
        self.assertIsNone(bench.check_reuse([pcore], "c", "b", 1.0, "efficiency"))
        self.assertIs(bench.check_reuse([eff], "c", "b", 1.0, "efficiency"), eff)
        self.assertIsNone(bench.check_reuse([eff], "c", "b", 1.0, None))
        self.assertIs(bench.check_reuse([eff, pcore], "c", "b", 1.0, None), pcore)
        # The old conditions still hold: tolerance, source pair, PASS, not noisy.
        self.assertIsNone(bench.check_reuse([row(noisy=True)], "c", "b", 1.0, None))
        self.assertIsNone(bench.check_reuse([row(verdict="REGRESS")], "c", "b", 1.0, None))
        self.assertIsNone(bench.check_reuse([pcore], "c", "b", 2.0, None))
        self.assertIsNone(bench.check_reuse([pcore], "c", "other", 1.0, None))

    def run_check(self, cores, **over):
        """cmd_check end to end with fake engines (no build, no timing): what it waited on, which CPUs ran
        which side per position, and the note it would record."""
        log, waits, notes = [], [], []

        class FakeEngine:
            def __init__(self, path, cpu):
                self.name, self.cpu, self.t = Path(path).name, cpu, 0.0

            def handshake(self):
                return True

            def search(self, *a):
                return {"nodes": 1}

            def prepare(self, fen):
                return True

            def go(self, go):
                log.append((self.name, self.cpu))

            def finish(self, cap):
                return {"nodes": 1000, "wall_ms": 5.0}

            def cpu_ms(self):
                self.t += 10.0
                return self.t

            def close(self):
                pass

        prep = {"HEAD": {"rev": "HEAD", "commit": "c" * 40, "short": "ccccccc", "srchash": "cand", "dir": None},
                "base": {"rev": "base", "commit": "b" * 40, "short": "bbbbbbb", "srchash": "base", "dir": None}}
        args = Namespace(rev="HEAD", base="base", tolerance=None, cores=cores, min_rounds=None, max_rounds=None,
                         no_record=False, hook=False, max_load=None, noisy_load=None, no_wait=False, wait_timeout=None)
        for k, v in over.items():
            setattr(args, k, v)
        patches = [
            mock.patch.object(bench, "native_prepare", side_effect=lambda rev: prep[rev]),
            mock.patch.object(bench, "check_lock"),
            mock.patch.object(bench, "wait_for_quiet", side_effect=lambda *a, **k: waits.append((a, k)) or 0.0),
            mock.patch.object(bench, "rust_env", return_value=({}, "rustc 1.99.1")),
            mock.patch.object(bench, "native_build_sides", return_value=Path("/nonexistent")),
            mock.patch.object(bench, "load_suite", return_value=[("fen", 3)] * 6),
            mock.patch.object(bench, "Engine", FakeEngine),
            mock.patch.object(bench, "write_note", side_effect=lambda c, r: notes.append(r)),
            mock.patch.object(bench, "previous_check", return_value=None),
            mock.patch.object(bench, "proc_stat_cpus_busy_ms", return_value=0.0),
            mock.patch.dict(bench.os.environ, {}, clear=False),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        bench.os.environ.pop("LEMONATE_BENCH_NO_WAIT", None)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = bench.cmd_check(args)
        return rc, log, waits, notes, out.getvalue()

    def positions(self, log, slots):
        """The (base cpu, candidate cpu) of each position, per slot: a slot's two `go`s are consecutive."""
        per_slot = {tuple(s): [] for s in slots}
        for name, cpu in log:
            per_slot[next(tuple(s) for s in slots if cpu in s)].append((name, cpu))
        out = []
        for s, evs in per_slot.items():
            self.assertEqual(len(evs) % 2, 0)
            for (n1, c1), (n2, c2) in zip(evs[::2], evs[1::2]):
                self.assertEqual({n1, n2}, {"base", "cand"})
                out.append((s, {n1: c1, n2: c2}))
        return out

    def test_efficiency_check_runs_base_and_candidate_on_distinct_e_cores_and_records_the_mode(self):
        rc, log, waits, notes, out = self.run_check(bench.EFFICIENCY)
        self.assertEqual(rc, 0)
        slots = bench.CONFIG["check_cores_efficiency"]
        pos = self.positions(log, slots)
        self.assertTrue(pos)
        for slot, side in pos:
            self.assertNotEqual(side["base"], side["cand"])
            self.assertEqual(sorted(side.values()), sorted(slot))
        for slot in slots:  # random: over the run each side sat on both cores of every slot
            self.assertEqual({s["base"] for sl, s in pos if list(sl) == slot}, set(slot))
        self.assertEqual({cpu for _, cpu in log}, {16, 17, 18, 19})
        # The wait is on the E-core busy figure, not the load average.
        (wa, wk), = waits
        self.assertEqual(wa[:2], (bench.CONFIG["quiet_load"], bench.CONFIG["quiet_wait_s"]))
        self.assertIn("E-core", wk["label"])
        self.assertIn("read_load", wk)
        (row,) = notes
        self.assertEqual(row["cores"], "efficiency")
        self.assertEqual(row["env"]["pinned_cpu"], slots)
        self.assertEqual(row["pairs"], 16)  # 8 rounds of 2 pairs: as many pairs as the P-core gate's 2 x 8
        self.assertIn("measuring on the E-cores", out)

    def test_default_check_is_unchanged(self):
        rc, log, waits, notes, out = self.run_check(None)
        self.assertEqual(rc, 0)
        self.assertEqual(waits, [((bench.CONFIG["quiet_load"], bench.CONFIG["quiet_wait_s"]), {})])  # the load average
        (row,) = notes
        self.assertNotIn("cores", row)  # no new field: the P-core note is exactly what it was
        self.assertEqual(row["env"]["pinned_cpu"], bench.CONFIG["check_cores"])
        self.assertEqual(row["pairs"], 16)  # 2 rounds of 8 pairs
        self.assertEqual({cpu for _, cpu in log}, set(range(16)))
        self.assertIn("measuring on 8 cores (0+1 2+3 4+5 6+7 8+9 10+11 12+13 14+15, load ", out)
        self.assertIn("2-6 rounds of 8 pairs, depth 12", out)
        for slot, side in self.positions(log, bench.CONFIG["check_cores"]):
            self.assertEqual(sorted(side.values()), sorted(slot))

    def test_default_wait_text_is_unchanged(self):
        out = io.StringIO()
        loads = iter([3.0, 0.9])
        with contextlib.redirect_stdout(out):
            bench.wait_for_quiet(1.0, 600, read_load=lambda: next(loads), sleep=lambda s: None, clock=iter([0, 0, 15, 15, 15]).__next__)
        self.assertEqual(out.getvalue(), "waiting for a quiet machine: 1-min load 3.00, need < 1.0 (up to 600s; --no-wait or "
                         "LEMONATE_BENCH_NO_WAIT=1 to skip)\n  load 0.90 after 15s\nquiet enough, starting\n")


FAKE_UCI = r"""#!{python}
import sys, time
MODE = {mode!r}
fen = "startpos"
for line in sys.stdin:
    t = line.split()
    if not t:
        continue
    if t[0] == "uci":
        print("uciok", flush=True)
    elif t[0] == "isready":
        print("readyok", flush=True)
    elif t[0] == "position":
        fen = " ".join(t[2:])
        if MODE == "badfen" and "bad" in fen:
            print("info string error: invalid FEN 'bad', position unchanged", flush=True)
    elif t[0] == "go":
        depth = int(t[2]) if t[1] == "depth" else 1
        if MODE == "ok":
            for d in range(1, depth + 1):
                print(f"info depth {{d}} score cp 10 nodes {{d * 100}} pv e2e4", flush=True)
        elif MODE == "early":   # an early bestmove: depth 3 of the depth asked for
            print("info depth 3 score cp 10 nodes 300 pv e2e4", flush=True)
        elif MODE == "mate":
            print("info depth 3 score mate 2 nodes 300 pv e2e4", flush=True)
        elif MODE == "book":
            print("info string book move", flush=True)
        elif MODE == "slow":
            time.sleep(1.0)
            print(f"info depth {{depth}} score cp 10 nodes 500 pv e2e4", flush=True)
        print("bestmove e2e4", flush=True)
    elif t[0] == "quit":
        break
"""


class EngineValidation(unittest.TestCase):
    """The speed runs only count complete searches, and a rejected FEN is an error, not a silent no-op."""

    def engine(self, mode):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        path = Path(d.name) / "engine"
        path.write_text(FAKE_UCI.format(python=sys.executable, mode=mode))
        path.chmod(0o755)
        e = bench.Engine(path, 0)
        self.addCleanup(e.close)
        self.assertTrue(e.handshake())
        return e

    def test_a_complete_search_counts(self):
        e = self.engine("ok")
        r = e.search("startpos", "go depth 12", 5)
        self.assertEqual((r["depth"], r["nodes"], r["bestmove"]), (12, 1200, "e2e4"))
        self.assertIsNone(e.error)

    def test_an_early_bestmove_at_depth_3_is_not_a_depth_12_time(self):
        e = self.engine("early")
        self.assertIsNone(e.search("startpos", "go depth 12", 5))
        self.assertIn("depth 3", e.error)
        times, nodes, moves, dnf = bench.depth_pass(e, [("startpos", 12)] * 3, 5)
        self.assertEqual((dnf, moves), (1, ["dnf"]))  # the pass stops there and is not a measurement

    def test_a_forced_mate_may_end_a_search_early(self):
        e = self.engine("mate")
        self.assertEqual(e.search("startpos", "go depth 12", 5)["depth"], 3)

    def test_a_search_with_no_nodes_does_not_count(self):
        e = self.engine("book")
        self.assertIsNone(e.search("startpos", "go movetime 100", 5))
        self.assertIn("no nodes", e.error)

    def test_a_rejected_fen_is_reported_by_prepare_and_search(self):
        e = self.engine("badfen")
        self.assertTrue(e.prepare("startpos"))
        self.assertFalse(e.prepare("bad fen"))
        self.assertIn("invalid FEN", e.error)
        self.assertIsNone(e.search("bad fen", "go depth 4", 5))
        self.assertIn("invalid FEN", e.error)
        self.assertTrue(e.prepare("startpos"))  # a later good position clears it
        self.assertIsNone(e.error)

    def test_finish_counts_its_cap_from_the_go_not_from_the_call(self):
        # B of a pair is read after A: 0.8 s have gone by when finish() is called with a 0.9 s cap, and the
        # answer (at 1.0 s) is too late. A fresh timeout from the call would have waited for it.
        e = self.engine("slow")
        self.assertTrue(e.prepare("startpos"))
        e.go("go depth 4")
        time.sleep(0.8)
        self.assertIsNone(e.finish(0.9))
        self.assertIn("no bestmove within", e.error)

    def test_finish_validates_depth_too(self):
        e = self.engine("early")
        self.assertTrue(e.prepare("startpos"))
        e.go("go depth 12")
        self.assertIsNone(e.finish(5))
        self.assertIn("depth 3", e.error)
        e.go("go nodes 300")  # node-limited (STS) searches are not held to a depth
        self.assertIsNotNone(e.finish(5))


class HookReuse(unittest.TestCase):
    def row(self, verdict="PASS", measured=100, **kw):
        return {"cand_srchash": "c", "base_srchash": "b", "tol_pct": 1.0, "verdict": verdict, "est_pct": 0.1,
                "cand": "x" * 40, "measured": measured, "cfg": "suite1", "env": {"pinned_cpu": [[0, 1]]}, **kw}

    def reuse(self, rows, **kw):
        args = dict(cfg="suite1", pinned=[[0, 1]])
        args.update(kw)
        return bench.check_reuse(rows, "c", "b", 1.0, None, **args)

    def test_a_newer_regress_beats_an_older_pass(self):
        old, new = self.row(measured=100), self.row("REGRESS", measured=200, est_pct=3.0)
        self.assertIsNone(self.reuse([old, new]))
        self.assertIsNone(self.reuse([new, old]))  # whatever order the notes were read in
        self.assertIs(self.reuse([self.row("REGRESS", measured=50, est_pct=3.0), old]), old)
        newer_pass = self.row(measured=300)
        self.assertIs(self.reuse([old, new, newer_pass]), newer_pass)

    def test_a_newer_noisy_run_is_not_an_older_clean_one(self):
        self.assertIsNone(self.reuse([self.row(measured=100), self.row(measured=200, noisy=True)]))

    def test_another_suite_or_flags_or_cpus_is_not_comparable(self):
        self.assertIsNone(self.reuse([self.row()], cfg="suite2"))
        self.assertIsNone(self.reuse([self.row(cfg=None)]))  # no cfg recorded: cannot tell
        self.assertIsNone(self.reuse([self.row()], pinned=[[2, 3]]))
        # an incomparable newer REGRESS does not hide a comparable PASS
        ok = self.row()
        self.assertIs(self.reuse([ok, self.row("REGRESS", measured=999, cfg="suite2")]), ok)


if __name__ == "__main__":
    unittest.main()
