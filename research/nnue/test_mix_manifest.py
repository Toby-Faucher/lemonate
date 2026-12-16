"""Unit tests for research/nnue/mix_manifest.py (synthetic chunk files, no data)."""
import json
import os
import tempfile
import unittest
from pathlib import Path

import mix_manifest as mm


def make(root, rel, sizes, shard=False):
    d = Path(root) / rel
    d.mkdir(parents=True, exist_ok=True)
    for i, n in enumerate(sizes):
        name = f"shard-{i:04d}.bin" if shard else f"chunk-{i:06d}.bin"
        (d / name).write_bytes(b"\0" * (n * mm.RECORD))
    return d


class Plan(unittest.TestCase):
    def test_keeps_the_target_within_one_chunk_per_source(self):
        old = {"a": [(f"a{i}", 100) for i in range(50)], "b": [(f"b{i}", 200) for i in range(20)]}
        for keep in (0, 1000, 4000, 9000):
            kept = mm.plan(old, keep, 7)
            got = sum(r for fs in kept.values() for _f, r in fs)
            self.assertGreaterEqual(got, keep)
            self.assertLess(got - keep, 100 + 200)

    def test_each_source_keeps_its_share(self):
        old = {"a": [(f"a{i}", 100) for i in range(60)], "b": [(f"b{i}", 100) for i in range(20)]}
        kept = mm.plan(old, 4000, 1)
        ra = sum(r for _f, r in kept["a"])
        rb = sum(r for _f, r in kept["b"])
        self.assertAlmostEqual(ra / (ra + rb), 0.75, delta=0.05)

    def test_seeded_and_different_for_another_seed(self):
        old = {"a": [(f"a{i}", 100) for i in range(60)]}
        self.assertEqual(mm.plan(old, 2000, 3), mm.plan(old, 2000, 3))
        self.assertNotEqual(mm.plan(old, 2000, 3), mm.plan(old, 2000, 4))

    def test_too_many_rows_is_an_error(self):
        with self.assertRaises(ValueError):
            mm.plan({"a": [("a0", 10)]}, 11, 0)


class Build(unittest.TestCase):
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as t:
            make(t, "old1", [100] * 10)
            make(t, "old2", [100] * 10)
            make(t, "mixb-v2", [100] * 4)
            make(t, "lichess/data", [50] * 4, shard=True)
            recipe = Path(t) / "r.json"
            recipe.write_text(json.dumps({"data": {"total_records": 2000 + 400 + 100, "dirs": [
                {"path": "old1", "records": 1000}, {"path": "old2", "records": 1000},
                {"path": "mixb-v2", "records": 400}, {"path": "mixc-lichess", "records": 100}]}}))
            mm.main([str(recipe), "--name", "t", "--shards", "2", "--data-root", t, "--lichess-dir", "lichess/data"])
            man = json.loads((Path(t) / "mixm-t.manifest.json").read_text())
            self.assertEqual(man["lichess_rows"], 100)
            self.assertEqual(man["v2_rows"], 400)
            self.assertEqual(man["older_rows_kept"], 2000)
            self.assertEqual(man["total"], 2500)
            links = list((Path(t) / "mixm-t-old").iterdir())
            self.assertEqual(len(links), 20)
            self.assertTrue(all(os.path.islink(p) for p in links))
            # fewer Lichess rows than the recipe has: more older rows are not added, the older rows shrink as asked
            mm.main([str(recipe), "--name", "u", "--shards", "4", "--data-root", t, "--lichess-dir", "lichess/data"])
            man = json.loads((Path(t) / "mixm-u.manifest.json").read_text())
            self.assertEqual(man["lichess_rows"], 200)
            self.assertLessEqual(man["older_rows_kept"], 1900 + 100)
            self.assertGreaterEqual(man["older_rows_kept"], 1900)


if __name__ == "__main__":
    unittest.main()
