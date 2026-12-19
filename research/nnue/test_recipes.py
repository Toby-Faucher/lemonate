#!/usr/bin/env python3
"""Checks the net recipes in research/nnue/nets/ and train.sh. No data or trainer needed."""
import glob
import json
import os
import subprocess
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.join(HERE, "train.sh")
RECIPES = sorted(glob.glob(os.path.join(HERE, "nets", "*.json")))
DATA = "/data"

# What bin/train-net8.sh and bin/train-net9.sh on bawn pass to the trainer (dry run, 2026-12-14), data paths
# relative to ~/data/lemonate-nnue. train.sh must reproduce them exactly.
NET8_DATA = ["batch7", "pool7/node1/data", "pool7/node3/data", "pool7/proxmox/data", "batch8", "batch8p", "pool8/proxmox/data"]
NET9_DATA = ["batch7", "pool7/node1/data", "pool7/node3/data", "pool7/proxmox/data", "net8-set/e", "net8-set/p", "net8-set/x"]


def expected(dirs, out, threads):
    args = []
    for d in dirs:
        args += ["--data", f"{DATA}/{d}"]
    return args + ["--out", out, "--epochs", "25", "--threads", str(threads)]


def load(name):
    with open(os.path.join(HERE, "nets", name + ".json")) as fh:
        return json.load(fh)


def run(*argv, env=None):
    e = dict(os.environ, LEMONATE_DATA=DATA)
    e.update(env or {})
    return subprocess.run(["bash", TRAIN, *argv], capture_output=True, text=True, env=e)


class Recipes(unittest.TestCase):
    def test_there_are_recipes(self):
        names = [os.path.basename(p) for p in RECIPES]
        for want in ("net8.json", "net9.json"):
            self.assertIn(want, names)

    def test_each_recipe_is_consistent(self):
        for path in RECIPES:
            with self.subTest(path=os.path.basename(path)):
                with open(path) as fh:
                    r = json.load(fh)
                self.assertEqual(r["schema"], 1)
                self.assertEqual(r["net"] + ".json", os.path.basename(path))
                for key in ("architecture", "sprt", "data", "trainer", "run", "result"):
                    self.assertIn(key, r)
                self.assertTrue(r["sprt"]["id"])
                dirs = r["data"]["dirs"]
                self.assertTrue(dirs)
                if r["data"].get("warning"):
                    continue  # the dirs changed after that run; their sum is not the total
                self.assertEqual(sum(d["records"] for d in dirs), r["data"]["total_records"])

    def test_net8_and_net9_have_the_same_positions(self):
        a = load("net8")
        b = load("net9")
        self.assertEqual(a["data"]["total_records"], 120944067)
        self.assertEqual(b["data"]["total_records"], 120944067)
        self.assertEqual(a["data"]["manifests"], b["data"]["manifests"])

    def test_net10_plan_is_net9_with_v3_inputs(self):
        plan = load("net10-plan")
        self.assertTrue(plan["draft"])
        self.assertEqual(plan["data"], load("net9")["data"])
        self.assertEqual(plan["trainer"]["args"], ["--epochs", "25", "--arch", "v3"])
        self.assertEqual(plan["plan"]["net10b"]["args_extra"], ["--king-buckets", "4"])
        p = run(os.path.join(HERE, "nets", "net10-plan.json"), "--args", "--out", "/o/n.nnue", "--", "--king-buckets", "4")
        self.assertEqual((p.returncode, p.stderr), (0, ""))
        self.assertEqual(p.stdout.splitlines(), expected(NET9_DATA, "/o/n.nnue", 16)[:-4]
                         + ["--epochs", "25", "--arch", "v3", "--threads", "16", "--king-buckets", "4"])

    def test_net10a_is_net9_with_v3_inputs(self):
        a = load("net10a")
        self.assertEqual(a["data"], load("net9")["data"])
        self.assertEqual(a["trainer"]["args"], ["--epochs", "25", "--arch", "v3"])
        self.assertEqual(a["sprt"]["id"], "0125-nnue-net10a")
        p = run(os.path.join(HERE, "nets", "net10a.json"), "--args", "--out", "/o/n.nnue")
        self.assertEqual((p.returncode, p.stderr), (0, ""))
        self.assertEqual(p.stdout.splitlines(), expected(NET9_DATA, "/o/n.nnue", 16)[:-4]
                         + ["--epochs", "25", "--arch", "v3", "--threads", "16"])

    def test_net10d_is_net10a_with_a_wider_first_layer(self):
        d = load("net10d")
        self.assertEqual(d["data"], load("net9")["data"])
        self.assertEqual(d["trainer"]["args"], ["--epochs", "25", "--arch", "v3"])
        self.assertEqual(d["sprt"]["id"], "0132-nnue-net10d-h384")
        p = run(os.path.join(HERE, "nets", "net10d.json"), "--args", "--out", "/o/n.nnue")
        self.assertEqual((p.returncode, p.stderr), (0, ""))
        self.assertEqual(p.stdout.splitlines(), expected(NET9_DATA, "/o/n.nnue", 16)[:-4]
                         + ["--epochs", "25", "--arch", "v3", "--threads", "16"])

    def test_net10e_is_net10d_with_a_wider_first_layer(self):
        e = load("net10e")
        self.assertEqual(e["data"], load("net9")["data"])
        self.assertEqual(e["trainer"]["args"], ["--epochs", "25", "--arch", "v3"])
        self.assertEqual(e["sprt"]["id"], "0133-nnue-net10e-h512")
        p = run(os.path.join(HERE, "nets", "net10e.json"), "--args", "--out", "/o/n.nnue")
        self.assertEqual((p.returncode, p.stderr), (0, ""))
        self.assertEqual(p.stdout.splitlines(), expected(NET9_DATA, "/o/n.nnue", 16)[:-4]
                         + ["--epochs", "25", "--arch", "v3", "--threads", "16"])

    def test_net11a2_is_net10e_with_more_data(self):
        a = load("net11a2")
        old = load("net9")["data"]
        self.assertEqual(a["data"]["dirs"][:len(old["dirs"])], old["dirs"])
        self.assertEqual(a["data"]["total_records"], 120944067 + 70074203)
        self.assertEqual(sum(d["records"] for d in a["data"]["dirs"]), a["data"]["total_records"])
        self.assertEqual(a["trainer"]["args"], ["--epochs", "16", "--arch", "v3"])
        self.assertEqual(a["sprt"]["id"], "0137-net11a2-mix")
        p = run(os.path.join(HERE, "nets", "net11a2.json"), "--args", "--out", "/o/n.nnue")
        self.assertEqual((p.returncode, p.stderr), (0, ""))
        lines = p.stdout.splitlines()
        self.assertEqual(lines.count("--data"), len(a["data"]["dirs"]))
        self.assertEqual(lines[-8:], ["--out", "/o/n.nnue", "--epochs", "16", "--arch", "v3", "--threads", "16"][-8:])

    def test_net11b_is_net11a2_with_all_v2_data(self):
        b = load("net11b")
        old = load("net9")["data"]
        self.assertEqual(b["data"]["dirs"][:len(old["dirs"])], old["dirs"])
        self.assertEqual(b["data"]["total_records"], 120944067 + 177574552)
        self.assertEqual(sum(d["records"] for d in b["data"]["dirs"]), b["data"]["total_records"])
        self.assertEqual(b["trainer"]["args"], ["--epochs", "12", "--arch", "v3"])
        self.assertEqual(b["sprt"]["id"], "0139-net11b-all-v2")
        p = run(os.path.join(HERE, "nets", "net11b.json"), "--args", "--out", "/o/n.nnue")
        self.assertEqual((p.returncode, p.stderr), (0, ""))
        lines = p.stdout.splitlines()
        self.assertEqual(lines.count("--data"), len(b["data"]["dirs"]))
        self.assertEqual(lines[-8:], ["--out", "/o/n.nnue", "--epochs", "12", "--arch", "v3", "--threads", "16"][-8:])

    def test_net11c_is_net11b_plus_lichess_shards(self):
        c = load("net11c")
        b = load("net11b")
        self.assertEqual(c["data"]["dirs"][:len(b["data"]["dirs"])], b["data"]["dirs"])
        self.assertEqual(c["data"]["dirs"][-1]["path"], "mixc-lichess")
        self.assertEqual(c["data"]["total_records"], b["data"]["total_records"] + 32077107)
        self.assertEqual(sum(d["records"] for d in c["data"]["dirs"]), c["data"]["total_records"])
        self.assertEqual(c["trainer"]["args"], ["--epochs", "12", "--arch", "v3"])
        self.assertEqual(c["sprt"]["id"], "0141-net11c-lichess-bawn")
        p = run(os.path.join(HERE, "nets", "net11c.json"), "--args", "--out", "/o/n.nnue")
        self.assertEqual((p.returncode, p.stderr), (0, ""))
        lines = p.stdout.splitlines()
        self.assertEqual(lines.count("--data"), len(c["data"]["dirs"]))

    def test_net11d_adds_newer_v2_and_a_bigger_lichess_share(self):
        d = load("net11d")
        c = load("net11c")
        keep = [x for x in c["data"]["dirs"] if x["path"] != "mixc-lichess"]
        self.assertEqual(d["data"]["dirs"][:len(keep)], keep)
        self.assertEqual(d["data"]["dirs"][-1]["path"], "mixd-lichess")
        self.assertEqual(d["data"]["total_records"], 413129857)
        self.assertEqual(sum(x["records"] for x in d["data"]["dirs"]), d["data"]["total_records"])
        self.assertEqual(d["trainer"]["args"], ["--epochs", "10", "--arch", "v3"])
        self.assertEqual(d["sprt"]["id"], "0144-net11d-all-data-lichess17")
        p = run(os.path.join(HERE, "nets", "net11d.json"), "--args", "--out", "/o/n.nnue")
        self.assertEqual((p.returncode, p.stderr), (0, ""))
        self.assertEqual(p.stdout.splitlines().count("--data"), len(d["data"]["dirs"]))

    def test_net12_relabels_stockfish_rows_in_place_of_their_originals(self):
        n = load("net12")
        dirs = {d["path"]: d for d in n["data"]["dirs"]}
        self.assertEqual(n["data"]["dirs"][-1]["path"], "mixr-relabel")
        self.assertEqual(dirs["mixr-relabel"]["records"], 50715481)
        self.assertEqual(dirs["mixe-lichess"]["records"], 72167778)
        self.assertEqual(n["data"]["total_records"], 469752096)
        self.assertEqual(sum(x["records"] for x in n["data"]["dirs"]), n["data"]["total_records"])
        # every v2 directory is the thinned copy; none of net 11d's own v2 directories is still listed
        self.assertFalse([p for p in dirs if p.startswith(("mixb-", "mixd-"))])
        self.assertEqual(sum(1 for p in dirs if p.startswith("mixr-v2/")), 14)
        self.assertEqual(n["trainer"]["args"], ["--epochs", "10", "--arch", "v3"])
        self.assertEqual(n["sprt"]["id"], "0151-net12-stockfish-relabel")
        p = run(os.path.join(HERE, "nets", "net12.json"), "--args", "--out", "/o/n.nnue")
        self.assertEqual((p.returncode, p.stderr), (0, ""))
        self.assertEqual(p.stdout.splitlines().count("--data"), len(n["data"]["dirs"]))

    def test_net13_is_net12_with_more_relabelled_positions(self):
        n = load("net13")
        m = load("net12")
        dirs = {d["path"]: d for d in n["data"]["dirs"]}
        self.assertEqual(n["data"]["dirs"][-1]["path"], "mixr13-relabel")
        self.assertEqual(dirs["mixr13-relabel"]["records"], 79917509)
        self.assertGreater(dirs["mixr13-relabel"]["records"], m["data"]["dirs"][-1]["records"])
        self.assertEqual(dirs["mixe-lichess"]["records"], 72167778)
        self.assertEqual(n["data"]["total_records"], 468630325)
        self.assertEqual(sum(x["records"] for x in n["data"]["dirs"]), n["data"]["total_records"])
        self.assertEqual(sum(1 for p in dirs if p.startswith("mixr13-v2/")), 14)
        self.assertEqual(n["trainer"]["args"], ["--epochs", "10", "--arch", "v3"])
        self.assertEqual(n["sprt"]["id"], "0153-net13-more-relabelled")
        p = run(os.path.join(HERE, "nets", "net13.json"), "--args", "--out", "/o/n.nnue")
        self.assertEqual((p.returncode, p.stderr), (0, ""))
        self.assertEqual(p.stdout.splitlines().count("--data"), len(n["data"]["dirs"]))

    def test_net14h_is_net13_with_the_v4_architecture(self):
        h = load("net14h")
        n = load("net13")
        self.assertEqual(h["data"], n["data"])
        self.assertEqual(h["data"]["total_records"], 468630325)
        self.assertEqual(h["trainer"]["args"], ["--epochs", "10", "--arch", "v4"])
        self.assertIn("v4", h["architecture"])
        self.assertEqual(h["sprt"]["id"], "0314-external-ab-net13-net14h")
        p = run(os.path.join(HERE, "nets", "net14h.json"), "--args", "--out", "/o/n.nnue")
        self.assertEqual((p.returncode, p.stderr), (0, ""))
        lines = p.stdout.splitlines()
        self.assertEqual(lines.count("--data"), len(h["data"]["dirs"]))
        self.assertEqual(lines[lines.index("--arch") + 1], "v4")

    def test_net14v768_is_net14h_at_width_768(self):
        w = load("net14v768")
        h = load("net14h")
        self.assertEqual(w["data"], h["data"])
        self.assertEqual(w["trainer"]["args"], h["trainer"]["args"])
        self.assertIn("768 -> 768", w["architecture"])
        self.assertEqual(w["sprt"]["id"], "0315-external-ab-net14h-net14v768")
        p = run(os.path.join(HERE, "nets", "net14v768.json"), "--args", "--out", "/o/n.nnue")
        self.assertEqual((p.returncode, p.stderr), (0, ""))
        lines = p.stdout.splitlines()
        self.assertEqual(lines.count("--data"), len(w["data"]["dirs"]))
        self.assertEqual(lines[lines.index("--arch") + 1], "v4")

    def test_net14v768sf_is_net14v768_plus_remapped_stockfish_data(self):
        s = load("net14v768sf")
        w = load("net14v768")
        self.assertEqual(s["data"]["dirs"][:-1], w["data"]["dirs"])
        sf = s["data"]["dirs"][-1]
        self.assertEqual((sf["path"], sf["files"], sf["records"]), ("sfmap768", 16, 146713467))
        self.assertEqual(s["data"]["total_records"], w["data"]["total_records"] + 146713467)
        self.assertEqual(s["trainer"]["args"], w["trainer"]["args"])
        self.assertEqual(s["sprt"]["id"], "0333-external-ab-net14v768-net14v768sf")
        p = run(os.path.join(HERE, "nets", "net14v768sf.json"), "--args", "--out", "/o/n.nnue")
        self.assertEqual((p.returncode, p.stderr), (0, ""))
        lines = p.stdout.splitlines()
        self.assertEqual(lines.count("--data"), len(s["data"]["dirs"]))
        self.assertIn("/data/sfmap768", lines)

    def test_net14v768sf2_is_net14v768sf_plus_16_more_remapped_shards(self):
        s2 = load("net14v768sf2")
        s1 = load("net14v768sf")
        self.assertEqual(s2["data"]["dirs"][:-1], s1["data"]["dirs"])
        more = s2["data"]["dirs"][-1]
        self.assertEqual((more["path"], more["files"], more["records"]), ("sfmap768b", 16, 146728149))
        self.assertEqual(s2["data"]["total_records"], s1["data"]["total_records"] + 146728149)
        self.assertEqual(s2["trainer"]["args"], s1["trainer"]["args"])
        self.assertEqual(s2["sprt"]["id"], "0338-external-ab-net14v768sf-net14v768sf2")
        p = run(os.path.join(HERE, "nets", "net14v768sf2.json"), "--args", "--out", "/o/n.nnue")
        self.assertEqual((p.returncode, p.stderr), (0, ""))
        lines = p.stdout.splitlines()
        self.assertEqual(lines.count("--data"), len(s2["data"]["dirs"]))
        self.assertIn("/data/sfmap768b", lines)

    def test_fixed_val_scores(self):
        want = {"net8": (0.008493, 0.074509), "net9": (0.008220, 0.074301)}
        for name, (val, val_result) in want.items():
            r = load(name)
            f = r["result"]["fixed_val"]
            self.assertEqual((f["val"], f["val_result"]), (val, val_result))
            self.assertEqual(f["sha256"], "be6131a7397997d548bb9e130368625e9c8e680b57d0b4961afb8a67ab95f67e")


class TrainSh(unittest.TestCase):
    def test_net8_arguments_match_the_real_script(self):
        p = run(os.path.join(HERE, "nets", "net8.json"), "--args", "--out", "/o/net8.nnue", "--threads", "16")
        self.assertEqual((p.returncode, p.stderr), (0, ""))
        self.assertEqual(p.stdout.splitlines(), expected(NET8_DATA, "/o/net8.nnue", 16))

    def test_net9_arguments_match_the_real_script(self):
        p = run(os.path.join(HERE, "nets", "net9.json"), "--args", "--out", "/o/net9.nnue", "--threads", "16")
        self.assertEqual((p.returncode, p.stderr), (0, ""))
        self.assertEqual(p.stdout.splitlines(), expected(NET9_DATA, "/o/net9.nnue", 16))

    def test_print_wraps_taskset_and_nice(self):
        p = run(os.path.join(HERE, "nets", "net9.json"), "--trainer", "/t/nnue-trainer", "--", "--dedupe")
        self.assertEqual(p.returncode, 0)
        self.assertTrue(p.stdout.startswith("taskset -c 0-15 nice -n 5 /t/nnue-trainer --data /data/batch7 "), p.stdout[:120])
        self.assertTrue(p.stdout.rstrip().endswith("--threads 16 --dedupe"), p.stdout[-80:])

    def test_overrides(self):
        p = run(os.path.join(HERE, "nets", "net9.json"), "--cpus", "none", "--threads", "4", "--trainer", "/t/tr")
        self.assertTrue(p.stdout.startswith("nice -n 5 /t/tr --data "), p.stdout[:60])
        self.assertIn("--threads 4", p.stdout)

    def test_default_out_is_in_nets(self):
        p = run(os.path.join(HERE, "nets", "net8.json"), "--args")
        self.assertIn("/data/nets/net8.nnue", p.stdout.splitlines())

    def test_unknown_cpus_and_nice_are_left_out(self):
        p = run(os.path.join(HERE, "nets", "net7.json"), "--trainer", "/t/tr")
        self.assertTrue(p.stdout.startswith("/t/tr --data /data/batch6 "), p.stdout[:60])
        self.assertIn("--epochs 25 --threads 4", p.stdout)

    def test_missing_recipe_is_an_error(self):
        p = run("/no/such/recipe.json")
        self.assertEqual(p.returncode, 2)
        self.assertIn("no recipe file", p.stderr)

    def test_bad_threads_is_an_error(self):
        p = run(os.path.join(HERE, "nets", "net8.json"), "--threads", "many")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("not a number", p.stderr)

    def test_run_without_a_built_trainer_says_so(self):
        p = run(os.path.join(HERE, "nets", "net8.json"), "--run", "--trainer", "/no/such/trainer")
        self.assertEqual(p.returncode, 1)
        self.assertIn("is not built", p.stderr)


if __name__ == "__main__":
    unittest.main()
