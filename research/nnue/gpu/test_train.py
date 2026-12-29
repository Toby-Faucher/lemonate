#!/usr/bin/env python3
"""The GPU trainer against the CPU trainer and the engine. Needs torch, numpy, zstandard and
`cargo build --release --bins`; BIN_DIR names another directory of binaries.

    python3 research/nnue/gpu/test_train.py
"""
import contextlib
import io
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import shards  # noqa: E402
import train  # noqa: E402

ROOT = HERE.parents[2]
BIN = Path(os.environ.get("BIN_DIR", ROOT / "target/release"))
DATA = ROOT / "tests/data/trainer-tiny"
RUN = ["--data", str(DATA), "--seed", "3", "--validation", "0.05", "--arch", "v4"]


def tool(name, *args):
    done = subprocess.run([str(BIN / name), *map(str, args)], capture_output=True, text=True)
    if done.returncode:
        raise AssertionError(f"{name} failed:\n{done.stderr}")
    return done.stdout, done.stderr


class GpuTrainer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        tool("nnue-trainer", *RUN, "--stream", "--export-shards", cls.dir / "raw", "--shards", 3)
        with contextlib.redirect_stdout(io.StringIO()):
            shards.main(["pack", str(cls.dir / "packed"), *map(str, sorted((cls.dir / "raw").glob("shard-*.bin")))])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def train(self, out, *extra, code=0):
        """Runs the trainer in this process; returns its weights (if it finished an epoch) and log."""
        args = ["--shards", self.dir / "packed", "--val", self.dir / "raw/val.bin", "--init", self.dir / "raw/init.f32"]
        log = io.StringIO()
        with contextlib.redirect_stderr(log):
            got = train.main([*map(str, args), "--out", str(self.dir / out), "--device", "cpu", *map(str, extra)])
        self.assertEqual(got, code, log.getvalue())
        f32 = self.dir / f"{out}.f32"
        return np.fromfile(f32, "<f4") if f32.exists() else None, log.getvalue()

    def test_packed_shards_hold_the_same_records(self):
        for raw in sorted((self.dir / "raw").glob("shard-*.bin")):
            packed = self.dir / "packed" / f"{raw.stem}.lms"
            self.assertLess(packed.stat().st_size, raw.stat().st_size)
            for a, b in zip(shards.load(packed), shards.load(raw)):
                np.testing.assert_array_equal(a, b)
        with self.assertRaisesRegex(ValueError, "not a packed shard"):
            shards.unpack(b"x" * 64)

    def test_same_weights_with_king_buckets_and_a_factoriser(self):
        for name, arch in (("kb4", ["--king-buckets", 4]), ("kb4f", ["--king-buckets", 4, "--factoriser"])):
            with self.subTest(name):
                self.same_weights(name, arch)

    def test_same_weights_as_the_cpu_trainer(self):
        self.same_weights("plain", [])

    def same_weights(self, name, arch):
        # With every position in one batch the order does not matter, so the two must agree step for step.
        args = ["--epochs", 10, "--batch", 100000, *arch]
        tool("nnue-trainer", *RUN, *arch, "--stream", "--export-shards", self.dir / name, "--shards", 1)
        _, cpu_log = tool("nnue-trainer", *RUN, *args, "--threads", 2, "--out", self.dir / f"{name}-cpu.nnue")
        got, log = self.train(f"{name}-gpu", *args, "--init", self.dir / name / "init.f32")
        want = np.fromfile(self.dir / f"{name}-cpu.f32", "<f4")
        start = np.fromfile(self.dir / name / "init.f32", "<f4")
        self.assertGreater(np.abs(want - start).max(), 5e-3)
        # Adam turns the rounding of a gradient near zero into part of a step, so a few weights may differ more.
        self.assertLess(np.quantile(np.abs(got - want), 0.999), 1e-6)
        self.assertLess(np.abs(got - want).max(), 1e-3)
        figures = lambda text: np.array(re.findall(r"lr (\S+) train (\S+) val (\S+) val_result (\S+)", text), float)
        self.assertEqual(figures(log).shape, (10, 4))
        np.testing.assert_allclose(figures(log), figures(cpu_log), atol=3e-6)

    def test_the_engine_evaluates_the_net_like_the_quantised_trainer_net(self):
        weights, _ = self.train("quant", "--epochs", 3, "--batch", 64)  # plain; the factorised form is folded by the Rust side
        tool("nnue-trainer", "--arch", "v4", "--init", self.dir / "quant.f32", "--epochs", 0, "--out", self.dir / "quant.nnue")
        data = self.dir / "all.bin"
        data.write_bytes(b"".join(p.read_bytes() for p in sorted(DATA.glob("*.bin"))))
        engine = np.array(tool("visited-screen", "evals", "--data", data, self.dir / "quant.nnue")[0].split(), int)
        net = train.Net(768)
        net.load_f32(weights)
        ours = quantised_evals(net, shards.load(data))
        self.assertGreater(len(engine), 1500)
        self.assertGreater(len(set(engine)), 100)
        np.testing.assert_array_equal(ours, engine)

    def test_a_resumed_run_is_the_same_run(self):
        args = ["--epochs", 3, "--batch", 100]
        whole, _ = self.train("whole", *args)
        for _ in range(4):
            self.train("parts", *args, "--stop-after-shards", 2, code=train.STOPPED)
        parts, log = self.train("parts", *args)
        self.assertIn("resumed at epoch 3, shard 2", log)
        np.testing.assert_array_equal(parts, whole)
        with self.assertRaisesRegex(SystemExit, "other settings"):
            self.train("parts", *args, "--lr", 0.5)


def quantised_evals(net, columns):
    """The engine's integer arithmetic (`lemonate::nnue::Head`) on the trainer's weights and features."""
    q = lambda p, scale: torch.floor(p.detach().double().abs() * scale + 0.5).mul(p.detach().sign()).long()
    x, _, bucket, _ = train.decode(*train.to_device(columns, "cpu"), 0.25)
    acc = (x.long() @ q(net.ft, 255) + q(net.ft_bias, 255)).clamp(0, 255)
    lo, hi = acc.split(net.hidden // 2, 1)
    h = torch.cat(((lo * hi + 256) >> 9).chunk(2), 1)
    for w, b in ((net.w1, net.b1), (net.w2, net.b2)):
        z = (q(w, 64)[bucket] @ h[:, :, None]).squeeze(2) + q(b, 127 * 64)[bucket]
        h = ((z + 32) >> 6).clamp(0, 127)
    out = (q(net.w3, 64)[bucket] * h).sum(1) + q(net.b3, 127 * 64)[bucket]
    return torch.div(out * 400, 127 * 64, rounding_mode="trunc").numpy()


if __name__ == "__main__":
    unittest.main()
