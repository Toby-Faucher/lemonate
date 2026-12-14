#!/usr/bin/env python3
"""Tests of the PGO build: scripts/pgo-build.sh run against fake cargo, rustc, llvm-profdata and engine (no real
build, a second or two), and the LEMONATE_PGO switch of the builders in sprt.py and batch.py.

    python3 bench/test_pgo.py
"""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import batch  # noqa: E402

SCRIPT = HERE.parent / "scripts" / "pgo-build.sh"

# cargo: writes <target-dir>[/<triple>]/release/lemonate, a shell script engine. A build with
# -C profile-generate=DIR gives an engine that leaves DIR/x.profraw; a build with profile-use gives
# one whose bench node count is FAKE_NODES_USE (default: the same).
FAKE_CARGO = r"""#!/bin/sh
while [ $# -gt 0 ]; do
  case "$1" in --target-dir) t="$2";; --target) tr="$2";; esac; shift
done
d="$t/${tr:+$tr/}release"; mkdir -p "$d"
nodes=123456
case "$RUSTFLAGS" in *profile-use=*) nodes="${FAKE_NODES_USE:-123456}";; esac
gen=$(printf '%s' "$RUSTFLAGS" | sed -n 's/.*profile-generate=\([^ ]*\).*/\1/p')
cat > "$d/lemonate" <<EOF
#!/bin/sh
while read -r line; do
  case "\$line" in
    bench*) echo "Nodes searched  : $nodes";;
    go*) echo "bestmove a2a3";;
    quit) break;;
  esac
done
[ -n "$gen" ] && echo profile > "$gen/x.profraw"
exit 0
EOF
chmod +x "$d/lemonate"
echo "RUSTFLAGS=$RUSTFLAGS" >> "$FAKE_LOG"
"""

FAKE_RUSTC = """#!/bin/sh
case "$1" in
  -vV) printf 'rustc 1.95.0\\nhost: x86_64-unknown-linux-gnu\\nLLVM version: 21.1.8\\n';;
  --print) echo /nonexistent-sysroot;;
esac
"""

FAKE_PROFDATA = """#!/bin/sh
if [ "$1" = --version ]; then echo "LLVM version $FAKE_PROFDATA_LLVM"; exit 0; fi
[ "$1" = merge ] && { echo merged > "$3"; echo "merge $*" >> "$FAKE_LOG"; }
"""


class Script(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.addCleanup(self.t.cleanup)
        root = Path(self.t.name)
        bindir = root / "bin"
        bindir.mkdir()
        for name, body in (("cargo", FAKE_CARGO), ("rustc", FAKE_RUSTC), ("llvm-profdata", FAKE_PROFDATA)):
            (bindir / name).write_text(body)
            (bindir / name).chmod(0o755)
        (root / "src").mkdir()
        (root / "src" / "Cargo.toml").write_text("[package]\n")
        self.root, self.log = root, root / "log"
        self.env = dict(os.environ, PATH=f"{bindir}{os.pathsep}{os.environ['PATH']}", FAKE_LOG=str(self.log),
                        FAKE_PROFDATA_LLVM="21.1.8", RUSTFLAGS="-C target-cpu=x86-64-v3")
        self.env.pop("LLVM_PROFDATA", None)

    def run_script(self, *args, **env):
        return subprocess.run(["bash", str(SCRIPT), "--src", str(self.root / "src"), "--work", str(self.root / "w"),
                               "--out", str(self.root / "out" / "lemonate"), "--games", "1", "--plies", "2", *args],
                              env=dict(self.env, **env), capture_output=True, text=True, timeout=60)

    def test_builds_instrumented_merges_and_builds_with_the_profile(self):
        r = self.run_script()
        self.assertEqual(r.returncode, 0, r.stderr)
        lines = self.log.read_text().splitlines()
        self.assertEqual(len(lines), 3, lines)  # build, merge, build
        self.assertIn("-C target-cpu=x86-64-v3", lines[0])  # the caller's RUSTFLAGS reach both builds
        self.assertIn("-C profile-generate=", lines[0])
        self.assertTrue(lines[1].startswith("merge merge -o ") and lines[1].endswith("x.profraw"), lines[1])
        self.assertIn("-C target-cpu=x86-64-v3", lines[2])
        self.assertIn("-C profile-use=", lines[2])
        self.assertNotIn("profile-generate", lines[2])
        self.assertTrue((self.root / "out" / "lemonate").exists())
        self.assertIn("same as instrumented", r.stderr)

    def test_a_target_triple_is_passed_on(self):
        r = self.run_script("--target", "x86_64-unknown-linux-musl")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue((self.root / "w" / "target-use" / "x86_64-unknown-linux-musl" / "release" / "lemonate").exists())

    def test_different_bench_nodes_fail_the_build_and_leave_no_binary(self):
        r = self.run_script(FAKE_NODES_USE="999")
        self.assertEqual(r.returncode, 1)
        self.assertIn("bench nodes differ", r.stderr)
        self.assertFalse((self.root / "out" / "lemonate").exists())

    def test_profdata_of_another_llvm_is_refused_before_any_build(self):
        r = self.run_script(FAKE_PROFDATA_LLVM="19.1.7")
        self.assertEqual(r.returncode, 1)
        self.assertIn("LLVM 19.1.7 but rustc uses LLVM 21.1.8", r.stderr)
        self.assertFalse(self.log.exists())

    def test_dry_run_builds_nothing(self):
        r = self.run_script("--dry-run")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("dry run", r.stdout)
        self.assertFalse(self.log.exists())

    def test_unknown_option_is_an_error_and_help_works(self):
        self.assertEqual(self.run_script("--nope").returncode, 1)
        r = subprocess.run(["bash", str(SCRIPT), "--help"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0)
        self.assertIn("Usage: scripts/pgo-build.sh", r.stdout)


class Switch(unittest.TestCase):
    def test_default_is_the_plain_cargo_build(self):
        with mock.patch.dict(os.environ, {"LEMONATE_PGO": ""}):
            self.assertFalse(batch.pgo_enabled())
            self.assertEqual(batch.build_cmd("/s", "/b", "/t", "x86_64-unknown-linux-musl"),
                             ["cargo", "build", "--release", "--bin", "lemonate", "-j", "4",
                              "--target", "x86_64-unknown-linux-musl", "--target-dir", "/t"])
            self.assertEqual(batch.build_cmd("/s", "/b", "/t", jobs=8),
                             ["cargo", "build", "--release", "--bin", "lemonate", "-j", "8", "--target-dir", "/t"])

    def test_zero_is_off_and_anything_else_is_on(self):
        for value, on in (("0", False), ("1", True), ("yes", True)):
            with mock.patch.dict(os.environ, {"LEMONATE_PGO": value}):
                self.assertEqual(batch.pgo_enabled(), on, value)

    def test_pgo_runs_the_script_of_this_checkout_on_the_given_source(self):
        with mock.patch.dict(os.environ, {"LEMONATE_PGO": "1"}):
            cmd = batch.build_cmd("/s", "/b/lemonate", "/t", "x86_64-unknown-linux-musl")
        self.assertEqual(cmd[:2], ["bash", str(SCRIPT)])
        self.assertEqual(cmd[2:], ["--src", "/s", "--out", "/b/lemonate", "--work", "/t-pgo", "--jobs", "4",
                                   "--target", "x86_64-unknown-linux-musl"])


if __name__ == "__main__":
    unittest.main()
