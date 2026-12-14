#!/usr/bin/env python3
"""Take a candidate branch from "an idea" to a queued SPRT, stopping at the first failure.

    candidate.py NAME BRANCH [--base origin/main] [--max-games N] [--threads N]
                 [--dry-run] [--no-queue | --queue [--max-load 20] [--force]]

1. NAME is NUMBER[letter]-slug with no research/experiments/ID yet; BRANCH exists, descends from BASE
   (and adds something), and the tree is clean.
2. `cargo build --release` of BRANCH in a temporary `git worktree` (RUSTFLAGS of docs/development.md).
3. `cargo test --release --lib --bins --tests` there.
4. `bench 12` on BASE and on BRANCH: both node counts and the difference. Equal nodes mean a speed-only
   change (`bench.py check`); different nodes mean a tree change (needs an SPRT).
5. Prints the `bench/sprt.py start` command. It runs only with --queue, and not when the 1-minute load
   (`uptime`) is above --max-load, unless --force. --no-queue leaves this step out.

--dry-run does step 1 (it only reads) and prints what the rest would do. The worktrees, their build
output and the binaries live in bench/.work/candidate/ and are removed at the end, also after a failure.
Python 3 standard library only; the tests are in test_candidate.py.
"""
import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
# The flags docs/development.md builds with (sprt.py builds its engines with x86-64-v3 instead: the node
# count does not depend on the CPU flags, only the speed does).
RUSTFLAGS = "-C target-cpu=native -C target-feature=+bmi2,+popcnt"
BIN = "lemonate"
BENCH_DEPTH = 12
BENCH_TIMEOUT_S = 1800
# sprt.py's rule for match names, plus the experiment-id shape of its autorecord: 0085b-lmr.
NAME_RE = re.compile(r"(\d+)([a-z]?)-([A-Za-z0-9][A-Za-z0-9._-]*)")
NODES_RE = re.compile(r"^Nodes searched\s*:\s*(\d+)\s*$", re.M)
LOAD_RE = re.compile(r"load averages?:\s*([0-9]+(?:[.,][0-9]+)?)")
MSG_IDENTICAL = "nodes identical: speed-only change, needs `bench.py check`"
MSG_DIFFER = "nodes differ: tree change, needs an SPRT"


class Fail(Exception):
    """A step failed; the message says what to fix."""


def step(n, text):
    print(f"[{n}/5] {text}", flush=True)


def tail(text, n=25):
    return "\n".join(text.strip().splitlines()[-n:])


# --- subprocess calls, each small so a test can replace it -------------------------------------------

def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)


def cargo_env(target):
    return dict(os.environ, RUSTFLAGS=RUSTFLAGS, CARGO_TARGET_DIR=str(target), CARGO_INCREMENTAL="0",
                CARGO_TERM_COLOR="never")


def cargo_build(worktree, target):
    """Release build in `worktree`; returns the path of the engine binary. Honours CARGO_BUILD_JOBS."""
    r = subprocess.run(["cargo", "build", "--release", "--bin", BIN], cwd=worktree, env=cargo_env(target),
                       capture_output=True, text=True)
    binary = Path(target) / "release" / BIN
    if r.returncode or not binary.exists():
        raise Fail(f"cargo build --release failed:\n{tail(r.stderr or r.stdout)}")
    return binary


def cargo_test(worktree, target):
    r = subprocess.run(["cargo", "test", "--release", "--lib", "--bins", "--tests"], cwd=worktree, env=cargo_env(target),
                       capture_output=True, text=True)
    if r.returncode:
        raise Fail(f"cargo test --release --lib --bins --tests failed:\n{tail(r.stdout + r.stderr)}")


def run_bench(binary, depth=BENCH_DEPTH):
    """The engine's output for `bench DEPTH`."""
    try:
        r = subprocess.run([str(binary)], input=f"bench {depth}\nquit\n", capture_output=True, text=True,
                           timeout=BENCH_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        raise Fail(f"bench {depth} did not finish in {BENCH_TIMEOUT_S} s ({binary})")
    return r.stdout


def uptime_output():
    r = subprocess.run(["uptime"], capture_output=True, text=True)
    return r.stdout


def queue_start(cmd):
    """Run the printed `bench/sprt.py start ...` command from the repository root."""
    return subprocess.run([sys.executable, str(ROOT / cmd[0]), *cmd[1:]], cwd=ROOT).returncode


# --- step 1: name, branch, tree ----------------------------------------------------------------------

def check_name(name):
    """The experiment id for NAME (NUMBER[letter]-slug, the letter dropped: 0085b-lmr -> 0085-lmr)."""
    m = NAME_RE.fullmatch(name)
    if not m or ".." in name:
        raise Fail(f"bad name '{name}': it must be NUMBER[letter]-slug, like 0086-lmr or 0086b-lmr "
                   "(slug: letters, digits, '.', '_', '-')")
    return f"{m.group(1)}-{m.group(3)}"


def check_free(name, exp_id):
    for d in dict.fromkeys((exp_id, name)):
        if (ROOT / "research" / "experiments" / d).exists():
            raise Fail(f"research/experiments/{d} already exists: pick a new number or slug for '{name}'")


def resolve(rev, what):
    if rev.startswith("-"):
        raise Fail(f"{what} '{rev}' is not a branch or commit")
    r = git("rev-parse", "--verify", "--quiet", rev + "^{commit}")
    if r.returncode or not r.stdout.strip():
        raise Fail(f"{what} '{rev}' does not exist (git fetch, or pass --base)")
    return r.stdout.strip()


def check_descendant(base, cand, base_rev, branch):
    if base == cand:
        raise Fail(f"{branch} is the same commit as {base_rev}: nothing to test")
    r = git("merge-base", "--is-ancestor", base, cand)
    if r.returncode == 1:
        raise Fail(f"{branch} is not a descendant of {base_rev}: rebase it (git rebase {base_rev} {branch})")
    if r.returncode:
        raise Fail(f"git merge-base failed: {r.stderr.strip()}")


def check_clean():
    r = git("status", "--porcelain")
    if r.returncode:
        raise Fail(f"git status failed: {r.stderr.strip()}")
    if r.stdout.strip():
        lines = r.stdout.rstrip().splitlines()
        more = f"\n... and {len(lines) - 5} more" if len(lines) > 5 else ""
        raise Fail("the working tree is not clean (commit or stash first):\n" + "\n".join(lines[:5]) + more)


# --- steps 2-4: worktrees, build, test, node counts --------------------------------------------------

def scratch_root():
    return ROOT / "bench" / ".work" / "candidate"


def add_worktree(path, commit):
    r = git("worktree", "add", "--detach", str(path), commit)
    if r.returncode:
        raise Fail(f"git worktree add failed: {r.stderr.strip()}")


def remove_worktrees(scratch):
    """Drop every worktree under `scratch`, then the directory itself, whatever state they are in."""
    for p in sorted(Path(scratch).glob("*/.git")):
        git("worktree", "remove", "--force", str(p.parent))
    shutil.rmtree(scratch, ignore_errors=True)
    git("worktree", "prune")


def build_engine(scratch, label, commit):
    """Check `commit` out to scratch/label, build it, keep the binary as scratch/bin-label. Returns
    (worktree, binary)."""
    wt = Path(scratch) / label
    add_worktree(wt, commit)
    built = cargo_build(wt, Path(scratch) / "target")
    kept = Path(scratch) / f"bin-{label}"
    shutil.copy2(built, kept)
    return wt, kept


def parse_nodes(output, what):
    found = NODES_RE.findall(output)
    if not found:
        raise Fail(f"{what}: bench printed no 'Nodes searched' line:\n{tail(output, 10) or '(no output)'}")
    return int(found[-1])


def classify(base_nodes, cand_nodes):
    """(difference in percent, message) for the two bench node counts."""
    if base_nodes <= 0:
        raise Fail("the base engine searched 0 nodes in bench")
    pct = (cand_nodes - base_nodes) / base_nodes * 100
    return pct, MSG_IDENTICAL if cand_nodes == base_nodes else MSG_DIFFER


# --- step 5: the queue -------------------------------------------------------------------------------

def load_average():
    """The 1-minute load average from `uptime`."""
    out = uptime_output()
    m = LOAD_RE.search(out)
    if not m:
        raise Fail(f"cannot read the load average from `uptime` ({out.strip() or 'no output'}); pass --force")
    return float(m.group(1).replace(",", "."))


def sprt_command(args, base, cand):
    """The start command, naming the commits that were checked (full SHAs), not the refs: a branch or
    origin/main that moves during the build must not change what the match tests."""
    cmd = ["bench/sprt.py", "start", args.name, base, cand]
    if args.max_games:
        cmd += ["--max-games", str(args.max_games)]
    if args.threads:
        cmd += ["--threads", str(args.threads)]
    return cmd


def queue_step(args, cmd):
    if args.no_queue:
        step(5, "--no-queue: not queueing")
        return
    step(5, "queue it with:")
    print("  " + shlex.join(cmd), flush=True)
    if not args.queue:
        print("not queued (queueing is your call): add --queue to run it from here")
        return
    if args.dry_run:
        print("dry run: would queue it now")
        return
    if not args.force:
        load = load_average()
        if load > args.max_load:
            raise Fail(f"load average {load:.1f} is above --max-load {args.max_load:g}: bawn is busy; "
                       "run the command above later, or pass --force")
    if queue_start(cmd):
        raise Fail("bench/sprt.py start failed (its output is above)")


# --- the pipeline ------------------------------------------------------------------------------------

def run(args):
    exp_id = check_name(args.name)
    check_free(args.name, exp_id)
    step(1, f"checking {args.branch} against {args.base} ...")
    base, cand = resolve(args.base, "base"), resolve(args.branch, "branch")
    check_descendant(base, cand, args.base, args.branch)
    check_clean()
    print(f"ok: {args.name} (research/experiments/{exp_id} is free), {args.branch} {cand[:9]} on "
          f"{args.base} {base[:9]}, tree clean")
    cmd = sprt_command(args, base, cand)
    if args.dry_run:
        print("dry run, nothing built:")
        print(f"[2/5] would build {args.branch} with RUSTFLAGS='{RUSTFLAGS}'")
        print("[3/5] would run cargo test --release --lib --bins --tests")
        print(f"[4/5] would compare `bench {BENCH_DEPTH}` nodes of {args.base} and {args.branch}")
        queue_step(args, cmd)
        return
    scratch_root().mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="run-", dir=scratch_root()))
    try:
        step(2, f"building {args.branch} ({cand[:9]}) ...")
        wt, cand_bin = build_engine(scratch, "branch", cand)
        step(3, "cargo test --release --lib --bins --tests ...")
        cargo_test(wt, scratch / "target")
        step(4, f"bench {BENCH_DEPTH} on {args.base} ({base[:9]}) and {args.branch} ...")
        _, base_bin = build_engine(scratch, "base", base)
        base_nodes = parse_nodes(run_bench(base_bin), f"{args.base}")
        cand_nodes = parse_nodes(run_bench(cand_bin), f"{args.branch}")
    finally:
        remove_worktrees(scratch)
    pct, message = classify(base_nodes, cand_nodes)
    print(f"  {args.base:<12} {base_nodes} nodes\n  {args.branch:<12} {cand_nodes} nodes  ({pct:+.2f}%)")
    print(message)
    queue_step(args, cmd)


def positive(minimum):
    def conv(text):
        n = int(text)
        if n < minimum:
            raise argparse.ArgumentTypeError(f"must be at least {minimum}")
        return n
    return conv


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", help="NUMBER[letter]-slug, e.g. 0086-lmr; also the SPRT match name")
    ap.add_argument("branch", help="the candidate: a branch or commit on top of --base")
    ap.add_argument("--base", default="origin/main", help="default origin/main")
    ap.add_argument("--max-games", type=positive(2), help="SPRT budget, passed to sprt.py start")
    ap.add_argument("--threads", type=positive(1), help="UCI Threads for both engines, passed to sprt.py start")
    ap.add_argument("--dry-run", action="store_true", help="check the branch and print the plan; build and queue nothing")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--no-queue", action="store_true", help="stop after the node comparison")
    g.add_argument("--queue", action="store_true", help="run the sprt.py command (default: only print it)")
    ap.add_argument("--max-load", type=float, default=20.0,
                    help="refuse to queue when the 1-minute load is above this (default 20)")
    ap.add_argument("--force", action="store_true", help="queue even when the load is above --max-load")
    return ap


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        run(args)
    except Fail as e:
        print(f"candidate.py: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
