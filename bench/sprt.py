#!/usr/bin/env python3
"""Queue and watch SPRT matches.

Two machines can run matches, one match at a time each:

- bawn (this machine, the default): fastchess, pinned in bench/fastchess.nix and built with nix,
  pentanomial SPRT (game pairs on the same opening), up to [fastchess] game_cap games. Engines are
  built here with the local cargo. Every match waits on ~/.cache/lemonate-sprt.lock, shared by all
  worktrees and agents, so only one SPRT plays at a time.
- chess-test: cutechess-cli in the container the research gate uses, trinomial SPRT, capped at
  [match] game_cap. Engines are built in the pinned Rust container and copied over.

Time control, book and default bounds come from research/config.toml, so results are comparable
with the research gate and the catalog. A gain SPRT (elo0 >= 0) defaults to [0, 10] with beta 0.2; a
non-regression guard (elo0 < 0, `--guard` = [-3, 1]) keeps beta 0.05. `start` prints the test's power card
(expected games and chance of H1 at a few true Elos) and warns when the game cap cannot reach elo1.
`record` also writes pairs.txt (one digit per pair, in play order) when the match's games.pgn is there.

    sprt.py start NAME BASE CAND [--elo0 0] [--elo1 10] [--guard] [--alpha A] [--beta B] [--tc 10+0.1] [--book FILE.epd]
                                 [--games N] [--max-games N] [--runner bawn|chess-test|auto]
                                                                      build, (ship,) queue, print the power card
    sprt.py power [--elo0 0] [--elo1 10] [--guard] [--alpha A] [--beta B] [--games N]
                                                                      the power card of a test, nothing queued
    sprt.py status [NAME...]                                          score / LLR / verdict
    sprt.py wait NAME                                                 block until finished (also across a pause)
    sprt.py pause NAME                                                stop a bawn match and free the lock, keeping its games
    sprt.py resume NAME [--max-games N]                               queue a paused, stopped (killed) or budget-stopped match again
    sprt.py cancel NAME                                               stop a queued or running match for good
    sprt.py record NAME ID [--stopped]                                write research/experiments/ID from a finished match
                                                                      (--stopped: a match ended by hand is recorded as inconclusive;
                                                                      a cancelled match always is)
    sprt.py queue [--json]                                            every match on bawn, all worktrees: state, Elo, LLR, pace, ETA
    sprt.py autorecord [--dry-run]                                    record this worktree's finished, unrecorded matches (0085b-x -> 0085-x)

BASE and CAND are git revisions (use commits, not the working tree).
"""
import argparse
import hashlib
import io
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import tomllib
from pathlib import Path

import batch

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
WORK = BENCH / ".work" / "sprt"
RESEARCH = tomllib.loads((ROOT / "research" / "config.toml").read_text())
BENCH_CFG = json.loads((BENCH / "config.json").read_text())
HOST = RESEARCH["remote"]["host"]
LOCK = RESEARCH["remote"]["lock"]
# The local runner: fastchess on the 16 performance-core threads (the efficiency cores are left alone so
# both engines of a game run on equal cores) at low priority, because this machine also hosts other work.
FC = RESEARCH["fastchess"]
# Shared by every worktree and agent on the machine: the fastchess build, the book, and the lock that
# lets only one SPRT play at a time.
CACHE = Path.home() / ".cache"
RUNNER = CACHE / "lemonate-sprt"
# LEMONATE_SPRT_LOCK is for trying the tooling itself without queueing behind (or blocking) real matches.
LOCAL_LOCK = Path(os.environ.get("LEMONATE_SPRT_LOCK") or CACHE / "lemonate-sprt.lock")
BOOK = RUNNER / "UHO_Lichess_4852_v1.epd"
RUNNERS = ("bawn", "chess-test")
# `batch` is explicit only (never picked by `auto`): a second machine for a second match, see bench/batch.py.
RUNNER_CHOICES = RUNNERS + ("batch",)
# Portable: the chess-test machine is a different CPU from the build machine. bawn uses the same flags
# so a binary means the same thing on both.
RUSTFLAGS = "-C target-cpu=x86-64-v3 -C target-feature=+bmi2,+popcnt"


NAME_OK = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def check_name(name):
    """Match names become directory names, also on the remote inside `rm -rf`: no slashes, no `..`."""
    if not NAME_OK.fullmatch(name) or ".." in name:
        sys.exit(f"bad match name '{name}': use letters, digits, '.', '_' and '-' only")
    return name


def sh(*cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def resolve(rev):
    r = sh("git", "-C", str(ROOT), "rev-parse", "--verify", rev + "^{commit}")
    if r.returncode:
        sys.exit(f"cannot resolve {rev}: {r.stderr.strip()}")
    return r.stdout.strip()


def checkout(commit):
    """A fresh copy of `commit`'s tree under WORK/src."""
    src = WORK / "src" / commit[:12]
    if src.exists():
        subprocess.run(["rm", "-rf", str(src)])
    src.mkdir(parents=True)
    data = subprocess.run(["git", "-C", str(ROOT), "archive", commit], capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(data)) as tf:
        tf.extractall(src, filter="data")
    return src


def rust_env():
    """Environment for the local cargo. Both sides of a match must use one compiler, and an old commit has
    no rust-toolchain.toml, so with rustup the toolchain this checkout resolves to is pinned for every
    build (or, with none, the newest installed one)."""
    env = dict(os.environ, CARGO_TERM_COLOR="never", CARGO_INCREMENTAL="0", RUSTFLAGS=RUSTFLAGS)
    if shutil.which("rustup") and "RUSTUP_TOOLCHAIN" not in env:
        active = sh("rustup", "show", "active-toolchain", cwd=ROOT)
        if active.returncode == 0 and active.stdout.split():
            env["RUSTUP_TOOLCHAIN"] = active.stdout.split()[0]
    if sh("rustc", "--version", env=env).returncode and shutil.which("rustup"):
        tcs = [t for t in sh("rustup", "toolchain", "list").stdout.split()
               if t[:1].isdigit() or t.startswith(("stable", "nightly", "beta"))]
        if tcs:
            env["RUSTUP_TOOLCHAIN"] = sorted(tcs)[-1]
    r = sh("rustc", "--version", env=env)
    if r.returncode:
        sys.exit("no working rustc (set RUSTUP_TOOLCHAIN or install one)")
    return env, r.stdout.strip()


def build_native(commit):
    """Release build of `commit` with the local cargo, for the bawn runner. Binaries are cached per
    commit and toolchain, so both sides of a match always come from the same compiler."""
    env, rustc = rust_env()
    tag = hashlib.sha256(f"{rustc}\n{RUSTFLAGS}".encode()).hexdigest()[:8]
    out_dir = WORK / "bin-native"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"lemonate-{commit[:12]}-{tag}"
    if out.exists():
        return out
    # One build at a time per worktree: they share target-native, and a second start would clean or
    # rebuild it between this one's cargo build and its copy.
    with batch.build_lock(WORK, "native"):
        if out.exists():  # built by the start that held the lock before us
            return out
        return _build_native(commit, env, out)


def _build_native(commit, env, out):
    src = checkout(commit)
    target = WORK / "target-native"
    log = WORK / f"build-{commit[:12]}.log"
    with open(log, "wb") as lf:
        # Clean first: `git archive` mtimes can make cargo reuse the previous commit's artifacts.
        subprocess.run(["cargo", "clean", "-p", "lemonate", "--release", "--target-dir", str(target)],
                       cwd=src, env=env, stdout=lf, stderr=subprocess.STDOUT)
        built = target / "release" / "lemonate"
        built.unlink(missing_ok=True)
        r = subprocess.run(["nice", "-n", "10", "cargo", "build", "--release", "--bin", "lemonate", "-j", "8",
                            "--target-dir", str(target)], cwd=src, env=env, stdout=lf, stderr=subprocess.STDOUT)
    subprocess.run(["rm", "-rf", str(src)])
    if r.returncode or not built.exists():
        sys.exit(f"build of {commit[:12]} failed, see {log}")
    if "uciok" not in sh("timeout", "10", str(built), input="uci\nquit\n").stdout:
        sys.exit(f"{commit[:12]} built but did not answer 'uci'")
    shutil.copy2(built, out.with_suffix(".tmp"))
    out.with_suffix(".tmp").rename(out)
    return out


def build(commit):
    """Portable release build of `commit` in the pinned container, for chess-test. Returns the binary path."""
    out_dir = WORK / "bin"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"lemonate-{commit[:12]}"
    out = out_dir / name
    if out.exists():
        return out
    with batch.build_lock(RUNNER, "podman"):  # the container's target volume is shared by every worktree
        if out.exists():
            return out
        return _build_podman(commit, name, out_dir, out)


def _build_podman(commit, name, out_dir, out):
    src = checkout(commit)
    script = (
        "set -e; T='taskset -c 0-11'; $T cargo clean -p lemonate --release 2>&1 || true; "
        "rm -f /target/release/lemonate; $T cargo build --release --bin lemonate 2>&1; "
        f"cp /target/release/lemonate /out/{name}.tmp && mv /out/{name}.tmp /out/{name}"
    )
    log = WORK / f"build-{commit[:12]}.log"
    cmd = [
        "podman", "run", "--rm", "-e", "CARGO_HOME=/cargo", "-e", "CARGO_TARGET_DIR=/target",
        "-e", "CARGO_INCREMENTAL=0", "-e", "CARGO_TERM_COLOR=never", "-e", f"RUSTFLAGS={RUSTFLAGS}",
        "-v", "lemonate-bench-cargo:/cargo", "-v", "lemonate-sprt-target:/target",
        "-v", f"{src}:/src", "-v", f"{out_dir}:/out", "-w", "/src", BENCH_CFG["image"], "sh", "-c", script,
    ]
    with open(log, "wb") as lf:
        r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
    subprocess.run(["rm", "-rf", str(src)])
    if r.returncode or not out.exists():
        sys.exit(f"build of {commit[:12]} failed, see {log}")
    return out


def ship(binary):
    # Named by content as well as by commit: a binary of the same commit built with another toolchain or flags
    # must not be taken for the one already there.
    remote = f"/root/engines/{batch.content_name(binary, binary.name)}"
    have = sh("ssh", HOST, f"test -x {remote} && echo yes")
    if "yes" not in have.stdout:
        r = sh("ssh", HOST, "mkdir -p /root/engines")
        r = sh("scp", "-q", str(binary), f"{HOST}:{remote}.tmp")
        if r.returncode:
            sys.exit(f"scp failed: {r.stderr}")
        r = sh("ssh", HOST, f"chmod +x {remote}.tmp && printf 'uci\\nquit\\n' | timeout 10 {remote}.tmp 2>/dev/null | grep -q uciok && mv {remote}.tmp {remote}")
        if r.returncode:
            sys.exit(f"{binary.name} did not answer 'uci' on {HOST}")
    return remote


def cutechess_cmd(cand_path, base_path, book, pgn, concurrency, rounds, elo0, elo1, tc=None, alpha=None, beta=None):
    m, s = RESEARCH["match"], RESEARCH["sprt"]
    alpha, beta = alpha or s["alpha"], beta or s["beta"]
    return (
        f"cutechess-cli "
        f"-engine name=new cmd={cand_path} proto=uci -engine name=old cmd={base_path} proto=uci "
        f"-each tc={tc or m['tc']} -games 2 -repeat -rounds {rounds} -concurrency {concurrency} "
        f"-openings file={book} format=epd order=random "
        f"-resign movecount=3 score=400 -draw movenumber=40 movecount=8 score=10 "
        f"-sprt elo0={elo0} elo1={elo1} alpha={alpha} beta={beta} -pgnout {pgn}"
    )


def fastchess_cmd(fastchess, cand_path, base_path, book, pgn, rounds, elo0, elo1, tc=None, threads=1,
                  alpha=None, beta=None):
    """The bawn match: same openings, adjudication and bounds as the cutechess one. Games are played in
    pairs on one opening with colours swapped (-games 2 -repeat), so fastchess scores pairs (pentanomial).
    With threads > 1 both engines get `Threads` and fewer games run at once, so the match still uses
    the same cores (16 threads: 4 games at Threads=4)."""
    m, s = RESEARCH["match"], RESEARCH["sprt"]
    alpha, beta = alpha or s["alpha"], beta or s["beta"]
    each = ["-each", "proto=uci", f"tc={tc or m['tc']}"]
    if threads > 1:
        each.append(f"option.Threads={threads}")
    return [
        fastchess,
        "-engine", "name=new", f"cmd={cand_path}", "-engine", "name=old", f"cmd={base_path}",
        *each,
        "-games", "2", "-repeat", "-rounds", str(rounds), "-concurrency", str(max(1, FC["concurrency"] // threads)),
        "-openings", f"file={book}", "format=epd", "order=random",
        "-resign", "movecount=3", "score=400", "-draw", "movenumber=40", "movecount=8", "score=10",
        "-sprt", f"elo0={elo0}", f"elo1={elo1}", f"alpha={alpha}", f"beta={beta}", f"model={FC['model']}",
        "-report", "penta=true", "-ratinginterval", "10", "-pgnout", f"file={pgn}",
    ]


def ensure_fastchess():
    """Build (or reuse) the fastchess pinned in bench/fastchess.nix. The out-link is a GC root."""
    link = RUNNER / "fastchess"
    RUNNER.mkdir(parents=True, exist_ok=True)
    r = sh("nix-build", str(BENCH / "fastchess.nix"), "-o", str(link))
    if r.returncode:
        sys.exit(f"cannot build fastchess: {r.stderr.strip()[-500:]}")
    exe = Path(r.stdout.strip().splitlines()[-1]) / "bin" / "fastchess"
    if not exe.exists():
        sys.exit(f"fastchess build has no {exe}")
    return exe


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_book():
    """The research book (UHO_Lichess_4852_v1), fetched once and checked against its sha256."""
    if BOOK.exists() and sha256_file(BOOK) == FC["book_sha256"]:
        return BOOK
    import tempfile
    import zipfile
    RUNNER.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=RUNNER) as t:
        z = Path(t) / "book.zip"
        r = sh("curl", "-sSLfo", str(z), FC["book_url"])
        if r.returncode:
            sys.exit(f"cannot fetch the book: {r.stderr.strip()}")
        with zipfile.ZipFile(z) as zf:
            data = zf.read(BOOK.name)
        tmp = Path(t) / BOOK.name
        tmp.write_bytes(data)
        if sha256_file(tmp) != FC["book_sha256"]:
            sys.exit("the downloaded book does not match [fastchess] book_sha256")
        tmp.replace(BOOK)
    return BOOK


def pick_runner(requested):
    if requested in RUNNER_CHOICES:
        return requested
    # auto: the machine with fewer matches still waiting or running
    load = {r: 0 for r in RUNNERS}
    names = [p.stem for p in WORK.glob("*.json")]
    for res in status_many(names):
        if res["state"] in ("QUEUED", "RUNNING"):
            meta = json.loads((WORK / f"{res['name']}.json").read_text())
            load[meta.get("runner", "chess-test")] += 1
    return min(RUNNERS, key=lambda r: (load[r], RUNNERS.index(r)))


def local_script(rdir, cmd, lock=None, cpus=None, fresh=True):
    """Shell script for a detached local match. It waits on the machine-wide lock; `started` is written
    only once the lock is held, so a match still waiting its turn reads as queued. `pid` is fastchess's
    own pid (the shell execs it), which `pause` interrupts. A fresh match starts from an empty directory;
    a resumed one keeps its games, config.json and log, and appends to the log."""
    lock, cpus = lock or LOCAL_LOCK, cpus or FC["cpus"]
    q = shlex.quote(str(rdir))
    match = f"taskset -c {cpus} nice -n 10 {shlex.join(cmd)}"
    inner = f"echo started=$(date +%s) > started; echo $$ > pid; exec {match} {'>' if fresh else '>>'} log 2>&1"
    prep = f"rm -rf {q}; mkdir -p {q}; cd {q}; " if fresh else f"cd {q} || exit 1; rm -f started finished pid; "
    return (f"{prep}flock {shlex.quote(str(lock))} bash -c {shlex.quote(inner)}; "
            f"rc=$?; echo finished=$(date +%s) rc=$rc > finished")


def launch_local(rdir, cmd, fresh=True):
    """Detach the match script so it queues on the lock by itself."""
    LOCAL_LOCK.parent.mkdir(parents=True, exist_ok=True)
    subprocess.Popen(["setsid", "nohup", "bash", "-c", local_script(rdir, cmd, fresh=fresh)],
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     start_new_session=True)


def start_local(name, b_bin, c_bin, elo0, elo1, rounds, tc, threads=1, alpha=None, beta=None, book=None):
    """`book`: an EPD file of the match's own, else the research book."""
    fastchess, book = ensure_fastchess(), (Path(book) if book else ensure_book())
    rdir = WORK / name
    cmd = fastchess_cmd(str(fastchess), str(c_bin), str(b_bin), str(book), str(rdir / "games.pgn"),
                        rounds, elo0, elo1, tc, threads, alpha, beta)
    launch_local(rdir, cmd)
    return {"dir": str(rdir), "fastchess": str(fastchess), "cmd": cmd}


def start_batch(name, meta, base, cand, elo0, elo1, rounds, tc):
    """Play on the lab's batch host (bench/batch.py): static builds, pushed, started at once. The local match
    directory mirrors the remote job (`batch.sync`), so status, wait, queue and record work as for bawn."""
    b_bin = batch.build_static(base, rust_env, checkout, WORK, RUSTFLAGS)
    c_bin = batch.build_static(cand, rust_env, checkout, WORK, RUSTFLAGS)
    fastchess = batch.ensure_static_fastchess(BENCH, RUNNER)
    batch.push(fastchess, "fastchess-static")
    b_name = batch.push(b_bin, batch.content_name(b_bin, f"lemonate-{base[:12]}", "-musl"))
    c_name = batch.push(c_bin, batch.content_name(c_bin, f"lemonate-{cand[:12]}", "-musl"))
    book = batch.push_book(ensure_book(), RUNNER)
    cmd = batch.remote_cmd(c_name, b_name, book, rounds, elo0, elo1, meta["alpha"], meta["beta"], FC["model"], tc)
    rdir = WORK / name
    shutil.rmtree(rdir, ignore_errors=True)
    rdir.mkdir(parents=True)
    job = batch.job_name(name, WORK)
    info = {"dir": str(rdir), "host": batch.HOST, "job": job, "cmd": cmd}
    # The match is on record before its job exists, so a crash in between cannot leave an unowned remote job.
    (WORK / f"{name}.json").write_text(json.dumps(dict(meta, **info, tool="fastchess", queued=int(time.time())), indent=2))
    batch.remove_job(job)  # a leftover unit of an earlier run of this name
    batch.start_job(job, cmd)
    (rdir / "started").write_text(f"started={int(time.time())}\n")
    return info


def sprt_settings(elo0=None, elo1=None, alpha=None, beta=None, guard=False):
    """(elo0, elo1, alpha, beta) of a new match. Bounds default to [sprt] (a gain test) and beta with them;
    elo0 < 0 makes it a non-regression guard, which takes [sprt.guard]'s elo1 and beta (--guard: its bounds
    too). --alpha and --beta always win."""
    s = RESEARCH["sprt"]
    g = s["guard"]
    if guard:
        if elo0 is not None or elo1 is not None:
            sys.exit("--guard sets the bounds: drop --elo0 and --elo1")
        elo0, elo1 = g["elo0"], g["elo1"]
    elo0 = s["elo0"] if elo0 is None else elo0
    base = g if elo0 < 0 else s
    elo1 = base["elo1"] if elo1 is None else elo1
    alpha = s["alpha"] if alpha is None else alpha
    beta = base["beta"] if beta is None else beta
    if not elo0 < elo1:
        sys.exit(f"elo0 ({elo0}) must be below elo1 ({elo1})")
    if not (0 < alpha < 1 and 0 < beta < 1 and alpha + beta < 1):
        sys.exit(f"alpha ({alpha}) and beta ({beta}) must be in (0, 1) and sum to less than 1")
    return elo0, elo1, alpha, beta


def elo_score(elo):
    return 1 / (1 + 10 ** (-elo / 400))


def exit_up(k, lo, hi):
    """P(a Brownian motion with k = 2 drift / variance > 0, started at 0, leaves (lo, hi) at hi)."""
    return (1 - math.exp(k * lo)) / (1 - math.exp(-k * (hi - lo)))


def power_row(elo, elo0, elo1, alpha, beta, pair_var):
    """(P(H1), expected games) of an SPRT [elo0, elo1] when the true Elo is `elo`. The LLR of a pair of games
    is a random walk with mean d (x - m) / v and variance d^2 / v (x: the pair's score, v: its variance,
    d = s1 - s0, m = (s0 + s1) / 2); the bounds' exit probability and mean exit time are those of the
    Brownian motion with that drift, which is close for the dozens of pairs a test takes."""
    s0, s1 = elo_score(elo0), elo_score(elo1)
    d = s1 - s0
    mu = d * (elo_score(elo) - (s0 + s1) / 2) / pair_var
    var = d * d / pair_var
    lo, hi = exact_bounds(alpha, beta)
    if abs(mu) < 1e-9:
        return -lo / (hi - lo), -lo * hi / var * 2
    k = 2 * mu / var
    p = exit_up(k, lo, hi) if k > 0 else 1 - exit_up(-k, -hi, -lo)
    return p, 2 * (hi * p + lo * (1 - p)) / mu


def power_card(elo0, elo1, alpha, beta, cap, pair_var=None):
    """(text, warning) for an SPRT: its bounds and, at the true Elos elo0, the middle, elo1 and elo1 + (elo1 - elo0),
    the chance of H1 and the expected games. `warning` is None unless the expected games at elo1 exceed the
    cap: then a test of a real elo1 gain usually ends at the cap with no verdict."""
    pair_var = pair_var or FC["pair_var"]
    lo, hi = exact_bounds(alpha, beta)
    lines = [f"power card: SPRT [{elo0:g}, {elo1:g}] alpha {alpha:g} beta {beta:g}, LLR bounds {lo:.2f} .. {hi:.2f}, "
             f"cap {cap} games (pair score variance {pair_var:g})",
             "  true Elo   P(H1)   expected games"]
    rows = {}
    for e in (elo0, (elo0 + elo1) / 2, elo1, elo1 + (elo1 - elo0)):
        p, n = power_row(e, elo0, elo1, alpha, beta, pair_var)
        rows[e] = n
        lines.append(f"  {e:>+8.1f}  {p:>6.1%}   {n:>8.0f}" + ("   (over the cap)" if n > cap else ""))
    warning = None
    if rows[elo1] > cap:
        warning = (f"the cap of {cap} games is below the {rows[elo1]:.0f} games a test of a true +{elo1:g} Elo gain "
                   f"needs on average: it will often end at the cap with no verdict. Raise --games, widen the bounds "
                   f"or raise beta")
    return "\n".join(lines), warning


def power(args):
    elo0, elo1, alpha, beta = sprt_settings(args.elo0, args.elo1, args.alpha, args.beta, args.guard)
    text, warning = power_card(elo0, elo1, alpha, beta, (args.games or FC["game_cap"]) // 2 * 2)
    print(text)
    if warning:
        print(f"warning: {warning}", file=sys.stderr)


def start(args):
    check_name(args.name)
    WORK.mkdir(parents=True, exist_ok=True)
    meta_path = WORK / f"{args.name}.json"
    if meta_path.exists() and not args.force:
        sys.exit(f"{meta_path.name} exists; pick another name or --force")
    if meta_path.exists():
        cancel(argparse.Namespace(name=args.name))  # stop the old match before its directory is replaced
    base, cand = resolve(args.base), resolve(args.cand)
    runner = pick_runner(args.runner)
    print(f"building base {base[:12]} and candidate {cand[:12]} ... (runner: {runner})", flush=True)
    m, s = RESEARCH["match"], RESEARCH["sprt"]
    elo0, elo1, alpha, beta = sprt_settings(args.elo0, args.elo1, args.alpha, args.beta, args.guard)
    cap = (args.games or (FC["game_cap"] if runner in ("bawn", "batch") else m["game_cap"])) // 2 * 2
    # A budget is not the SPRT's cap: a match that reaches it reads "stopped at budget" and can be resumed
    # with a larger one. Pairs only, so it is even.
    budget = args.max_games // 2 * 2 if args.max_games else None
    if budget is not None:
        if runner not in ("bawn", "batch"):
            sys.exit("--max-games needs the bawn or batch runner (a cutechess match cannot be resumed); use --games")
        if budget < 2:
            sys.exit("--max-games must be at least 2")
        if budget >= cap:
            budget = None
    rounds = (budget or cap) // 2
    tc = args.tc or m["tc"]
    book = getattr(args, "book", None)
    if book:
        if runner != "bawn":
            sys.exit("--book needs the bawn runner")
        book = str(Path(book).resolve())
        if not Path(book).is_file() or not Path(book).stat().st_size:
            sys.exit(f"--book {book}: not a non-empty file")
    threads = args.threads or 1
    if threads < 1 or threads > FC["concurrency"]:
        sys.exit(f"--threads must be between 1 and {FC['concurrency']}")
    if threads > 1 and runner != "bawn":
        sys.exit("--threads needs the bawn runner")
    # alpha, beta and model are the match's own from here on: a later edit of research/config.toml must not
    # change what its LLR bounds mean.
    meta = {"name": args.name, "base": base, "cand": cand, "elo0": elo0, "elo1": elo1, "rounds": rounds,
            "game_cap": cap, "budget": budget, "tc": tc, "runner": runner, "threads": threads,
            "alpha": alpha, "beta": beta}
    if book:
        meta["book"] = book
    if runner == "bawn":
        b_bin, c_bin = build_native(base), build_native(cand)
        meta.update(start_local(args.name, b_bin, c_bin, elo0, elo1, rounds, tc, threads, alpha, beta, book=book), tool="fastchess",
                    model=FC["model"], queued=int(time.time()))
    elif runner == "batch":
        meta.update(start_batch(args.name, meta, base, cand, elo0, elo1, rounds, tc), tool="fastchess",
                    model=FC["model"], queued=int(time.time()))
    else:
        b_bin, c_bin = build(base), build(cand)
        b_remote, c_remote = ship(b_bin), ship(c_bin)
        rdir = f"/root/sprt/{args.name}"
        inner = cutechess_cmd(c_remote, b_remote, m["book"], f"{rdir}/games.pgn", m["concurrency"], rounds,
                              elo0, elo1, tc, alpha, beta)
        # Start from an empty directory: a stale `started`/`finished` from an earlier run of the same
        # name would make a queued match look like it is running or done.
        q = shlex.quote(rdir)
        script = (f"rm -rf {q}; mkdir -p {q}; cd {q}; "
                  f"flock {LOCK} bash -c 'echo started=$(date +%s) > started; {inner} > log 2>&1'; "
                  f"rc=$?; echo finished=$(date +%s) rc=$rc > finished")
        # Detach fully so ssh returns at once; the match queues on the lock by itself.
        subprocess.run(["ssh", HOST, f"setsid nohup bash -c {shlex.quote(script)} >/dev/null 2>&1 < /dev/null &"], check=True)
        meta.update(dir=rdir, tool="cutechess", queued=int(time.time()))
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"queued '{args.name}' on {runner}: {base[:7]} -> {cand[:7]}  tc {tc}  bounds [{elo0:g}, {elo1:g}]  "
          f"alpha {alpha:g} beta {beta:g}  up to {rounds * 2} games" + (f" (budget; SPRT cap {cap})" if budget else ""))
    if runner in ("bawn", "batch"):  # the card models pentanomial pairs; chess-test scores single games
        text, warning = power_card(elo0, elo1, alpha, beta, cap)
        print(text)
        if warning:
            print(f"warning: {warning}", file=sys.stderr)


FC_BLOCK = re.compile(r"^Results of new vs old .*?(?=^-{10,}$|\Z)", re.M | re.S)
PRINT_ROUND = 0.005  # fastchess prints the LLR and its bounds to two decimals


LEGACY_ALPHA = LEGACY_BETA = 0.05  # what every match was launched with before config.toml's beta became 0.2


def sprt_params(meta=None):
    """alpha, beta and model of a match: the ones it was launched with (kept in its meta). A meta without them
    is an old match, which ran at 0.05 / 0.05 whatever research/config.toml says now."""
    meta = meta or {}
    return (meta.get("alpha", LEGACY_ALPHA), meta.get("beta", LEGACY_BETA), meta.get("model") or FC["model"])


def exact_bounds(alpha, beta):
    """The SPRT's LLR bounds at full precision: ln(beta / (1 - alpha)) and ln((1 - beta) / alpha)."""
    return math.log(beta / (1 - alpha)), math.log((1 - beta) / alpha)


def decide(llr, bounds, printed=False):
    """(verdict, ambiguous) of an LLR against unrounded `bounds`. `printed`: the LLR is only known as
    fastchess printed it (two decimals), so it counts only when its whole rounding interval is past a bound;
    one that straddles a bound is ambiguous (alpha = beta = 0.05: 2.94 may be 2.9418, short of ln 19 = 2.9444)."""
    lo, hi = bounds
    err = PRINT_ROUND + 1e-9 if printed else 0
    if llr - err >= hi:
        return "H1", False
    if llr + err <= lo:
        return "H0", False
    return None, printed and (llr + err >= hi or llr - err <= lo)


def parse_fastchess(log, meta=None):
    """fastchess prints a block every few rounds and one at the end; the last block is the current state.
    The verdict comes from the LLR and its bounds, never from fastchess's closing line: when the game cap
    is reached without a decision, fastchess 1.8.3 still prints "SPRT ... completed - H1 was accepted".
    The LLR it prints has two decimals, so when the block's pentanomial counts reproduce it (logistic model)
    the LLR is recomputed from them at full precision and compared with the unrounded bounds of the
    match's own alpha and beta (`meta`); otherwise only the printed value is known and a result within its
    rounding of a bound has no verdict (`llr_ambiguous`)."""
    out = {"games": 0, "w": 0, "l": 0, "d": 0, "elo": None, "llr": None, "verdict": None}
    blocks = FC_BLOCK.findall(log)
    if not blocks:
        return out
    b = blocks[-1]
    if g := re.search(r"Games: (\d+), Wins: (\d+), Losses: (\d+), Draws: (\d+)", b):
        out["games"], out["w"], out["l"], out["d"] = map(int, g.groups())
    if e := re.search(r"Elo: ([-\d.]+|inf|-inf|nan) \+/- ([-\d.]+|inf|nan)", b):
        try:
            out["elo"], out["err"] = float(e.group(1)), float(e.group(2))
        except ValueError:
            pass
    if e := re.search(r"nElo: ([-\d.]+) \+/- ([-\d.]+)", b):
        out["nelo"], out["nelo_err"] = float(e.group(1)), float(e.group(2))
    if pt := re.search(r"Ptnml\(0-2\): \[([\d, ]+)\]", b):
        out["penta"] = [int(x) for x in pt.group(1).split(",")]
    if lr := re.search(r"LLR: ([-\d.]+) \([^)]*\) \(([-\d.]+), ([-\d.]+)\)", b):
        llr, lo, hi = map(float, lr.groups())
        out["llr"], out["llr_bounds"] = llr, [lo, hi]
        alpha, beta, model = sprt_params(meta)
        bounds = out["llr_bounds_exact"] = list(exact_bounds(alpha, beta))
        bracket = re.search(r"\[(-?[\d.]+), (-?[\d.]+)\]\s*$", lr.string[lr.start():].splitlines()[0])
        elos = ((meta["elo0"], meta["elo1"]) if meta and "elo0" in meta and "elo1" in meta
                else tuple(map(float, bracket.groups())) if bracket else None)
        exact = None
        if model == "logistic" and elos and out.get("penta") and sum(out["penta"]):
            e = penta_stats(out["penta"], *elos, alpha, beta).get("llr")
            if e is not None and abs(e - llr) <= 2 * PRINT_ROUND + 1e-9:
                exact = e
        if exact is not None:
            out["llr"] = exact
            out["verdict"], _ = decide(exact, bounds)
        else:
            out["verdict"], out["llr_ambiguous"] = decide(llr, bounds, printed=True)
    if t := re.search(r"Total Time: (\d+):(\d\d):(\d\d)", log):
        h, m, sec = map(int, t.groups())
        out["wall_s"] = h * 3600 + m * 60 + sec
    return out


PENTA_KEYS = ("penta_LL", "penta_LD", "penta_WL", "penta_DD", "penta_WD", "penta_WW")


def _mle_expected(f, a, s):
    """The distribution closest to `f` (maximum likelihood) whose mean score is `s` (fishtest's MLE_expected)."""
    d = [x - s for x in a]
    lo, hi = -1 / max(d), -1 / min(d)
    lo, hi = lo + 1e-12 * abs(lo), hi - 1e-12 * abs(hi)
    for _ in range(200):  # g(t) = sum f d / (1 + t d) falls monotonically in t
        t = (lo + hi) / 2
        if sum(fi * di / (1 + t * di) for fi, di in zip(f, d)) > 0:
            lo = t
        else:
            hi = t
    t = (lo + hi) / 2
    return [fi / (1 + t * di) for fi, di in zip(f, d)]


def penta_stats(penta, elo0, elo1, alpha=None, beta=None):
    """Elo, its 95% error and the logistic LLR of pentanomial counts [LL, LD, WL+DD, WD, WW], the way
    fastchess computes them. fastchess prints no result block when it is interrupted, so a paused match's
    last numbers come from its config.json through this. Checked against every block in the fastchess
    logs on bawn (1296 of them): LLR within 0.01, Elo and error within 0.06."""
    alpha, beta = alpha or LEGACY_ALPHA, beta or LEGACY_BETA
    bounds = exact_bounds(alpha, beta)
    out = {"llr_bounds": [round(b, 2) for b in bounds], "llr_bounds_exact": list(bounds)}
    a = [0, 0.25, 0.5, 0.75, 1]
    n = sum(penta)
    if not n:
        return out
    f = [x / n for x in penta]
    mean = sum(fi * ai for fi, ai in zip(f, a))
    var = sum(fi * (ai - mean) ** 2 for fi, ai in zip(f, a))
    elo = lambda x: -400 * math.log10(1 / x - 1)
    if 0 < mean < 1:
        out["elo"] = elo(mean)
        if var > 0:
            dev = 1.959963984540054 * math.sqrt(var / n)
            out["err"] = (elo(min(mean + dev, 1 - 1e-12)) - elo(max(mean - dev, 1e-12))) / 2
    # The LLR regularises empty cells as fishtest does, so it exists from the first pair on.
    q = [max(1e-3, float(x)) for x in penta]
    nq = sum(q)
    fq = [x / nq for x in q]
    score = lambda e: 1 / (1 + 10 ** (-e / 400))
    p0, p1 = _mle_expected(fq, a, score(elo0)), _mle_expected(fq, a, score(elo1))
    out["llr"] = nq * sum(fi * math.log(x1 / x0) for fi, x1, x0 in zip(fq, p1, p0))
    return out


def config_result(rdir, meta):
    """The score fastchess saved in config.json (at every autosave, when interrupted and when done), or None."""
    try:
        st = next(iter(json.loads((Path(rdir) / "config.json").read_text())["stats"].values()))
        w, l, d = st["wins"], st["losses"], st["draws"]
        penta = [st["penta_LL"], st["penta_LD"], st["penta_WL"] + st["penta_DD"], st["penta_WD"], st["penta_WW"]]
    except (OSError, ValueError, KeyError, StopIteration, TypeError, AttributeError):
        return None
    out = {"games": w + l + d, "w": w, "l": l, "d": d, "penta": penta, "elo": None, "llr": None, "verdict": None}
    alpha, beta, _ = sprt_params(meta)
    out.update(penta_stats(penta, meta["elo0"], meta["elo1"], alpha, beta))
    if out["llr"] is not None:  # full-precision LLR against the unrounded bounds
        out["verdict"], _ = decide(out["llr"], out["llr_bounds_exact"])
    return out


def game_cap(meta):
    """The SPRT's game cap. Older metas have only the rounds fastchess was given."""
    return meta.get("game_cap") or meta["rounds"] * 2


def parse(log, meta):
    if "Results of new vs old" in log:
        return parse_fastchess(log, meta)
    out = {"games": 0, "w": 0, "l": 0, "d": 0, "elo": None, "llr": None, "verdict": None}
    scores = re.findall(r"Score of new vs old: (\d+) - (\d+) - (\d+)", log)
    if scores:
        out["w"], out["l"], out["d"] = map(int, scores[-1])
        out["games"] = sum(map(int, scores[-1]))
    # cutechess repeats this line as the match goes on: the last one is the current estimate.
    elos = re.findall(r"Elo difference: ([-\d.]+) \+/- ([-\d.]+)", log)
    if elos:
        out["elo"], out["err"] = float(elos[-1][0]), float(elos[-1][1])
    m = re.search(r"SPRT: llr ([-\d.]+).*?(H[01]) was accepted", log)
    if m:
        out["llr"], out["verdict"] = float(m.group(1)), m.group(2)
    elif out["games"]:  # running estimate of the LLR from the trinomial counts
        n = out["games"]
        s = lambda e: 1 / (1 + 10 ** (-e / 400))
        x = (out["w"] + out["d"] / 2) / n
        var = (out["w"] * (1 - x) ** 2 + out["l"] * x ** 2 + out["d"] * (0.5 - x) ** 2) / n
        if var > 0:
            m0, m1 = s(meta["elo0"]), s(meta["elo1"])
            out["llr_est"] = (m1 - m0) * (2 * x - m0 - m1) / (2 * var / n)
            out["elo_est"] = 400 * math.log10(x / (1 - x)) if 0 < x < 1 else None
    return out


def read_meta(name, cancelled=False, work=None):
    """A match's meta, or None. With `cancelled`, a cancelled match's (NAME.cancelled) is found too.
    `work` is another worktree's bench/.work/sprt (default: this one's)."""
    for suffix in (".json", ".cancelled") if cancelled else (".json",):
        mp = (work or WORK) / f"{name}{suffix}"
        if mp.exists():
            meta = json.loads(mp.read_text())
            return dict(meta, _cancelled=True) if suffix == ".cancelled" else meta
    return None


def write_meta(meta):
    mp = WORK / f"{meta['name']}.json"
    tmp = mp.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, indent=2))
    tmp.replace(mp)


def status_many(names, cancelled=False, work=None):
    """State and parsed score of several matches, using one ssh round trip. With `cancelled`, cancelled
    matches are read too, and one that had not finished reads CANCELLED. `work` as in read_meta."""
    metas = {}
    for n in names:
        if (m := read_meta(n, cancelled, work)) is not None:
            metas[n] = m
    script = ""
    local = {n: m for n, m in metas.items() if m.get("runner") in ("bawn", "batch")}
    for n, m in metas.items():
        if n in local:
            continue
        d = m["dir"]
        # A finished file with a non-zero rc means cutechess (or the shell around it) died.
        script += (f"echo '@@{n}'; cd {shlex.quote(d)} 2>/dev/null && (test -f finished && "
                   f"(grep -q 'rc=[1-9]' finished && echo FAILED || echo FINISHED) || "
                   f"(test -f started && echo RUNNING || echo QUEUED)); cat {shlex.quote(d)}/log 2>/dev/null; ")
    chunks, walls = {}, {}
    for n, m in local.items():
        d = Path(m["dir"])
        fin = d / "finished"
        remote = (batch.sync(m) if m.get("runner") == "batch" and not fin.exists() and not m.get("_cancelled")
                  else None)
        if m.get("paused"):
            state = "PAUSED"
        elif fin.exists():
            state = "FAILED" if re.search(r"rc=[1-9]", fin.read_text()) else "FINISHED"
        elif not (d / "started").exists():
            state = "QUEUED"
        elif m.get("runner") == "batch":
            # Its job runs on the batch host: the mirror says whether it is still playing (or whether the
            # host cannot be reached, which must not read as running).
            state = ("UNREACHABLE" if remote == "unreachable" else "STOPPED" if remote == "gone" else "RUNNING")
        else:
            # Started and not finished: playing only while its shell or fastchess lives. A match killed
            # from outside (its shell too, so nothing wrote `finished`) is STOPPED, and `resume` restarts it.
            state = "RUNNING" if match_alive(d, n) else "STOPPED"
        log = (d / "log").read_text(errors="replace") if (d / "log").exists() else ""
        chunks[n] = f"{state}\n{log}"
        seg = wall_seconds(d, stopped=state == "STOPPED")
        walls[n] = None if seg is None and not m.get("wall_prev") else (seg or 0) + m.get("wall_prev", 0)
    if script:
        r = sh("ssh", HOST, script)
        # ssh exits 255 when it cannot connect; any other code is the last remote command (a `cat`
        # of the log of a match that has not started yet exits 1), so it is not a failure.
        if r.returncode == 255:  # a down machine must not read as QUEUED
            print(f"warning: ssh to {HOST} failed ({r.stderr.strip() or r.returncode})", file=sys.stderr)
            for n, m in metas.items():
                if n not in local:
                    chunks[n] = "UNREACHABLE\n"
        out = r.stdout
        parts = re.split(r"^@@(.+)$", out, flags=re.M)
        for i in range(1, len(parts) - 1, 2):
            chunks[parts[i]] = parts[i + 1].lstrip("\n")
    results = []
    for n in names:
        if n not in metas:
            results.append({"name": n, "state": "unknown"})
            continue
        meta = metas[n]
        head, _, log = chunks.get(n, "").partition("\n")
        res = parse(log, meta)
        if n in local and (saved := config_result(meta["dir"], meta)) and (
                saved["games"] > res["games"] or (saved["games"] == res["games"] and res.get("llr_ambiguous"))):
            # Newer than the log's last block (fastchess saved it when interrupted, at an autosave or when
            # done), or the same games when the log's printed LLR cannot tell which side of a bound it is on.
            res = saved
        res.update({"name": n, "state": head.strip() or "QUEUED", "runner": meta.get("runner", "chess-test")})
        if walls.get(n) is not None:
            res["wall_s"] = walls[n]
        if res["state"] == "FINISHED" and not res["verdict"]:
            budget = meta.get("budget")
            if budget and budget < game_cap(meta) and res["games"] >= budget:
                res["verdict"], res["stopped_at_budget"] = f"stopped at budget ({budget} games)", True
            elif res.get("llr_ambiguous"):
                res["verdict"] = "inconclusive (LLR within rounding of a bound)"
            else:
                res["verdict"] = "inconclusive (game cap reached)" if res["games"] else "no games played"
        if meta.get("_cancelled") and res["state"] in ("QUEUED", "RUNNING", "PAUSED", "STOPPED"):
            res["state"] = "CANCELLED"
        if res["state"] == "FAILED" and not res["verdict"]:
            res["verdict"] = "match process failed"
        results.append(res)
    return results


def wall_seconds(d, stopped=False):
    """Seconds from holding the lock to finishing (or to now, while it plays; or to the log's last write,
    for a match that was killed); None while queued."""
    try:
        started = int(re.search(r"started=(\d+)", (d / "started").read_text()).group(1))
    except (OSError, AttributeError):
        return None
    try:
        finished = int(re.search(r"finished=(\d+)", (d / "finished").read_text()).group(1))
    except (OSError, AttributeError):
        log = d / "log"
        finished = int(log.stat().st_mtime) if stopped and log.exists() else int(time.time())
    return max(0, finished - started)


def status_one(name):
    return status_many([name])[0]


def fmt(res):
    if res["state"] == "unknown":
        return f"{res['name']}: unknown"
    line = f"{res['name']:<24} {res.get('runner', ''):<10} {res['state']:<9} {res['games']:>5} games  {res['w']}-{res['l']}-{res['d']}"
    if res.get("elo") is not None:
        line += f"  Elo {res['elo']:+.1f} +/- {res.get('err', 0):.1f}"
    elif res.get("elo_est") is not None:
        line += f"  Elo~{res['elo_est']:+.0f}"
    if res.get("llr") is not None:
        line += f"  LLR {res['llr']:.2f}"
        if res.get("llr_bounds"):
            line += f"/{res['llr_bounds'][1]:.2f}"
    elif res.get("llr_est") is not None:
        line += f"  LLR~{res['llr_est']:.2f}/2.94"
    if res.get("penta"):
        line += f"  ptnml {res['penta']}"
    if res.get("wall_s") is not None:
        line += f"  {res['wall_s'] // 3600}h{res['wall_s'] % 3600 // 60:02d}m"
    if res.get("depth"):
        line += f"  depth {fmt_depth(res['depth'])}"
    if res["verdict"]:
        line += f"  => {res['verdict']}"
    return line


def fmt_depth(d):
    """`+0.12 +/- 0.08 (cand 15.42, base 15.30)`: the mean search depth delta, candidate minus base."""
    err = f" +/- {d['delta_err']:.2f}" if d.get("delta_err") is not None else ""
    return f"{d['delta']:+.2f}{err} (cand {d['cand']:.2f}, base {d['base']:.2f})"


def status(args):
    names = args.names or [p.stem for p in sorted(WORK.glob("*.json"))]
    for res in status_many(names):
        print(fmt(with_depth(res)))


def wait(args):
    down, said_paused = 0, False
    while True:
        res = status_one(args.name)
        if res["state"] == "PAUSED" and not said_paused:  # keep waiting: `resume` continues the same match
            print(f"{args.name}: paused at {res['games']} games; waiting for `sprt.py resume {args.name}`", flush=True)
        said_paused = res["state"] == "PAUSED"
        if res["state"] == "unknown":  # cancelled (meta renamed) or never started
            sys.exit(f"{args.name}: no such match (cancelled?)")
        if res["state"] in ("FINISHED", "FAILED"):
            print(fmt(res))
            sys.exit(0 if res["state"] == "FINISHED" else 1)
        if res["state"] == "STOPPED":  # killed from outside: nothing will finish it until it is resumed
            sys.exit(f"{fmt(res)}\n{args.name}: its processes are gone; `sprt.py resume {args.name}` continues it")
        down = down + 1 if res["state"] == "UNREACHABLE" else 0
        if down >= 5:
            sys.exit(f"{args.name}: match machine unreachable for 5 checks in a row")
        time.sleep(60)


RECORD_FILES = ("result.json", "sprt.json", "patch.diff", "baseline_commit")


def record(args):
    record_match(args.name, args.id, reason=args.reason, stopped=args.stopped)


def record_match(name, exp_id, reason=None, stopped=False, overwrite=True):
    """Write a finished match into research/experiments/ID in the format the gate produces,
    so research/scripts/catalog.sh can include it. hypothesis.md and trace.md are written by hand.
    With overwrite=False (autorecord) it refuses to touch an ID that already holds any of the files it writes."""
    check_name(name)
    meta = read_meta(name, cancelled=True)
    if meta is None:
        sys.exit(f"no such match: {name}")
    res = status_many([name], cancelled=True)[0]
    # A cancelled match is recorded as it stood, like --stopped; one cancelled after it finished keeps its verdict.
    stopped = stopped or res["state"] == "CANCELLED"
    if res["state"] != "FINISHED" and not stopped:
        sys.exit(f"{name} has not finished cleanly ({res['state']}); use --stopped to record it as it stands")
    if not res["games"]:
        sys.exit(f"{name} played no games; nothing to record")
    out = ROOT / "research" / "experiments" / exp_id
    if not overwrite and (clash := [f for f in RECORD_FILES if (out / f).exists()]):
        sys.exit(f"{out.relative_to(ROOT)} already has {', '.join(clash)}; not overwriting")
    verdict = "" if stopped else (res["verdict"] or "")
    if res.get("stopped_at_budget"):
        verdict = ""
    status = {"H1": "accepted", "H0": "rejected"}.get(verdict, "inconclusive")
    sprt = {
        "games": res["games"], "wins": res["w"], "losses": res["l"], "draws": res["d"],
        "elo": res.get("elo"), "elo_err": res.get("err"), "llr": res.get("llr"),
        "verdict": verdict if verdict in ("H0", "H1") else "inconclusive",
    }
    # Only the fastchess runner reports these; old records keep their old shape.
    for key in ("penta", "nelo", "nelo_err", "wall_s"):
        if res.get(key) is not None:
            sprt[key] = res[key]
    sprt["machine"] = {"batch": batch.HOST}.get(meta.get("runner"), "bawn" if meta.get("tool") == "fastchess" else "chess-test")
    if meta.get("book"):
        sprt["book"] = Path(meta["book"]).name
    if meta.get("tool") == "fastchess":
        alpha, beta, _ = sprt_params(meta)
        sprt.update(tool="fastchess", model=meta.get("model"), tc=meta.get("tc"),
                    bounds=[meta["elo0"], meta["elo1"]], alpha=alpha, beta=beta, game_cap=game_cap(meta))
        if meta.get("budget"):
            sprt["budget"] = meta["budget"]
        if meta.get("runner") in ("bawn", "batch"):
            if depth := match_depth(meta, cache=False):
                sprt["depth"] = depth
            else:
                print(f"no usable {Path(meta['dir']) / 'games.pgn'}: no depth in sprt.json")
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "baseline_commit": meta["base"],
        "candidate_commit": meta["cand"],
        "config_hash": "bench-sprt",
        # sprt.py builds both engines, so "build" is real; it does not run tests or perft.
        "gate": {"preflight": "skipped", "build": "pass", "test": "skipped", "perft": "skipped",
                 "sprt": "pass" if verdict == "H1" else "fail"},
        "sprt": sprt,
        "status": status,
        "reason": reason or (
            f"stopped by hand at {res['games']} games with no verdict" if stopped else
            f"stopped at its budget of {meta['budget']} games with no verdict" if res.get("stopped_at_budget") else
            f"SPRT bounds [{meta['elo0']}, {meta['elo1']}] run with bench/sprt.py, not research/scripts/gate.sh"),
    }
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    (out / "sprt.json").write_text(json.dumps(sprt, indent=2) + "\n")
    diff = sh("git", "-C", str(ROOT), "diff", meta["base"], meta["cand"])
    (out / "patch.diff").write_text(diff.stdout)
    (out / "baseline_commit").write_text(meta["base"] + "\n")
    if meta.get("tool") == "fastchess":
        write_pairs(out, meta, res)
    print(f"wrote {out.relative_to(ROOT)}: {status}  {fmt(res)}")


PGN_TAG = re.compile(r'^\[(\w+) "(.*)"\]\s*$')
PAIR_SCORE = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}


def pgn_games(text):
    """The tag sections of a PGN as dicts, in file order (movetext is skipped)."""
    games, cur = [], {}
    for line in text.splitlines():
        m = PGN_TAG.match(line)
        if not m:
            continue
        if cur and (m.group(1) == "Event" or m.group(1) in cur):  # the next game's first tag
            games.append(cur)
            cur = {}
        cur[m.group(1)] = m.group(2)
    return games + [cur] if cur else games


def pair_digits(pgn):
    """One digit per game pair of a fastchess games.pgn, in the order the pairs were completed: the candidate's
    score over the pair as the pentanomial bucket, 0 = LL, 1 = LD, 2 = WL or DD, 3 = WD, 4 = WW. The two games of
    a pair share a Round tag and swap colours. A game without a result, or one whose partner never came (an
    interrupted pair that was played again), is no pair."""
    out, waiting = [], {}
    for g in pgn_games(pgn):
        if g.get("Result") not in PAIR_SCORE or (g.get("White") == "new") == (g.get("Black") == "new"):
            continue
        white = g.get("White") == "new"
        score = PAIR_SCORE[g["Result"]] if white else 1 - PAIR_SCORE[g["Result"]]
        first = waiting.pop(g.get("Round"), None)
        if first is None or first[0] == white:  # a first game, or one that replaces an interrupted pair's
            waiting[g.get("Round")] = (white, score)
        else:
            out.append(str(int(2 * (first[1] + score))))
    return "".join(out)


def write_pairs(out, meta, res):
    """research/experiments/ID/pairs.txt: pair_digits of the match's games.pgn, one line, so a test can be
    replayed under other bounds. Written only when its counts are the ones the match scored."""
    pgn = Path(meta["dir"]) / "games.pgn"
    if not pgn.exists():
        print(f"no {pgn}: pairs.txt not written")
        return
    digits = pair_digits(pgn.read_text(errors="replace"))
    have = [digits.count(str(i)) for i in range(5)]
    if res.get("penta") and have != res["penta"]:
        print(f"warning: pairs.txt not written: games.pgn holds pairs {have}, the match scored {res['penta']}")
        return
    (out / "pairs.txt").write_text(digits + "\n")


# What fastchess writes after each move: {+1.27/16 0.444s} = score/depth time; a mate score is +M3, and the last
# comment of a game may go on (", White wins by adjudication").
PGN_TOKEN = re.compile(r"\{([^}]*)\}|\$\d+|\d+\.+|(?:1-0|0-1|1/2-1/2|\*)(?=\s|$)|(\S+)")
MOVE_COMMENT = re.compile(r"[+-]?M?\d+(?:\.\d+)?/(\d+) \d+(?:\.\d+)?s")
GAME_START = re.compile(rb"^\[Event ", re.M)
GAME_END = re.compile(r"(?:1-0|0-1|1/2-1/2|\*)\s*$")


def game_depths(game):
    """(mean depth of the candidate, of the base) over the moves of one fastchess game, from the depth in each
    move's comment; None when the game is not between 'new' and 'old' or one of them has no such comment.
    A move without one (a book move) counts for nothing."""
    tags = {m.group(1): m.group(2) for line in game.splitlines() if (m := PGN_TAG.match(line))}
    if {tags.get("White"), tags.get("Black")} != {"new", "old"}:
        return None
    fen = tags.get("FEN", "").split()
    mover = "Black" if fen[1:2] == ["b"] else "White"
    depths = {"White": [], "Black": []}
    last = None  # the colour whose move the next comment belongs to
    for m in PGN_TOKEN.finditer("\n".join(line for line in game.splitlines() if not line.startswith("["))):
        if m.group(2):  # a move
            last, mover = mover, "Black" if mover == "White" else "White"
        elif m.group(1) is not None and last and (c := MOVE_COMMENT.fullmatch(m.group(1).split(",")[0])):
            depths[last].append(int(c.group(1)))
            last = None
    new, old = (depths["White"], depths["Black"]) if tags["White"] == "new" else (depths["Black"], depths["White"])
    return (sum(new) / len(new), sum(old) / len(old)) if new and old else None


def depth_acc():
    return {"games": 0, "new": 0.0, "old": 0.0, "d": 0.0, "dd": 0.0}


def depth_add(acc, game):
    """Add one game to the running sums `acc`: its candidate and base mean depths and their difference. A game
    is one sample, not a move: the moves of a game are not independent, so the interval is taken over games."""
    if (d := game_depths(game)) is not None:
        acc["games"] += 1
        for key, x in (("new", d[0]), ("old", d[1]), ("d", d[0] - d[1]), ("dd", (d[0] - d[1]) ** 2)):
            acc[key] += x


def depth_result(acc):
    """The depth section of a match's result from the sums of depth_add, or None without a game: the mean depth
    of the candidate and of the base (over games), their difference (candidate minus base) and its 95% interval
    (normal; needs two games)."""
    n = acc["games"]
    if not n:
        return None
    out = {"games": n, "cand": round(acc["new"] / n, 3), "base": round(acc["old"] / n, 3),
           "delta": round(acc["d"] / n, 3)}
    if n > 1:
        var = max(0.0, (acc["dd"] - acc["d"] ** 2 / n) / (n - 1))
        out["delta_err"] = round(1.96 * math.sqrt(var / n), 3)
    return out


def match_depth(meta, cache=True):
    """depth_result of a local match's games.pgn, or None when there is none or it holds no usable game. With
    `cache`, a call reads only the games added since the last one: their sums, the byte offset after the last
    whole game and the bytes around the start and that offset are kept in the match directory (depth.json);
    the cache is dropped when those bytes are not the file's (a match started over). A game whose last line is
    not a result is still being written and is left for the next call."""
    pgn = Path(meta["dir"]) / "games.pgn"
    saved = pgn.parent / "depth.json"
    try:
        with open(pgn, "rb") as f:
            def around(offset):  # the 64 bytes before `offset`
                f.seek(max(0, offset - 64))
                return f.read(min(64, offset)).hex()
            f.seek(0)
            state = {"offset": 0, "head": f.read(256).hex(), "tail": "", "acc": depth_acc()}
            if cache:
                try:
                    old = json.loads(saved.read_text())
                    if (old["head"] == state["head"] and old["acc"].keys() == state["acc"].keys()
                            and 0 <= old["offset"] <= pgn.stat().st_size and old["tail"] == around(old["offset"])):
                        state = old
                except (OSError, ValueError, KeyError, AttributeError):
                    pass
            f.seek(state["offset"])
            data = f.read()
            starts = [m.start() for m in GAME_START.finditer(data)] + [len(data)]
            consumed = 0
            for a, b in zip(starts, starts[1:]):
                game = data[a:b].decode(errors="replace")
                if not GAME_END.search(game):
                    break
                depth_add(state["acc"], game)
                consumed = b
            state["offset"] += consumed
            state["tail"] = around(state["offset"])
    except OSError:
        return None
    if cache and consumed:
        try:
            tmp = saved.with_suffix(".tmp")
            tmp.write_text(json.dumps(state))
            tmp.replace(saved)
        except OSError:
            pass
    return depth_result(state["acc"])


def with_depth(res):
    """`res` (a status_many row) plus the depth of its match, for a match whose games.pgn is on this machine."""
    meta = read_meta(res["name"], cancelled=True)
    if meta and meta.get("runner") in ("bawn", "batch") and (d := match_depth(meta)):
        res["depth"] = d
    return res


def ancestors():
    """This process and its parents: a shell whose command line names the match must survive `cancel`."""
    pids, pid = set(), os.getpid()
    while pid >= 1:  # pid 1 too: in a container the match's caller can be its init
        pids.add(pid)
        try:
            pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            break
    return pids


def dir_pattern(rdir):
    """pgrep -f pattern for the processes of the match in `rdir`: its whole absolute directory (so the same
    match name in another worktree is a different match), regex-escaped, and not a sibling that only starts
    with it ('m' is not 'm-2' or 'm.old')."""
    return re.escape(str(rdir)) + "([^A-Za-z0-9._-]|$)"


def match_pids(pattern):
    out = sh("pgrep", "-f", pattern).stdout.split()
    return [int(p) for p in out if int(p) not in ancestors()]


def match_alive(rdir, name):
    """True while any process of the local match in `rdir` lives: the pid its shell wrote (checked against
    its command line, as pids are reused), or anything whose command line names the match."""
    try:
        pid = int((Path(rdir) / "pid").read_text())
        if str(rdir).encode() in Path(f"/proc/{pid}/cmdline").read_bytes():
            return True
    except (OSError, ValueError):
        pass
    return bool(match_pids(dir_pattern(rdir)))


def fastchess_pid(rdir, pattern):
    """The match's fastchess process: the pid its shell wrote, or (a match started before `pid` existed)
    the process of the match named fastchess."""
    try:
        pid = int((Path(rdir) / "pid").read_text())
        if str(rdir).encode() in Path(f"/proc/{pid}/cmdline").read_bytes():
            return pid
    except (OSError, ValueError):
        pass
    for pid in match_pids(pattern):
        try:
            if Path(f"/proc/{pid}/comm").read_text().strip() == "fastchess":
                return pid
        except OSError:
            pass
    return None


def kill_all(pattern, sig=signal.SIGTERM):
    for pid in match_pids(pattern):
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            pass


def wait_gone(pattern, timeout):
    deadline = time.time() + timeout
    while match_pids(pattern) and time.time() < deadline:
        time.sleep(0.2)
    return not match_pids(pattern)


def bank_wall(meta, rdir):
    """Add the segment that just ended to the match's wall time and clear its run files for the next one."""
    meta["wall_prev"] = meta.get("wall_prev", 0) + (wall_seconds(rdir) or 0)
    for f in ("started", "finished", "pid"):
        (rdir / f).unlink(missing_ok=True)


def local_meta(name, verb):
    check_name(name)
    meta = read_meta(name)
    if meta is None:
        sys.exit(f"no such match: {name}" + (" (it was cancelled)" if read_meta(name, True) else ""))
    if meta.get("runner") != "bawn":
        sys.exit(f"only bawn (fastchess) matches can {verb}: cutechess cannot resume a match")
    return meta


def pause(args):
    """Stop a bawn match and free the lock, keeping its games. fastchess, interrupted, saves its score and
    settings to config.json; `resume` continues from there. Games in progress at that moment are lost."""
    meta = local_meta(args.name, "be paused")
    if meta.get("paused"):
        sys.exit(f"'{args.name}' is already paused")
    res = status_one(args.name)
    if res["state"] not in ("QUEUED", "RUNNING"):
        sys.exit(f"'{args.name}' is {res['state']}; only a queued or running match can be paused")
    rdir = Path(meta["dir"])
    pattern = dir_pattern(rdir)
    # Marked first, so a `wait` polling meanwhile reads PAUSED, not the interrupted run's rc=1 as FAILED.
    meta["paused"] = int(time.time())
    write_meta(meta)
    pid = fastchess_pid(rdir, pattern) if res["state"] == "RUNNING" else None
    if pid:
        os.kill(pid, signal.SIGINT)  # its shell then writes `finished` and exits, which frees the lock
    else:
        kill_all(pattern)  # still waiting on the lock (or between steps): nothing to save
    if not wait_gone(pattern, args.timeout):
        kill_all(pattern)
        if not wait_gone(pattern, 5):
            meta.pop("paused")
            write_meta(meta)
            sys.exit(f"'{args.name}' still has processes after the kill; not marked paused")
    fin = rdir / "finished"
    if fin.exists() and re.search(r"rc=0\b", fin.read_text()):
        meta.pop("paused")
        write_meta(meta)
        sys.exit(f"'{args.name}' finished before it could be paused:\n{fmt(status_one(args.name))}")
    bank_wall(meta, rdir)
    write_meta(meta)
    print(f"paused {fmt(status_one(args.name))}")


def resume(args):
    """Queue a paused match again, or one stopped at its budget. It continues from fastchess's config.json:
    the same games, score, openings order and SPRT. --max-games sets a new budget (more than the games
    played); without it a paused match keeps its budget and a budget-stopped one runs up to the SPRT cap."""
    meta = local_meta(args.name, "be resumed")
    res = status_one(args.name)
    stopped = res["state"] == "STOPPED"
    if not (meta.get("paused") or stopped or res.get("stopped_at_budget")):
        sys.exit(f"'{args.name}' is {res['state']}" + (f" ({res['verdict']})" if res.get("verdict") else "")
                 + "; only a paused or stopped match, or one stopped at its budget, can be resumed")
    cap = game_cap(meta)
    if args.max_games:
        budget = args.max_games // 2 * 2
    else:
        budget = meta.get("budget") if meta.get("paused") or stopped else None
    if budget is not None and budget >= cap:
        budget = None
    if budget is not None and budget <= res["games"]:
        sys.exit(f"--max-games {args.max_games} is not above the {res['games']} games already played")
    rounds = (budget or cap) // 2
    rdir = Path(meta["dir"])
    cfg = rdir / "config.json"
    if cfg.exists():
        c = json.loads(cfg.read_text())
        c["rounds"] = rounds
        tmp = cfg.with_suffix(".tmp")
        tmp.write_text(json.dumps(c, indent=4))
        tmp.replace(cfg)
        fastchess = meta.get("fastchess") or str(ensure_fastchess())
        # The absolute path keeps the match directory in fastchess's command line, for pause and cancel.
        cmd, fresh = [fastchess, "-config", f"file={cfg}"], False
    else:  # paused before fastchess saved anything: start over
        cmd = meta.get("cmd") or fastchess_cmd(
            str(ensure_fastchess()), str(build_native(meta["cand"])), str(build_native(meta["base"])),
            meta.get("book") or str(ensure_book()), str(rdir / "games.pgn"), rounds, meta["elo0"], meta["elo1"], meta.get("tc"),
            meta.get("threads", 1), meta.get("alpha", LEGACY_ALPHA), meta.get("beta", LEGACY_BETA))
        cmd = list(cmd)
        cmd[cmd.index("-rounds") + 1] = str(rounds)
        fresh = True
        if res["games"]:
            print(f"warning: no config.json in {rdir}; the {res['games']} games so far are dropped", file=sys.stderr)
    bank_wall(meta, rdir)
    meta.pop("paused", None)
    meta.update(rounds=rounds, budget=budget, cmd=cmd if fresh else meta.get("cmd"))
    meta.setdefault("resumed", []).append(int(time.time()))
    write_meta(meta)
    launch_local(rdir, cmd, fresh=fresh)
    print(f"resumed '{args.name}' at {0 if fresh else res['games']} games, up to {rounds * 2}"
          + (f" (budget; SPRT cap {cap})" if budget else "") + "; it queues on the lock")


def sync_final_log(meta):
    """After a batch job is stopped, copy its last log to the match directory: a cancelled match is never
    synced again, and `record --stopped` reads what is there. The stop is not a finish, so the `finished`
    file the sync may write for the dead unit is removed again (cancelled, not failed)."""
    fin = Path(meta["dir"]) / "finished"
    had = fin.exists()
    for _ in range(3):
        if batch.sync(meta) != "unreachable":
            break
        time.sleep(2)
    else:
        print(f"warning: could not fetch the final log of '{meta['name']}' from {batch.HOST}; "
              f"the local copy ends where the last status left it", file=sys.stderr)
    if not had:
        fin.unlink(missing_ok=True)


def cancel(args):
    check_name(args.name)
    meta_path = WORK / f"{args.name}.json"
    if not meta_path.exists():
        sys.exit(f"no such match: {args.name}")
    # Every process of the match (waiting shell, flock, fastchess or cutechess) carries its directory name.
    meta = json.loads(meta_path.read_text())
    # (this match's own directory, not a name: two worktrees can hold a match of the same name)
    pattern = dir_pattern(meta["dir"])
    if meta.get("runner") == "batch":
        try:
            batch.stop_job(meta["job"])
        except RuntimeError as e:
            sys.exit(f"{e}; '{args.name}' may still be running on {batch.HOST}")
        left = "0"
        sync_final_log(meta)
    elif meta.get("runner") == "bawn":
        for pid in match_pids(pattern):
            try:
                os.kill(pid, 15)
            except ProcessLookupError:
                pass
        time.sleep(1)
        left = str(len(match_pids(pattern)))
    else:
        # `[/]root...`: the remote shell's own command line holds this text and must not match it.
        q = shlex.quote("[/]" + pattern[1:])
        r = sh("ssh", HOST, f"pkill -f {q}; sleep 1; pgrep -f {q} | wc -l")
        if r.returncode:
            sys.exit(f"could not reach {HOST} to cancel '{args.name}' ({r.stderr.strip() or r.returncode}); it may still be running")
        left = r.stdout.strip()
    if left not in ("0", ""):
        sys.exit(f"'{args.name}' still has {left} processes after the kill; not marked cancelled")
    meta_path.rename(WORK / f"{args.name}.cancelled")
    print(f"cancelled '{args.name}' ({left} processes left)")


def worktree_dirs():
    """This worktree, then every other worktree of the repository (`git worktree list` names them all, from
    any of them) that has a bench/.work/sprt."""
    dirs = [ROOT]
    r = sh("git", "-C", str(ROOT), "worktree", "list", "--porcelain")
    for line in r.stdout.splitlines() if r.returncode == 0 else []:
        if line.startswith("worktree "):
            p = Path(line[len("worktree "):]).resolve()
            if p not in dirs:
                dirs.append(p)
    return [w for w in dirs if (w / "bench" / ".work" / "sprt").is_dir()]


def process_cmdlines():
    """{pid: command line, NULs as spaces} of every process but this one's ancestors, from one /proc scan."""
    skip, procs = ancestors(), {}
    for p in Path("/proc").iterdir():
        if p.name.isdigit() and int(p.name) not in skip:
            try:
                procs[int(p.name)] = (p / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            except OSError:
                pass
    return procs


def names_dir(cmdline, d):
    """Whether a command line names the match directory `d` (and not a sibling whose name starts with it)."""
    return re.search(re.escape(str(d)) + r"(?![\w.-])", cmdline) is not None


def fastchess_alive(d, procs):
    """The match's `pid` file names a live process whose command line holds fastchess and the match dir."""
    try:
        cmd = procs.get(int((Path(d) / "pid").read_text()), "")
    except (OSError, ValueError):
        return False
    return "fastchess" in cmd and names_dir(cmd, d)


def pace(games, wall_s, target):
    """(games per minute so far, seconds left to `target` games at that pace); (None, None) while there is
    no pace yet (no games, or under a minute of play)."""
    if not games or not wall_s or wall_s < 60:
        return None, None
    gpm = games * 60 / wall_s
    return gpm, max(0, target - games) / gpm * 60


def llr_trend(log, gpm, minutes=10):
    """(LLR now, LLR about `minutes` of play earlier) from the result blocks of a fastchess log, which has
    no timestamps: 'earlier' is the last block at or before (games now - pace * minutes). None when the
    match has not played that long or the log has no such block."""
    blocks = [(int(g.group(1)) if (g := re.search(r"Games: (\d+)", m.group(0))) else None, m.end())
              for m in FC_BLOCK.finditer(log)]
    if not gpm or len(blocks) < 2 or blocks[-1][0] is None:
        return None
    want = blocks[-1][0] - gpm * minutes
    before = [b for b in blocks[:-1] if b[0] is not None and b[0] <= want]
    if not before:
        return None
    now, then = parse_fastchess(log[:blocks[-1][1]])["llr"], parse_fastchess(log[:before[-1][1]])["llr"]
    return None if now is None or then is None else (now, then)


QUEUE_ORDER = ("running", "queued", "paused", "stalled", "failed", "finished", "cancelled")


def queue_row(res, meta, wt, procs):
    """One line of `queue` from status_many's result: its state, corrected by what is really running."""
    d = Path(meta["dir"])
    state, note = res["state"].lower(), None
    if res["state"] == "RUNNING" and meta.get("runner") != "batch" and not fastchess_alive(d, procs):
        # status_many also accepts any process that names the match (before the fix: also one of the same name in another worktree).
        state, note = "stalled", "started, but its pid is not a live fastchess for this directory"
    elif res["state"] == "STOPPED" and meta.get("runner") == "batch":
        state, note = "stalled", "its job is gone from the batch host; cancel it, or record what was played with --stopped"
    elif res["state"] == "STOPPED":
        state, note = "stalled", f"started, its processes are gone (server restart?); `sprt.py resume {res['name']}` there continues it"
    elif res["state"] == "QUEUED" and not any(names_dir(c, d) for c in procs.values()):
        state, note = "stalled", "queued, but nothing is waiting on the lock; cancel it and start it again"
    cap = game_cap(meta)
    target = meta["budget"] if meta.get("budget") and meta["budget"] < cap else cap
    gpm, eta = pace(res["games"], res.get("wall_s"), target)
    trend = None
    if state == "running":
        try:
            log = (d / "log").read_text(errors="replace")
        except OSError:
            log = ""
        trend = llr_trend(log, gpm)
    else:
        eta = None
    return {
        "name": res["name"], "worktree": str(wt), "dir": str(d),
        "machine": batch.HOST if meta.get("runner") == "batch" else "bawn",
        "state": state, "verdict": res.get("verdict") if state in ("finished", "failed") else None, "note": note,
        "games": res["games"], "target": target, "budget": meta.get("budget"), "game_cap": cap,
        "elo": res.get("elo"), "elo_err": res.get("err"), "llr": res.get("llr"), "llr_bounds": res.get("llr_bounds"),
        "games_per_min": gpm, "wall_s": res.get("wall_s"), "eta_s": eta,
        "llr_10m_ago": trend[1] if trend else None, "llr_change_10m": trend[0] - trend[1] if trend else None,
        "queued_at": meta.get("queued"),
    }


def queue_rows(worktrees=None, procs=None):
    """(rows, remote): a row per match of every worktree that plays on bawn, and how many chess-test
    matches were left out (reading those takes an ssh round trip)."""
    worktrees = worktree_dirs() if worktrees is None else worktrees
    procs = process_cmdlines() if procs is None else procs
    rows, remote = [], 0
    for wt in worktrees:
        work = wt / "bench" / ".work" / "sprt"
        names = sorted({p.stem for p in work.glob("*.json")} | {p.stem for p in work.glob("*.cancelled")})
        local = []
        for n in names:
            try:
                meta = read_meta(n, cancelled=True, work=work)
            except (OSError, ValueError):
                rows.append({"name": n, "worktree": str(wt), "state": "unreadable", "games": 0})
                continue
            if meta is None:
                continue
            if meta.get("runner") in ("bawn", "batch"):
                local.append(n)
            else:
                remote += 1
        for res in status_many(local, cancelled=True, work=work):
            meta = read_meta(res["name"], cancelled=True, work=work)
            rows.append(queue_row(res, meta, wt, procs))
    rows.sort(key=lambda r: (QUEUE_ORDER.index(r["state"]) if r["state"] in QUEUE_ORDER else 99,
                             r.get("queued_at") or 0, r["worktree"], r["name"]))
    return rows, remote


def fmt_dur(s):
    s = int(round(s))
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m"


def state_text(r):
    v = r.get("verdict")
    if r["state"] == "stalled":
        return "stalled (!)"
    if r["state"] == "finished":
        short = v if v in ("H1", "H0") else "cap" if "cap reached" in (v or "") else "budget" if "budget" in (v or "") else v
        return f"finished {short}" if v in ("H1", "H0") else f"finished ({short})"
    if r.get("machine", "bawn") != "bawn" and r["state"] in ("running", "queued"):
        return f"{r['state']}@{r['machine']}"
    return r["state"]


def queue_table(rows):
    head = ("MATCH", "WORKTREE", "STATE", "GAMES", "ELO", "LLR [bounds]", "G/MIN", "ETA (cap)", "LLR/10MIN")
    body = []
    for r in rows:
        elo = f"{r['elo']:+.1f} +/- {r.get('elo_err') or 0:.1f}" if r.get("elo") is not None else "-"
        b = r.get("llr_bounds")
        llr = "-" if r.get("llr") is None else f"{r['llr']:+.2f}" + (f" [{b[0]:.2f},{b[1]:.2f}]" if b else "")
        ch = r.get("llr_change_10m")
        body.append((r["name"], Path(r["worktree"]).name, state_text(r), f"{r['games']}/{r.get('target', '?')}", elo, llr,
                     "-" if r.get("games_per_min") is None else f"{r['games_per_min']:.1f}",
                     "-" if r.get("eta_s") is None else fmt_dur(r["eta_s"]),
                     "n/a" if ch is None else f"{ch:+.2f}"))
    widths = [max(len(row[i]) for row in [head] + body) for i in range(len(head))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip() for row in [head] + body)


def queue(args):
    rows, remote = queue_rows()
    if not getattr(args, "all", False):
        # By default only what is live or needs a look; finished and cancelled matches are history.
        hidden = sum(1 for r in rows if r["state"].startswith(("finished", "cancelled")))
        rows = [r for r in rows if not r["state"].startswith(("finished", "cancelled"))]
    else:
        hidden = 0
    if args.json:
        print(json.dumps({"matches": rows, "chess_test_not_shown": remote}, indent=2))
        return
    print(queue_table(rows) if rows else "no live matches in any worktree")
    if hidden:
        print(f"({hidden} finished or cancelled match(es) hidden; --all shows them)")
    for r in rows:
        if r["state"] == "stalled":
            print(f"! {r['name']} ({Path(r['worktree']).name}): {r['note']}")
    if remote:
        print(f"({remote} chess-test match(es) not shown; `sprt.py status` in their worktree lists them)")


EXP_ID = re.compile(r"(\d+)[a-z]?-(.+)")


def experiment_id(name):
    """(experiment id, None) for a match named NUMBER[letter]-SLUG ('0085b-lmr' -> '0085-lmr', a re-run's
    letter dropped), or (None, why not)."""
    m = EXP_ID.fullmatch(name)
    if not m:
        return None, "its name is not NUMBER[letter]-slug"
    return f"{m.group(1)}-{m.group(2)}", None


def recorded_as(exp, meta):
    """Whether research/experiments/ID already holds this match's result (same base and candidate)."""
    try:
        r = json.loads((exp / "result.json").read_text())
        return r["baseline_commit"] == meta["base"] and r["candidate_commit"] == meta["cand"]
    except (OSError, ValueError, KeyError):
        return False


def autorecord_plan(res, meta, ids):
    """What autorecord does with one finished match: ("record", id), ("done", None) (it has its experiment
    already) or ("skip", why)."""
    name = res["name"]
    exp_id, why = experiment_id(name)
    if why:
        return "skip", why
    if len(ids[exp_id]) > 1:
        return "skip", f"ambiguous: {', '.join(ids[exp_id])} all map to {exp_id}"
    exp = ROOT / "research" / "experiments" / exp_id
    if recorded_as(exp, meta):
        return "done", None
    if exp_id != name and exp.exists():  # a re-run (letter dropped) must get a directory of its own
        return "skip", f"research/experiments/{exp_id} already exists; record it by hand under another id"
    if (exp / "result.json").exists():
        return "done", None
    if clash := [f for f in RECORD_FILES if (exp / f).exists()]:
        return "skip", f"research/experiments/{exp_id} already has {', '.join(clash)}"
    if not res["games"]:
        return "skip", "it played no games"
    return "record", exp_id


def autorecord(args):
    """`record` for every finished match of this worktree that has no experiment yet. It never overwrites:
    a match whose experiment directory holds a result, or that could be recorded under two ids, is skipped."""
    names = sorted({p.stem for p in WORK.glob("*.json")} | {p.stem for p in WORK.glob("*.cancelled")})
    ids = {}
    for n in names:
        if (i := experiment_id(n)[0]):
            ids.setdefault(i, []).append(n)
    recorded = already = skipped = 0
    for res in status_many(sorted(p.stem for p in WORK.glob("*.json"))):
        if res["state"] != "FINISHED":
            continue
        name = res["name"]
        action, what = autorecord_plan(res, read_meta(name), ids)
        if action == "done":
            already += 1
        elif action == "skip":
            skipped += 1
            print(f"skip {name}: {what}")
        elif args.dry_run:
            recorded += 1
            print(f"would record {name} -> {what}: {res['verdict']}, {res['games']} games")
        else:
            try:
                record_match(name, what, overwrite=False)
                recorded += 1
            except SystemExit as e:  # one refusal must not stop the others
                skipped += 1
                print(f"skip {name}: {e.code}")
    print(f"{'would record' if args.dry_run else 'recorded'} {recorded}, skipped {skipped}, already recorded {already}")
    if recorded and not args.dry_run:
        print("write hypothesis.md and trace.md by hand, then run research/scripts/catalog.sh")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start")
    s.add_argument("name"), s.add_argument("base"), s.add_argument("cand")
    s.add_argument("--elo0", type=float), s.add_argument("--elo1", type=float)
    s.add_argument("--alpha", type=float, help="default: [sprt] alpha")
    s.add_argument("--beta", type=float, help="default: [sprt] beta (gain test), [sprt.guard] beta (elo0 < 0)")
    s.add_argument("--guard", action="store_true", help="the non-regression guard: bounds [sprt.guard] (-3, 1), beta 0.05")
    s.add_argument("--games", type=int, help="game cap (default: [fastchess] game_cap on bawn, [match] game_cap on chess-test)")
    s.add_argument("--max-games", type=int,
                   help="budget (bawn): stop at N games as 'stopped at budget', resumable with a larger one")
    s.add_argument("--tc", help="time control (default: [match] tc), e.g. 4+0.04 for a quick check")
    s.add_argument("--book", help="an EPD opening book of this match's own instead of the research book (bawn only), "
                                  "e.g. bench/endgame_book.py's endgames; kept in the match's meta and its record")
    s.add_argument("--force", action="store_true")
    s.add_argument("--threads", type=int,
                   help="UCI Threads for both engines (bawn); games at once drop to keep the same cores")
    s.add_argument("--runner", choices=("auto",) + RUNNER_CHOICES, default="bawn",
                   help="which machine plays the match (default bawn; auto: the one with the shorter queue; "
                        "batch: the lab's Proxmox batch slot, a second match at once, see bench/batch.py)")
    s.set_defaults(fn=start)
    s = sub.add_parser("power", help="the power card of an SPRT (nothing is queued)")
    s.add_argument("--elo0", type=float), s.add_argument("--elo1", type=float)
    s.add_argument("--alpha", type=float), s.add_argument("--beta", type=float)
    s.add_argument("--guard", action="store_true")
    s.add_argument("--games", type=int, help="game cap (default: [fastchess] game_cap)")
    s.set_defaults(fn=power)
    s = sub.add_parser("status")
    s.add_argument("names", nargs="*")
    s.set_defaults(fn=status)
    s = sub.add_parser("wait")
    s.add_argument("name")
    s.set_defaults(fn=wait)
    s = sub.add_parser("pause")
    s.add_argument("name")
    s.add_argument("--timeout", type=float, default=120, help="seconds to wait for fastchess to save and exit")
    s.set_defaults(fn=pause)
    s = sub.add_parser("resume")
    s.add_argument("name")
    s.add_argument("--max-games", type=int, help="new budget, above the games already played")
    s.set_defaults(fn=resume)
    s = sub.add_parser("cancel")
    s.add_argument("name")
    s.set_defaults(fn=cancel)
    s = sub.add_parser("record")
    s.add_argument("name"), s.add_argument("id")
    s.add_argument("--reason", help="one line shown in the catalog note")
    s.add_argument("--stopped", action="store_true",
                   help="record a match that was cancelled before it finished, as inconclusive")
    s.set_defaults(fn=record)
    s = sub.add_parser("queue", help="every match on bawn, across all worktrees")
    s.add_argument("--json", action="store_true")
    s.add_argument("--all", action="store_true", help="also list finished and cancelled matches")
    s.set_defaults(fn=queue)
    s = sub.add_parser("autorecord", help="record this worktree's finished matches that have no experiment yet")
    s.add_argument("--dry-run", action="store_true", help="only print what would be recorded")
    s.set_defaults(fn=autorecord)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
