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
with the research gate and the catalog.

    sprt.py start NAME BASE CAND [--elo0 0] [--elo1 5] [--tc 10+0.1] [--games N] [--max-games N]
                                 [--runner bawn|chess-test|auto]     build, (ship,) queue
    sprt.py status [NAME...]                                          score / LLR / verdict
    sprt.py wait NAME                                                 block until finished (also across a pause)
    sprt.py pause NAME                                                stop a bawn match and free the lock, keeping its games
    sprt.py resume NAME [--max-games N]                               queue a paused, stopped (killed) or budget-stopped match again
    sprt.py cancel NAME                                               stop a queued or running match for good
    sprt.py record NAME ID [--stopped]                                write research/experiments/ID from a finished match
                                                                      (--stopped: a match ended by hand is recorded as inconclusive;
                                                                      a cancelled match always is)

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
    remote = f"/root/engines/{binary.name}"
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


def cutechess_cmd(cand_path, base_path, book, pgn, concurrency, rounds, elo0, elo1, tc=None):
    m, s = RESEARCH["match"], RESEARCH["sprt"]
    return (
        f"cutechess-cli "
        f"-engine name=new cmd={cand_path} proto=uci -engine name=old cmd={base_path} proto=uci "
        f"-each tc={tc or m['tc']} -games 2 -repeat -rounds {rounds} -concurrency {concurrency} "
        f"-openings file={book} format=epd order=random "
        f"-resign movecount=3 score=400 -draw movenumber=40 movecount=8 score=10 "
        f"-sprt elo0={elo0} elo1={elo1} alpha={s['alpha']} beta={s['beta']} -pgnout {pgn}"
    )


def fastchess_cmd(fastchess, cand_path, base_path, book, pgn, rounds, elo0, elo1, tc=None, threads=1):
    """The bawn match: same openings, adjudication and bounds as the cutechess one. Games are played in
    pairs on one opening with colours swapped (-games 2 -repeat), so fastchess scores pairs (pentanomial).
    With threads > 1 both engines get `Threads` and fewer games run at once, so the match still uses
    the same cores (16 threads: 4 games at Threads=4)."""
    m, s = RESEARCH["match"], RESEARCH["sprt"]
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
        "-sprt", f"elo0={elo0}", f"elo1={elo1}", f"alpha={s['alpha']}", f"beta={s['beta']}", f"model={FC['model']}",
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
    if requested in RUNNERS:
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


def start_local(name, b_bin, c_bin, elo0, elo1, rounds, tc, threads=1):
    fastchess, book = ensure_fastchess(), ensure_book()
    rdir = WORK / name
    cmd = fastchess_cmd(str(fastchess), str(c_bin), str(b_bin), str(book), str(rdir / "games.pgn"),
                        rounds, elo0, elo1, tc, threads)
    launch_local(rdir, cmd)
    return {"dir": str(rdir), "fastchess": str(fastchess), "cmd": cmd}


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
    elo0 = args.elo0 if args.elo0 is not None else s["elo0"]
    elo1 = args.elo1 if args.elo1 is not None else s["elo1"]
    cap = (args.games or (FC["game_cap"] if runner == "bawn" else m["game_cap"])) // 2 * 2
    # A budget is not the SPRT's cap: a match that reaches it reads "stopped at budget" and can be resumed
    # with a larger one. Pairs only, so it is even.
    budget = args.max_games // 2 * 2 if args.max_games else None
    if budget is not None:
        if runner != "bawn":
            sys.exit("--max-games needs the bawn runner (a cutechess match cannot be resumed); use --games")
        if budget < 2:
            sys.exit("--max-games must be at least 2")
        if budget >= cap:
            budget = None
    rounds = (budget or cap) // 2
    tc = args.tc or m["tc"]
    threads = args.threads or 1
    if threads < 1 or threads > FC["concurrency"]:
        sys.exit(f"--threads must be between 1 and {FC['concurrency']}")
    if threads > 1 and runner != "bawn":
        sys.exit("--threads needs the bawn runner")
    meta = {"name": args.name, "base": base, "cand": cand, "elo0": elo0, "elo1": elo1, "rounds": rounds,
            "game_cap": cap, "budget": budget, "tc": tc, "runner": runner, "threads": threads}
    if runner == "bawn":
        b_bin, c_bin = build_native(base), build_native(cand)
        meta.update(start_local(args.name, b_bin, c_bin, elo0, elo1, rounds, tc, threads), tool="fastchess",
                    model=FC["model"], queued=int(time.time()))
    else:
        b_bin, c_bin = build(base), build(cand)
        b_remote, c_remote = ship(b_bin), ship(c_bin)
        rdir = f"/root/sprt/{args.name}"
        inner = cutechess_cmd(c_remote, b_remote, m["book"], f"{rdir}/games.pgn", m["concurrency"], rounds,
                              elo0, elo1, tc)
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
    print(f"queued '{args.name}' on {runner}: {base[:7]} -> {cand[:7]}  tc {tc}  bounds [{elo0}, {elo1}]  "
          f"up to {rounds * 2} games" + (f" (budget; SPRT cap {cap})" if budget else ""))


FC_BLOCK = re.compile(r"^Results of new vs old .*?(?=^-{10,}$|\Z)", re.M | re.S)


def parse_fastchess(log):
    """fastchess prints a block every few rounds and one at the end; the last block is the current state.
    The verdict comes from the LLR and its bounds, never from fastchess's closing line: when the game cap
    is reached without a decision, fastchess 1.8.3 still prints "SPRT ... completed - H1 was accepted"."""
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
        if llr >= hi:
            out["verdict"] = "H1"
        elif llr <= lo:
            out["verdict"] = "H0"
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
    s = RESEARCH["sprt"]
    alpha, beta = alpha or s["alpha"], beta or s["beta"]
    out = {"llr_bounds": [round(math.log(beta / (1 - alpha)), 2), round(math.log((1 - beta) / alpha), 2)]}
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
    out.update(penta_stats(penta, meta["elo0"], meta["elo1"]))
    if out["llr"] is not None:
        if out["llr"] >= out["llr_bounds"][1]:
            out["verdict"] = "H1"
        elif out["llr"] <= out["llr_bounds"][0]:
            out["verdict"] = "H0"
    return out


def game_cap(meta):
    """The SPRT's game cap. Older metas have only the rounds fastchess was given."""
    return meta.get("game_cap") or meta["rounds"] * 2


def parse(log, meta):
    if "Results of new vs old" in log:
        return parse_fastchess(log)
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


def read_meta(name, cancelled=False):
    """A match's meta, or None. With `cancelled`, a cancelled match's (NAME.cancelled) is found too."""
    for suffix in (".json", ".cancelled") if cancelled else (".json",):
        mp = WORK / f"{name}{suffix}"
        if mp.exists():
            meta = json.loads(mp.read_text())
            return dict(meta, _cancelled=True) if suffix == ".cancelled" else meta
    return None


def write_meta(meta):
    mp = WORK / f"{meta['name']}.json"
    tmp = mp.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, indent=2))
    tmp.replace(mp)


def status_many(names, cancelled=False):
    """State and parsed score of several matches, using one ssh round trip. With `cancelled`, cancelled
    matches are read too, and one that had not finished reads CANCELLED."""
    metas = {}
    for n in names:
        if (m := read_meta(n, cancelled)) is not None:
            metas[n] = m
    script = ""
    local = {n: m for n, m in metas.items() if m.get("runner") == "bawn"}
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
        if m.get("paused"):
            state = "PAUSED"
        elif fin.exists():
            state = "FAILED" if re.search(r"rc=[1-9]", fin.read_text()) else "FINISHED"
        elif not (d / "started").exists():
            state = "QUEUED"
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
        if n in local and (saved := config_result(meta["dir"], meta)) and saved["games"] > res["games"]:
            # Newer than the log's last block: fastchess saved it when interrupted (pause) or at an autosave.
            res = saved
        res.update({"name": n, "state": head.strip() or "QUEUED", "runner": meta.get("runner", "chess-test")})
        if walls.get(n) is not None:
            res["wall_s"] = walls[n]
        if res["state"] == "FINISHED" and not res["verdict"]:
            budget = meta.get("budget")
            if budget and budget < game_cap(meta) and res["games"] >= budget:
                res["verdict"], res["stopped_at_budget"] = f"stopped at budget ({budget} games)", True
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
    if res["verdict"]:
        line += f"  => {res['verdict']}"
    return line


def status(args):
    names = args.names or [p.stem for p in sorted(WORK.glob("*.json"))]
    for res in status_many(names):
        print(fmt(res))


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


def record(args):
    """Write a finished match into research/experiments/ID in the format the gate produces,
    so research/scripts/catalog.sh can include it. hypothesis.md and trace.md are written by hand."""
    check_name(args.name)
    meta = read_meta(args.name, cancelled=True)
    if meta is None:
        sys.exit(f"no such match: {args.name}")
    res = status_many([args.name], cancelled=True)[0]
    # A cancelled match is recorded as it stood, like --stopped; one cancelled after it finished keeps its verdict.
    stopped = args.stopped or res["state"] == "CANCELLED"
    if res["state"] != "FINISHED" and not stopped:
        sys.exit(f"{args.name} has not finished cleanly ({res['state']}); use --stopped to record it as it stands")
    if not res["games"]:
        sys.exit(f"{args.name} played no games; nothing to record")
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
    if meta.get("tool") == "fastchess":
        sprt.update(tool="fastchess", model=meta.get("model"), tc=meta.get("tc"),
                    bounds=[meta["elo0"], meta["elo1"]], game_cap=game_cap(meta))
        if meta.get("budget"):
            sprt["budget"] = meta["budget"]
    out = ROOT / "research" / "experiments" / args.id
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
        "reason": args.reason or (
            f"stopped by hand at {res['games']} games with no verdict" if stopped else
            f"stopped at its budget of {meta['budget']} games with no verdict" if res.get("stopped_at_budget") else
            f"SPRT bounds [{meta['elo0']}, {meta['elo1']}] run with bench/sprt.py, not research/scripts/gate.sh"),
    }
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    (out / "sprt.json").write_text(json.dumps(sprt, indent=2) + "\n")
    diff = sh("git", "-C", str(ROOT), "diff", meta["base"], meta["cand"])
    (out / "patch.diff").write_text(diff.stdout)
    (out / "baseline_commit").write_text(meta["base"] + "\n")
    print(f"wrote {out.relative_to(ROOT)}: {status}  {fmt(res)}")


def ancestors():
    """This process and its parents: a shell whose command line names the match must survive `cancel`."""
    pids, pid = set(), os.getpid()
    while pid > 1:
        pids.add(pid)
        try:
            pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            break
    return pids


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
    return bool(match_pids(f"sprt/{name}[/ ;]"))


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
    rdir, pattern = Path(meta["dir"]), f"sprt/{args.name}[/ ;]"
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
            str(ensure_book()), str(rdir / "games.pgn"), rounds, meta["elo0"], meta["elo1"], meta.get("tc"),
            meta.get("threads", 1))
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


def cancel(args):
    check_name(args.name)
    meta_path = WORK / f"{args.name}.json"
    if not meta_path.exists():
        sys.exit(f"no such match: {args.name}")
    # Every process of the match (waiting shell, flock, fastchess or cutechess) carries its directory name.
    meta = json.loads(meta_path.read_text())
    pattern = f"sprt/{args.name}[/ ;]"
    if meta.get("runner") == "bawn":
        for pid in match_pids(pattern):
            try:
                os.kill(pid, 15)
            except ProcessLookupError:
                pass
        time.sleep(1)
        left = str(len(match_pids(pattern)))
    else:
        r = sh("ssh", HOST, f"pkill -f '{pattern}'; sleep 1; pgrep -f '{pattern}' | wc -l")
        if r.returncode:
            sys.exit(f"could not reach {HOST} to cancel '{args.name}' ({r.stderr.strip() or r.returncode}); it may still be running")
        left = r.stdout.strip()
    if left not in ("0", ""):
        sys.exit(f"'{args.name}' still has {left} processes after the kill; not marked cancelled")
    meta_path.rename(WORK / f"{args.name}.cancelled")
    print(f"cancelled '{args.name}' ({left} processes left)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start")
    s.add_argument("name"), s.add_argument("base"), s.add_argument("cand")
    s.add_argument("--elo0", type=float), s.add_argument("--elo1", type=float)
    s.add_argument("--games", type=int, help="game cap (default: [fastchess] game_cap on bawn, [match] game_cap on chess-test)")
    s.add_argument("--max-games", type=int,
                   help="budget (bawn): stop at N games as 'stopped at budget', resumable with a larger one")
    s.add_argument("--tc", help="time control (default: [match] tc), e.g. 4+0.04 for a quick check")
    s.add_argument("--force", action="store_true")
    s.add_argument("--threads", type=int,
                   help="UCI Threads for both engines (bawn); games at once drop to keep the same cores")
    s.add_argument("--runner", choices=("auto",) + RUNNERS, default="bawn",
                   help="which machine plays the match (default bawn; auto: the one with the shorter queue)")
    s.set_defaults(fn=start)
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
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
