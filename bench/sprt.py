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

    sprt.py start NAME BASE CAND [--elo0 0] [--elo1 5] [--tc 10+0.1] [--games N] [--runner bawn|chess-test|auto]
                                                                      build, (ship,) queue
    sprt.py status [NAME...]                                          score / LLR / verdict
    sprt.py wait NAME                                                 block until finished
    sprt.py cancel NAME                                               stop a queued or running match
    sprt.py record NAME ID [--stopped]                                write research/experiments/ID from a finished match
                                                                      (--stopped: a match ended by hand is recorded as inconclusive)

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
LOCAL_LOCK = CACHE / "lemonate-sprt.lock"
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


def fastchess_cmd(fastchess, cand_path, base_path, book, pgn, rounds, elo0, elo1, tc=None):
    """The bawn match: same openings, adjudication and bounds as the cutechess one. Games are played in
    pairs on one opening with colours swapped (-games 2 -repeat), so fastchess scores pairs (pentanomial)."""
    m, s = RESEARCH["match"], RESEARCH["sprt"]
    return [
        fastchess,
        "-engine", "name=new", f"cmd={cand_path}", "-engine", "name=old", f"cmd={base_path}",
        "-each", "proto=uci", f"tc={tc or m['tc']}",
        "-games", "2", "-repeat", "-rounds", str(rounds), "-concurrency", str(FC["concurrency"]),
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


def local_script(rdir, cmd, lock=LOCAL_LOCK, cpus=None):
    """Shell script for a detached local match. It waits on the machine-wide lock; `started` is written
    only once the lock is held, so a match still waiting its turn reads as queued."""
    cpus = cpus or FC["cpus"]
    q = shlex.quote(str(rdir))
    match = f"taskset -c {cpus} nice -n 10 {shlex.join(cmd)}"
    inner = f"echo started=$(date +%s) > started; {match} > log 2>&1"
    return (f"rm -rf {q}; mkdir -p {q}; cd {q}; "
            f"flock {shlex.quote(str(lock))} bash -c {shlex.quote(inner)}; "
            f"rc=$?; echo finished=$(date +%s) rc=$rc > finished")


def start_local(name, b_bin, c_bin, elo0, elo1, rounds, tc):
    fastchess, book = ensure_fastchess(), ensure_book()
    rdir = WORK / name
    cmd = fastchess_cmd(str(fastchess), str(c_bin), str(b_bin), str(book), str(rdir / "games.pgn"),
                        rounds, elo0, elo1, tc)
    LOCAL_LOCK.parent.mkdir(parents=True, exist_ok=True)
    subprocess.Popen(["setsid", "nohup", "bash", "-c", local_script(rdir, cmd)], stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    return str(rdir)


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
    cap = FC["game_cap"] if runner == "bawn" else m["game_cap"]
    rounds = (args.games or cap) // 2
    tc = args.tc or m["tc"]
    meta = {"name": args.name, "base": base, "cand": cand, "elo0": elo0, "elo1": elo1, "rounds": rounds,
            "tc": tc, "runner": runner}
    if runner == "bawn":
        b_bin, c_bin = build_native(base), build_native(cand)
        meta.update(dir=start_local(args.name, b_bin, c_bin, elo0, elo1, rounds, tc), tool="fastchess",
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
          f"up to {rounds * 2} games")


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


def status_many(names):
    """State and parsed score of several matches, using one ssh round trip."""
    metas = {}
    for n in names:
        mp = WORK / f"{n}.json"
        if mp.exists():
            metas[n] = json.loads(mp.read_text())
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
        if fin.exists():
            state = "FAILED" if re.search(r"rc=[1-9]", fin.read_text()) else "FINISHED"
        else:
            state = "RUNNING" if (d / "started").exists() else "QUEUED"
        log = (d / "log").read_text(errors="replace") if (d / "log").exists() else ""
        chunks[n] = f"{state}\n{log}"
        walls[n] = wall_seconds(d)
    if script:
        r = sh("ssh", HOST, script)
        if r.returncode:  # a down machine must not read as QUEUED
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
        head, _, log = chunks.get(n, "").partition("\n")
        res = parse(log, metas[n])
        res.update({"name": n, "state": head.strip() or "QUEUED", "runner": metas[n].get("runner", "chess-test")})
        if walls.get(n) is not None:
            res["wall_s"] = walls[n]
        if res["state"] == "FINISHED" and not res["verdict"]:
            res["verdict"] = "inconclusive (game cap reached)" if res["games"] else "no games played"
        if res["state"] == "FAILED" and not res["verdict"]:
            res["verdict"] = "match process failed"
        results.append(res)
    return results


def wall_seconds(d):
    """Seconds from holding the lock to finishing (or to now, while it plays); None while queued."""
    try:
        started = int(re.search(r"started=(\d+)", (d / "started").read_text()).group(1))
    except (OSError, AttributeError):
        return None
    try:
        finished = int(re.search(r"finished=(\d+)", (d / "finished").read_text()).group(1))
    except (OSError, AttributeError):
        finished = int(time.time())
    return finished - started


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
    down = 0
    while True:
        res = status_one(args.name)
        if res["state"] == "unknown":  # cancelled (meta renamed) or never started
            sys.exit(f"{args.name}: no such match (cancelled?)")
        if res["state"] in ("FINISHED", "FAILED"):
            print(fmt(res))
            sys.exit(0 if res["state"] == "FINISHED" else 1)
        down = down + 1 if res["state"] == "UNREACHABLE" else 0
        if down >= 5:
            sys.exit(f"{args.name}: match machine unreachable for 5 checks in a row")
        time.sleep(60)


def record(args):
    """Write a finished match into research/experiments/ID in the format the gate produces,
    so research/scripts/catalog.sh can include it. hypothesis.md and trace.md are written by hand."""
    check_name(args.name)
    meta_path = WORK / f"{args.name}.json"
    if not meta_path.exists():
        sys.exit(f"no such match: {args.name}")
    meta = json.loads(meta_path.read_text())
    res = status_one(args.name)
    if res["state"] != "FINISHED" and not args.stopped:
        sys.exit(f"{args.name} has not finished cleanly ({res['state']}); use --stopped to record it as it stands")
    if not res["games"]:
        sys.exit(f"{args.name} played no games; nothing to record")
    verdict = "" if args.stopped else (res["verdict"] or "")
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
                    bounds=[meta["elo0"], meta["elo1"]], game_cap=meta["rounds"] * 2)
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
            f"stopped by hand at {res['games']} games with no verdict" if args.stopped else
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
    s.add_argument("--tc", help="time control (default: [match] tc), e.g. 4+0.04 for a quick check")
    s.add_argument("--force", action="store_true")
    s.add_argument("--runner", choices=("auto",) + RUNNERS, default="bawn",
                   help="which machine plays the match (default bawn; auto: the one with the shorter queue)")
    s.set_defaults(fn=start)
    s = sub.add_parser("status")
    s.add_argument("names", nargs="*")
    s.set_defaults(fn=status)
    s = sub.add_parser("wait")
    s.add_argument("name")
    s.set_defaults(fn=wait)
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
