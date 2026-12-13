"""Play an SPRT on a lab batch host (ADR 0028) instead of bawn: `sprt.py start ... --runner batch`.

The batch hosts take static x86_64 binaries only, run them as an unprivileged `batch` user in a capped,
idle-priority slice, and are reached with `tools/batch-pool` (in the lab repo, ~/code/lab). The engines are
built with the musl target (same x86-64-v3 flags as bawn), fastchess is built static with nix, and a small
slice of the opening book is copied over (the full book is 175 MB; the host's disk is shared with VMs).

Both engines of a match always play on the same host, so its Elo is valid on its own; speed-sensitive
changes (nps) belong on bawn's performance cores.

Everything here is a small function with its subprocess calls in `run`, so tests can replace it.
"""
import hashlib
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

HOST = "proxmox"
ADDR = "10.0.0.100"
BATCH_POOL = Path(os.environ.get("BATCH_POOL") or Path.home() / "code" / "lab" / "tools" / "batch-pool" / "batch-pool")
TARGET = "x86_64-unknown-linux-musl"
BOOK_LINES = 20000  # about 1.3 MB; fastchess draws openings from it in random order
REMOTE_HOME = "/home/batch"


def run(*cmd, **kw):
    kw.setdefault("capture_output", True)
    kw.setdefault("text", True)
    return subprocess.run(cmd, **kw)


def build_static(commit, rust_env, checkout, work, rustflags):
    """Static musl release build of `commit`, cached per commit and flags under work/bin-musl. Returns the path."""
    env, rustc = rust_env()
    tag = hashlib.sha256(f"{rustc}\n{rustflags}\n{TARGET}".encode()).hexdigest()[:8]
    out_dir = Path(work) / "bin-musl"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"lemonate-{commit[:12]}-{tag}-musl"
    if out.exists():
        return out
    src = checkout(commit)
    target = Path(work) / "target-musl"
    log = Path(work) / f"build-musl-{commit[:12]}.log"
    env = dict(env, RUSTFLAGS=rustflags + " -C target-feature=+crt-static")
    with open(log, "wb") as lf:
        built = target / TARGET / "release" / "lemonate"
        built.unlink(missing_ok=True)
        r = subprocess.run(["nice", "-n", "10", "cargo", "build", "--release", "--bin", "lemonate", "-j", "4",
                            "--target", TARGET, "--target-dir", str(target)],
                           cwd=src, env=env, stdout=lf, stderr=subprocess.STDOUT)
    shutil.rmtree(src, ignore_errors=True)
    if r.returncode or not built.exists():
        sys.exit(f"musl build of {commit[:12]} failed, see {log}")
    if "uciok" not in run("timeout", "10", str(built), input="uci\nquit\n").stdout:
        sys.exit(f"{commit[:12]} built (musl) but did not answer 'uci'")
    shutil.copy2(built, out.with_suffix(".tmp"))
    out.with_suffix(".tmp").rename(out)
    return out


def ensure_static_fastchess(bench_dir, runner_dir):
    """The pinned fastchess built static (musl) with nix; the out-link is a GC root. Returns its path."""
    link = Path(runner_dir) / "fastchess-static"
    Path(runner_dir).mkdir(parents=True, exist_ok=True)
    r = run("nix-build", str(Path(bench_dir) / "fastchess.nix"), "--arg", "static", "true", "-o", str(link))
    if r.returncode:
        sys.exit(f"cannot build the static fastchess: {r.stderr.strip()[-500:]}")
    exe = Path(r.stdout.strip().splitlines()[-1]) / "bin" / "fastchess"
    if not exe.exists():
        sys.exit(f"static fastchess build has no {exe}")
    return exe


def ssh(script):
    return run("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", f"batch@{ADDR}", script, stdin=subprocess.DEVNULL)


def pool(*args):
    return run(str(BATCH_POOL), *args)


def push(path, name):
    """Copy a static binary to ~/bin/NAME on the host (batch-pool refuses anything not static). Returns NAME."""
    path = Path(path)
    staged = path.parent / name
    if staged != path:
        shutil.copy2(path, staged)
    r = pool("push", HOST, str(staged))
    if r.returncode:
        sys.exit(f"batch-pool push {name} failed: {(r.stderr or r.stdout).strip()[-400:]}")
    return name


def push_book(book, cache_dir):
    """The first BOOK_LINES openings of `book`, copied to the host once (by checksum)."""
    cache_dir = Path(cache_dir)
    small = cache_dir / f"book{BOOK_LINES // 1000}k.epd"
    if not small.exists():
        with open(book) as src, open(small, "w") as dst:
            for _, line in zip(range(BOOK_LINES), src):
                dst.write(line)
    digest = hashlib.sha256(small.read_bytes()).hexdigest()
    have = ssh(f"sha256sum {small.name} 2>/dev/null | cut -d' ' -f1")
    if have.stdout.strip() != digest:
        r = run("scp", "-q", "-o", "BatchMode=yes", str(small), f"batch@{ADDR}:{small.name}")
        if r.returncode:
            sys.exit(f"copying the book to {HOST} failed: {r.stderr.strip()}")
    return f"{REMOTE_HOME}/{small.name}"


def job_name(name):
    return "sprt-" + re.sub(r"[^A-Za-z0-9._-]", "-", name)


def remote_cmd(cand, base, book, rounds, elo0, elo1, alpha, beta, model, tc):
    """fastchess arguments for the batch host (no PGN: the host's disk is shared; `{threads}` is filled in by
    batch-pool). Same openings handling, adjudication and bounds as sprt.fastchess_cmd."""
    return [
        "fastchess-static",
        "-engine", "name=new", f"cmd={REMOTE_HOME}/bin/{cand}", "-engine", "name=old", f"cmd={REMOTE_HOME}/bin/{base}",
        "-each", "proto=uci", f"tc={tc}",
        "-games", "2", "-repeat", "-rounds", str(rounds), "-concurrency", "{threads}",
        "-openings", f"file={book}", "format=epd", "order=random",
        "-resign", "movecount=3", "score=400", "-draw", "movenumber=40", "movecount=8", "score=10",
        "-sprt", f"elo0={elo0}", f"elo1={elo1}", f"alpha={alpha}", f"beta={beta}", f"model={model}",
        "-report", "penta=true", "-ratinginterval", "10",
    ]


def start_job(name, cmd):
    r = pool("start", HOST, job_name(name), "--", *cmd)
    if r.returncode:
        sys.exit(f"batch-pool start failed: {(r.stderr or r.stdout).strip()[-400:]}")


def stop_job(name):
    r = pool("stop", HOST, job_name(name))
    if r.returncode:
        raise RuntimeError(f"batch-pool stop failed: {(r.stderr or r.stdout).strip()[-300:]}")


def remove_job(name):
    pool("rm", HOST, job_name(name))


def health():
    """Read-only look at the host's slot: (load line, jobs listing), for the log of a run."""
    r = pool("status", HOST)
    return r.stdout.strip()


STATE_SCRIPT = (
    "echo '@@STATE'; systemctl --user show batch-{job} -p ActiveState -p SubState -p ExecMainStatus "
    "-p ExecMainExitTimestamp 2>&1; echo '@@LOG'; cat jobs/{job}/log 2>/dev/null"
)


def parse_state(text):
    """(state, rc, exit_ts, log) from STATE_SCRIPT's output. state: 'running', 'done' or 'gone'."""
    head, _, log = text.partition("@@LOG\n")
    props = dict(line.split("=", 1) for line in head.splitlines() if "=" in line)
    active, sub = props.get("ActiveState", ""), props.get("SubState", "")
    if active == "active" and sub == "running":
        return "running", None, None, log
    if sub in ("exited", "failed", "dead") and "ExecMainStatus" in props:
        ts = props.get("ExecMainExitTimestamp", "").strip()
        return "done", int(props.get("ExecMainStatus") or 0), ts, log
    return "gone", None, None, log


def sync(meta):
    """Mirror the remote job into the match's local directory so sprt.py's status/record read it like a
    local match: `started` (written at start), `log`, and `finished` (rc=...) once the job has ended.
    Returns 'running', 'done', or 'unreachable'."""
    d = Path(meta["dir"])
    r = ssh(STATE_SCRIPT.format(job=job_name(meta["name"])))
    if r.returncode == 255 or "@@STATE" not in r.stdout:
        return "unreachable"
    state, rc, ts, log = parse_state(r.stdout.split("@@STATE\n", 1)[1])
    if state == "gone":
        # the unit is not there (host rebooted, or `batch-pool rm`/stop reset it): keep what we have
        (d / "log").write_text(log) if log else None
        return "done" if (d / "finished").exists() else "unreachable"
    (d / "log.tmp").write_text(log)
    (d / "log.tmp").replace(d / "log")
    if state == "done" and not (d / "finished").exists():
        (d / "finished").write_text(f"finished={int(time.time())} rc={rc}\n")
    return state
