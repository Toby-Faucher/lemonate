"""Play an SPRT on a lab batch host (ADR 0028) instead of bawn: `sprt.py start ... --runner batch`.

The batch hosts take static x86_64 binaries only, run them as an unprivileged `batch` user in a capped,
idle-priority slice, and are reached with `tools/batch-pool` (in the lab repo, ~/code/lab). The engines are
built with the musl target (same x86-64-v3 flags as bawn), fastchess is built static with nix, and a small
slice of the opening book is copied over (the full book is 175 MB; the host's disk is shared with VMs).

Both engines of a match always play on the same host, so its Elo is valid on its own; speed-sensitive
changes (nps) belong on bawn's performance cores.

Everything here is a small function with its subprocess calls in `run`, so tests can replace it.
"""
import contextlib
import fcntl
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
PGO_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "pgo-build.sh"


def pgo_enabled(env=None):
    """LEMONATE_PGO=1 builds the engines with scripts/pgo-build.sh (profile-guided) instead of a plain cargo build.
    Off by default: a PGO binary is a different executable, so a match plays PGO against PGO (both sides are built
    the same way) and its speed is judged against a plain build on bawn separately."""
    return (os.environ if env is None else env).get("LEMONATE_PGO", "") not in ("", "0")


def build_cmd(src, built, work, target=None, jobs=4):
    """The command that builds the engine of `src` and leaves it at `built`: plain `cargo build --release` into
    `work` (a cargo target dir), or, with LEMONATE_PGO, scripts/pgo-build.sh run from this checkout of the repo
    (so old commits, which lack the script, can be built too). `target` is a cargo --target triple."""
    if pgo_enabled():
        cmd = ["bash", str(PGO_SCRIPT), "--src", str(src), "--out", str(built), "--work", f"{work}-pgo", "--jobs", str(jobs)]
        return cmd + (["--target", target] if target else [])
    cmd = ["cargo", "build", "--release", "--bin", "lemonate", "-j", str(jobs)]
    return cmd + (["--target", target] if target else []) + ["--target-dir", str(work)]


def run(*cmd, **kw):
    kw.setdefault("capture_output", True)
    kw.setdefault("text", True)
    return subprocess.run(cmd, **kw)


@contextlib.contextmanager
def build_lock(work, name):
    """Held for the whole of a build that uses a shared cargo target directory (`name` names it), up to the
    copy of its binary: otherwise a second `start` in the same worktree can clean or rebuild the target
    between the first one's build and its copy, and the first would keep the other revision's executable."""
    path = Path(work) / f"build-{name}.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"waiting for another {name} build in this worktree to finish ...", flush=True)
            fcntl.flock(f, fcntl.LOCK_EX)
        yield


def content_name(path, prefix, suffix=""):
    """`prefix-HASH10suffix`: a binary's name on a remote host carries its content hash, so a name never
    stands for two different executables and one a running match uses is never overwritten."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return f"{prefix}-{h.hexdigest()[:10]}{suffix}"


def build_static(commit, rust_env, checkout, work, rustflags):
    """Static musl release build of `commit`, cached per commit and flags under work/bin-musl. Returns the path."""
    env, rustc = rust_env()
    pgo = pgo_enabled()
    key = f"{rustc}\n{rustflags}\n{TARGET}" + ("\npgo" if pgo else "")  # default keys (and cached binaries) unchanged
    tag = hashlib.sha256(key.encode()).hexdigest()[:8]
    out_dir = Path(work) / "bin-musl"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"lemonate-{commit[:12]}-{tag}{'-pgo' if pgo else ''}-musl"
    if out.exists():
        return out
    with build_lock(work, "musl"):
        if out.exists():  # built by the start that held the lock before us
            return out
        return _build_static(commit, env, checkout, work, rustflags, out)


def _build_static(commit, env, checkout, work, rustflags, out):
    src = checkout(commit)
    target = Path(work) / "target-musl"
    log = Path(work) / f"build-musl-{commit[:12]}.log"
    env = dict(env, RUSTFLAGS=rustflags + " -C target-feature=+crt-static")
    with open(log, "wb") as lf:
        built = target / TARGET / "release" / "lemonate"
        built.unlink(missing_ok=True)
        r = subprocess.run(["nice", "-n", "10", *build_cmd(src, built, target, TARGET)],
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


TIMEOUT = 90  # seconds: a host that accepts the connection and then stalls must not hang status/wait/cancel


def ssh(script):
    try:
        return run("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=10",
                   "-o", "ServerAliveCountMax=3", f"batch@{ADDR}", script, stdin=subprocess.DEVNULL, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess([], 255, "", "ssh timed out")


def pool(*args):
    return run(str(BATCH_POOL), *args, timeout=TIMEOUT * 4)


def push(path, name):
    """Copy a static binary to ~/bin/NAME on the host (batch-pool refuses anything not static). Returns NAME.
    batch-pool names the remote file after the local one, so it is staged under NAME in a temporary directory
    (the source may be a read-only store path)."""
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        staged = Path(t) / name
        shutil.copy2(path, staged)
        staged.chmod(0o755)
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


def job_name(name, work=""):
    """The remote job's name. Match names are only unique per worktree but the host is shared, so a short
    hash of the worktree's match directory is part of it."""
    ns = hashlib.sha256(str(work).encode()).hexdigest()[:6] if work else "x"
    return f"sprt-{ns}-" + re.sub(r"[^A-Za-z0-9._-]", "-", name)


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


def start_job(job, cmd):
    r = pool("start", HOST, job, "--", *cmd)
    if r.returncode:
        sys.exit(f"batch-pool start failed: {(r.stderr or r.stdout).strip()[-400:]}")


def stop_job(job):
    r = pool("stop", HOST, job)
    if r.returncode:
        raise RuntimeError(f"batch-pool stop failed: {(r.stderr or r.stdout).strip()[-300:]}")


def remove_job(job):
    pool("rm", HOST, job)


def health():
    """Read-only look at the host's slot: (load line, jobs listing), for the log of a run."""
    r = pool("status", HOST)
    return r.stdout.strip()


STATE_SCRIPT = (
    "echo '@@STATE'; systemctl --user show batch-{job} -p LoadState -p ActiveState -p SubState -p ExecMainStatus 2>&1; "
    "echo \"ExitEpoch=$(date -d \"$(systemctl --user show batch-{job} -p ExecMainExitTimestamp --value 2>/dev/null)\" +%s 2>/dev/null)\"; "
    "echo '@@LOG'; cat jobs/{job}/log 2>/dev/null"
)


def parse_state(text):
    """(state, rc, exit_ts, log) from STATE_SCRIPT's output. state: 'running', 'done' or 'gone'."""
    head, _, log = text.partition("@@LOG\n")
    props = dict(line.split("=", 1) for line in head.splitlines() if "=" in line)
    active, sub = props.get("ActiveState", ""), props.get("SubState", "")
    if props.get("LoadState") == "not-found":  # the unit is gone (host rebooted, `batch-pool rm`)
        return "gone", None, None, log
    if active == "active" and sub == "running":
        return "running", None, None, log
    if sub in ("exited", "failed", "dead") and "ExecMainStatus" in props:
        ts = props.get("ExitEpoch", "").strip()
        return "done", int(props.get("ExecMainStatus") or 0), int(ts) if ts.isdigit() else None, log
    return "gone", None, None, log


def sync(meta):
    """Mirror the remote job into the match's local directory so sprt.py's status/record read it like a
    local match: `started` (written at start), `log`, and `finished` (rc=...) once the job has ended.
    Returns 'running', 'done', or 'unreachable'."""
    d = Path(meta["dir"])
    r = ssh(STATE_SCRIPT.format(job=meta["job"]))
    if r.returncode == 255 or "@@STATE" not in r.stdout:
        return "unreachable"
    state, rc, ts, log = parse_state(r.stdout.split("@@STATE\n", 1)[1])
    if log:
        (d / "log.tmp").write_text(log)
        (d / "log.tmp").replace(d / "log")
    if state == "gone":
        # No unit and no way to know how it ended: neither running nor finished. `sprt.py` reads it as
        # STOPPED (cancel it, or record what was played with --stopped).
        return "gone"
    if state == "done" and not (d / "finished").exists():
        (d / "finished").write_text(f"finished={ts or int(time.time())} rc={rc}\n")
    return state
