#!/usr/bin/env python3
"""Lemonate benchmark tracker.

Builds every src-changing commit with a pinned Rust toolchain (native cargo; the podman image
with --builder podman), times each binary on a pinned CPU core with a fixed search suite over UCI, and stores one row per commit in
bench/history.jsonl. `report` turns that into an HTML "world record progression" page.

    bench.py doctor                 check the toolchain (or podman), CPU pinning, noise
    bench.py history [--limit N]    build + measure every commit that is not measured yet
    bench.py run REV [REV...]       measure specific revisions (use WORKTREE for the checkout)
    bench.py compare A B            interleaved A/B with a bootstrap confidence interval
    bench.py check [REV]            pre-push gate: REV vs its main base on many cores, pass/regress
    bench.py checks [REV]           stored check results (git notes) along the history
    bench.py sts [REV...]           STS score at fixed nodes (git notes, refs/notes/sts)
    bench.py sts-log [REV]          stored STS scores along the history
    bench.py list                   print the record progression in the terminal
    bench.py report                 write bench/report.html

Python stdlib only.
"""
import argparse
import hashlib
import io
import json
import math
import os
import platform
import queue
import random
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
WORK = BENCH / ".work"
HISTORY = BENCH / "history.jsonl"
ANCHOR = BENCH / "anchor.json"  # the podman series
ANCHOR_NATIVE = BENCH / "anchor-native.json"
SUITE = BENCH / "suite.epd"
ELO_FILE = BENCH / "elo.jsonl"
CONFIG = json.loads((BENCH / "config.json").read_text())

# Bump when a harness change makes older rows untrustworthy.
# v2: commits whose library has the uci module but whose main.rs is not the UCI front-end are
#     built with the canonical one.
# v3: every build now starts with `cargo clean -p lemonate`. Before, a shared target dir plus
#     `git archive` mtimes (the commit date) let Cargo decide an older commit was "fresh" and
#     reuse the previous commit's binary, so v1/v2 results may belong to the wrong source.
HARNESS = 3
UCI_MAIN = "use lemonate::uci::UciEngine;\n\nfn main() {\n    let mut engine = UciEngine::new();\n    engine.run();\n}\n"

# A new version only counts as a record if it beats the standing one by at least this many
# percent. Timings repeat to within ~1%, so smaller "wins" are noise. Node counts are
# deterministic, so any reduction is real.
RECORD_MIN_PCT = {"ttd_ms": 1.5, "ttd_light_ms": 3.0, "nps": 1.5, "nodes": 0.0}
# Elo is a difference, not a ratio. A new Elo record must beat the standing one by more than the
# two measurements' combined error (their 95% half-widths added in quadrature), so a gain that
# could be noise is not crowned. Head-to-head SPRT results are the better evidence for small gains.
ELO_SIGNIFICANT = True

# Metric name -> (label, unit, lower_is_better)
METRICS = {
    "ttd_ms": ("Time to depth 12", "ms", True),
    "ttd_light_ms": ("Time to depth 7", "ms", True),
    "nps": ("Nodes per second", "nps", False),
    "nodes": ("Nodes to depth", "nodes", True),
    "elo": ("Elo vs Stockfish", "Elo", False),
}


# ----------------------------------------------------------------------------- git


def git(*args, text=True, check=True):
    r = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=text)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout


def needs_uci_overlay(commit):
    """True if the library has a uci module but src/main.rs is some other front-end."""
    if not git("ls-tree", "--name-only", commit, "--", "src/uci", check=False).strip():
        return False
    return "UciEngine" not in git("show", f"{commit}:src/main.rs", check=False)


# Paths whose content is compiled into the binary. `nets` holds the NNUE net that src/nnue embeds with
# include_bytes!: two commits with the same src/ but different nets build different engines. Commits
# without a `nets` folder hash as before.
BINARY_PATHS = ("src", "nets", "Cargo.toml", "Cargo.lock", "build.rs", ".cargo", "rust-toolchain.toml",
                "rust-toolchain")


def src_hash(commit):
    """Hash of everything that can change the compiled binary. Doc-only commits share it."""
    tree = git("ls-tree", commit, "--", *BINARY_PATHS, check=False)
    if needs_uci_overlay(commit):
        tree += "|uci-main-overlay-v1"
    return hashlib.sha1(tree.encode()).hexdigest()[:16]


def list_commits(rev):
    fmt = "%H%x1f%at%x1f%an%x1f%s"
    out = git("log", "--reverse", "--topo-order", f"--format={fmt}", rev)
    rows = []
    for line in out.splitlines():
        h, at, author, subject = line.split("\x1f", 3)
        rows.append({"commit": h, "short": h[:7], "ts": int(at), "author": author, "subject": subject})
    return rows


def resolve(rev):
    return git("rev-parse", "--verify", rev + "^{commit}").strip()


# ----------------------------------------------------------------------------- build


class Builder:
    """Where `history`, `run` and `compare` get their binaries.

    native (the default): the local cargo, pinned through rustup to `native_toolchain` in config.json so a
    long series is not split by a rust-toolchain.toml bump; one build per `build_cpus` core, `-j 1`,
    pinned with taskset. podman: the original setup, the pinned image in `image`. Each is its own series
    in history.jsonl (the build identity is part of the `cfg` hash), with its own anchor, because their
    absolute times are not comparable.
    """

    def __init__(self, kind=None):
        self.kind = kind or CONFIG.get("builder", "native")
        if self.kind == "podman":
            if not shutil.which("podman"):
                sys.exit("podman not found; build natively instead (--builder native, the default)")
            self.ident, self.env, self.bindir = CONFIG["image"], None, WORK / "bin"
        else:
            self.env, rustc = rust_env(CONFIG.get("native_toolchain"))
            self.ident, self.bindir = f"native {rustc}", native_bin_dir(rustc)
        self.cfg = suite_hash(self.ident)
        self.anchor_file = ANCHOR if self.kind == "podman" else ANCHOR_NATIVE
        for d in (self.bindir, WORK / "src", WORK / "logs"):
            d.mkdir(parents=True, exist_ok=True)
        if self.kind == "podman":
            # Binaries are cached by source hash only, so a changed image or rustflags would silently reuse
            # binaries built the old way and mix two build settings in one history.
            stamp = self.bindir / ".buildenv"
            env = hashlib.sha1(f"{CONFIG['image']}\n{CONFIG['rustflags']}".encode()).hexdigest()
            if not stamp.exists():
                stamp.write_text(env)
            elif stamp.read_text() != env:
                sys.exit(f"build image or rustflags changed since {self.bindir} was filled; "
                         f"delete that folder (and bench/anchor.json) to rebuild with the new settings")

    def bin(self, sh):
        return self.bindir / sh

    def failed(self, sh):
        return (self.bindir / (sh + ".fail")).exists()

    def forget_failure(self, sh):
        (self.bindir / (sh + ".fail")).unlink(missing_ok=True)

    def build(self, jobs):
        """jobs: list of (srchash, commit_or_None, prepared_dir_or_None). Builds what is not cached and has
        not failed before, one per core in `build_cpus`."""
        todo = [j for j in jobs if not self.bin(j[0]).exists() and not self.failed(j[0])]
        if not todo:
            return
        print(f"building {len(todo)} binaries ({self.ident}) on {len(CONFIG['build_cpus'])} cores", flush=True)
        if self.kind == "podman":
            podman_build_many(todo, self)
            return
        sides = [{"rev": (c or sh)[:7], "short": (c or sh)[:11], "srchash": sh, "commit": c, "dir": d}
                 for sh, c, d in todo]
        native_build_many(sides, self.env, self.bindir, cpus=CONFIG["build_cpus"], jobs=1, slot_prefix="h")

    def anchor(self):
        """The drift reference of this series, or None. A native anchor from another toolchain is ignored."""
        if not self.anchor_file.exists():
            return None
        a = json.loads(self.anchor_file.read_text())
        return a if self.kind == "podman" or a.get("cfg") == self.cfg else None


def extract_commit(commit, dest):
    dest.mkdir(parents=True, exist_ok=True)
    # Read the whole archive first: streaming it through tarfile stops at the end-of-archive
    # marker and leaves `git archive` blocked on a full pipe, which hung the build step.
    data = subprocess.run(["git", "-C", str(ROOT), "archive", commit], capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tf:
        tf.extractall(dest, filter="data")


def snapshot_worktree():
    """Copy the current working tree (tracked + untracked, minus ignored) and hash it."""
    files = git("ls-files", "-co", "--exclude-standard", "-z").split("\0")
    files = sorted(f for f in files if f and (ROOT / f).is_file())
    h = hashlib.sha1()
    for f in files:
        if f.split("/", 1)[0] in BINARY_PATHS:
            h.update(f.encode())
            h.update((ROOT / f).read_bytes())
    sh = "wip-" + h.hexdigest()[:12]
    dest = WORK / "src" / sh
    if dest.exists():
        shutil.rmtree(dest)
    for f in files:
        t = dest / f
        t.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, t)
    return sh, dest


def podman_build(sh, srcdir, cpu, slot, bindir):
    """Build in the pinned image on one CPU. Returns True on success."""
    out = bindir / sh
    if out.exists():
        return True
    log = WORK / "logs" / f"{sh}.log"
    script = (
        f"set -e; T='taskset -c {cpu}'; $T cargo clean -p lemonate --release 2>&1 || true; "
        # A commit without a `lemonate` bin target still builds as a library; never let the
        # copy below pick up a binary left over from the previous commit in this slot.
        "rm -f /target/release/lemonate; "
        "$T cargo build --release --bin lemonate 2>&1 || $T cargo build --release 2>&1; "
        f"cp /target/release/lemonate /out/{sh}.tmp && mv /out/{sh}.tmp /out/{sh}"
    )
    cmd = [
        # Rootless podman has no cpuset cgroup controller, so pin with taskset inside the container.
        "podman", "run", "--rm",
        "-e", "CARGO_HOME=/cargo", "-e", "CARGO_TARGET_DIR=/target", "-e", "CARGO_INCREMENTAL=0",
        "-e", "CARGO_TERM_COLOR=never", "-e", f"RUSTFLAGS={CONFIG['rustflags']}",
        "-v", "lemonate-bench-cargo:/cargo", "-v", f"lemonate-bench-target-{slot}:/target",
        "-v", f"{srcdir}:/src", "-v", f"{bindir}:/out", "-w", "/src",
        CONFIG["image"], "sh", "-c", script,
    ]
    with open(log, "wb") as lf:
        r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
    if r.returncode != 0 or not out.exists():
        (bindir / (sh + ".fail")).write_text(f"build failed, see {log}\n")
        return False
    out.chmod(0o755)
    return True


def podman_build_many(todo, builder):
    """Parallel container builds, one per core in `build_cpus`."""
    cpus = CONFIG["build_cpus"]
    slots = queue.Queue()
    for i, c in enumerate(cpus):
        slots.put((i, c))
    done = [0]
    lock = threading.Lock()

    def work(job):
        sh, commit, prepared = job
        slot, cpu = slots.get()
        try:
            if prepared is None:
                d = WORK / "src" / f"{sh}"
                if d.exists():
                    shutil.rmtree(d)
                extract_commit(commit, d)
                if needs_uci_overlay(commit):
                    (d / "src" / "main.rs").write_text(UCI_MAIN)
            else:
                d = prepared
            t0 = time.time()
            ok = podman_build(sh, d, cpu, slot, builder.bindir)
            shutil.rmtree(d, ignore_errors=True)
            with lock:
                done[0] += 1
                print(f"  build [{done[0]}/{len(todo)}] {sh} {'ok' if ok else 'FAILED'} ({time.time() - t0:.0f}s)",
                      flush=True)
        finally:
            slots.put((slot, cpu))

    with ThreadPoolExecutor(max_workers=len(cpus)) as ex:
        list(ex.map(work, todo))


# ----------------------------------------------------------------------------- engine


class Engine:
    def __init__(self, path, cpu):
        self.proc = subprocess.Popen(
            ["taskset", "-c", str(cpu), str(path)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
        )
        self.q = queue.Queue()
        self.error = None  # why the last search or setup did not count, or None
        self._go = None
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        for line in self.proc.stdout:
            self.q.put(line.rstrip("\n"))
        self.q.put(None)

    def send(self, s):
        try:
            self.proc.stdin.write(s + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError):
            pass

    def read_until(self, prefix, timeout):
        """Lines up to and including the first starting with prefix, or None on timeout/exit."""
        end = time.perf_counter() + timeout
        lines = []
        while True:
            left = end - time.perf_counter()
            if left <= 0:
                return None
            try:
                line = self.q.get(timeout=left)
            except queue.Empty:
                return None
            if line is None:
                return None
            lines.append(line)
            if line.startswith(prefix):
                return lines

    def handshake(self):
        self.send("uci")
        if self.read_until("uciok", 15) is None:
            return False
        self.send("isready")
        return self.read_until("readyok", 15) is not None

    def prepare(self, fen):
        """Fresh game and position, ready for `go`. Split from `go` so two engines can start together."""
        self.send("ucinewgame")
        self.send(f"position fen {fen}")
        self.send("isready")
        self._t0 = None
        self.error = None
        lines = self.read_until("readyok", 10)
        if lines is None:
            self.error = "no readyok after the position"
            return False
        if err := setup_error(lines):  # the engine refused the FEN and kept the previous position
            self.error = err
            return False
        return True

    def go(self, go):
        self._t0 = time.perf_counter()
        self._go = go
        self.send(go)

    def finish(self, cap):
        """The search started by `go`, or None. `cap` seconds counts from the `go`, not from this call, so the
        second of two engines started together does not get a fresh timeout after waiting for the first."""
        if self._t0 is None:
            return None
        lines = self.read_until("bestmove", max(0.0, cap - (time.perf_counter() - self._t0)))
        if lines is None:
            self.error = f"no bestmove within {cap:g} s"
            self.send("stop")
            return None
        info = parse_info(lines)
        info["wall_ms"] = (time.perf_counter() - self._t0) * 1000
        info["bestmove"] = lines[-1].split()[1] if len(lines[-1].split()) > 1 else "?"
        return self._valid(info, lines)

    def _valid(self, info, lines):
        """`info`, or None (with `error` saying why) when the search did not count: a setup error, or one that
        stopped short of its depth (`go depth N` answered at depth 3 after an early bestmove is not a depth-N
        time) or searched no nodes. A forced mate may end a search early and is accepted."""
        self.error = setup_error(lines) or incomplete_search(self._go, info, lines)
        return None if self.error else info

    def search(self, fen, go, cap):
        """Returns dict(wall_ms, nodes, depth, bestmove) or None if it did not finish in `cap` s."""
        self.send("ucinewgame")
        self.send("isready")
        if self.read_until("readyok", 10) is None:
            return None
        self.send(f"position fen {fen}")
        t0 = time.perf_counter()
        self._go = go
        self.send(go)
        lines = self.read_until("bestmove", cap)
        wall = (time.perf_counter() - t0) * 1000
        if lines is None:
            self.error = f"no bestmove within {cap:g} s"
            self.send("stop")
            return None
        info = parse_info(lines)
        info["wall_ms"] = wall
        info["bestmove"] = lines[-1].split()[1] if len(lines[-1].split()) > 1 else "?"
        return self._valid(info, lines)

    def cpu_ms(self):
        """CPU time the engine process has used, including its finished search threads. Unlike wall
        time it does not grow while another process has the core, so a busy machine adds no bias."""
        f = Path(f"/proc/{self.proc.pid}/stat").read_text().rsplit(")", 1)[1].split()
        return (int(f[11]) + int(f[12])) * 1000 / os.sysconf("SC_CLK_TCK")  # utime + stime

    def close(self):
        self.send("quit")
        try:
            self.proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def parse_info(lines):
    """Last `info` line that carries a node count."""
    best = {"nodes": 0, "depth": 0}
    for line in lines:
        if not line.startswith("info"):
            continue
        t = line.split()
        d = {}
        for k in ("depth", "nodes"):
            if k in t:
                try:
                    d[k] = int(t[t.index(k) + 1])
                except (ValueError, IndexError):
                    pass
        if "nodes" in d:
            best.update(d)
    return best


def setup_error(lines):
    """The engine's `info string error ...` line (it rejected a FEN or option and carried on), or None."""
    return next((l for l in lines if l.startswith("info string error")), None)


def ended_in_mate(lines):
    """Whether the last `info` line that carries a node count reports a mate score."""
    last = [l.split() for l in lines if l.startswith("info") and " nodes " in l + " "]
    return bool(last) and "score" in last[-1] and last[-1][last[-1].index("score") + 1:][:1] == ["mate"]


def incomplete_search(go, info, lines):
    """Why a finished `go depth N` / `go movetime T` search does not count as one (a message), or None.
    `go nodes` searches (STS) are only checked for a setup error."""
    if not go or go.startswith("go nodes"):
        return None
    if info["nodes"] <= 0:
        return "the search reported no nodes (book move, or bestmove before any info)"
    m = re.fullmatch(r"go depth (\d+)", go)
    if m and info["depth"] < int(m.group(1)) and not ended_in_mate(lines):
        return f"`{go}` ended at depth {info['depth']}"
    return None


def load_suite():
    positions = []
    for line in SUITE.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fen, _, opt = line.partition(";")
        depth = CONFIG["depth"]
        if "d=" in opt:
            depth = int(opt.split("d=")[1].split()[0])
        positions.append((fen.strip(), depth))
    return positions


def suite_hash(build=None):
    """The series a history row belongs to: suite, settings and build identity (`build`: the podman image,
    or "native <rustc --version>"). Defaults to the image, which keeps the podman rows' hash."""
    cfg = {k: CONFIG[k] for k in ("depth", "movetime_ms", "passes", "nps_passes", "rustflags")}
    cfg["image"] = build or CONFIG["image"]
    blob = SUITE.read_bytes() + json.dumps(cfg, sort_keys=True).encode()
    return hashlib.sha1(blob).hexdigest()[:10]


def depth_pass(eng, positions, cap, depth_override=None):
    """One full suite pass. Returns (per_pos_ms list, nodes list, bestmoves, dnf_count)."""
    times, nodes, moves, dnf = [], [], [], 0
    for fen, depth in positions:
        depth = depth_override or depth
        r = eng.search(fen, f"go depth {depth}", cap)
        if r is None:
            dnf += 1
            times.append(cap * 1000.0)
            nodes.append(0)
            moves.append("dnf")
            # the engine may be wedged (old builds ignored `stop`): caller restarts it
            return times, nodes, moves, dnf
        times.append(r["wall_ms"])
        nodes.append(r["nodes"])
        moves.append(r["bestmove"])
    return times, nodes, moves, dnf


def measure_binary(path, label=""):
    """Full measurement of one binary. Returns a metrics dict with a `status`."""
    cpu, cap = CONFIG["measure_cpu"], CONFIG["cap_s"]
    positions = load_suite()
    eng = Engine(path, cpu)
    if not eng.handshake():
        eng.close()
        return {"status": "no-uci"}
    try:
        # Warm-up: lazy tables, page faults, CPU ramp. Not recorded.
        for fen, _ in positions[:3]:
            eng.search(fen, "go depth 5", 10)
        # Shallow category first: every engine that can search at all should finish it.
        light = []
        for _ in range(CONFIG["passes"]):
            times, _n, _m, d = depth_pass(eng, positions, cap, CONFIG["depth_light"])
            if d:
                err = eng.error
                eng.close()
                return {"status": "dnf", "dnf": d, **({"error": err} if err else {})}
            light.append(sum(times))
        pass_totals, pass_pos, node_sets, move_sets, dnf = [], [], [], [], 0
        for _ in range(CONFIG["passes"]):
            times, nodes, moves, d = depth_pass(eng, positions, cap)
            if d:
                dnf = d
                break
            pass_totals.append(sum(times))
            pass_pos.append(times)
            node_sets.append(nodes)
            move_sets.append(moves)
        if dnf:  # too slow for the main category: restart the engine, it may be wedged
            eng.close()
            eng = Engine(path, cpu)
            eng.handshake()
        # Fixed-time pass for raw speed, independent of search strength.
        nps_runs = []
        for _ in range(CONFIG["nps_passes"]):
            tot_nodes, tot_ms = 0, 0.0
            for fen, _d in positions:
                r = eng.search(fen, f"go movetime {CONFIG['movetime_ms']}", 10)
                if r is None:  # a pass with a missing search would measure something else: not recorded
                    err = eng.error
                    eng.close()
                    return {"status": "crash", "error": err or "a fixed-time search did not finish"}
                tot_nodes += r["nodes"]
                tot_ms += r["wall_ms"]
            nps_runs.append(tot_nodes / (tot_ms / 1000) if tot_ms else 0)
        eng.close()
    except Exception as e:  # engine crashed mid-run
        eng.close()
        return {"status": "crash", "error": str(e)}

    out = {
        "status": "ok",
        "ttd_light_ms": round(min(light), 2),
        "nps": round(statistics.median(nps_runs)),
        "passes": CONFIG["passes"],
    }
    if dnf:
        out.update({"dnf": dnf, "ttd_ms": None, "nodes": None, "deterministic": True})
        return out
    best_per_pos = [min(p[i] for p in pass_pos) for i in range(len(positions))]
    out.update({
        "ttd_ms": round(sum(best_per_pos), 2),
        "ttd_med_ms": round(statistics.median(pass_totals), 2),
        "noise_pct": round((max(pass_totals) - min(pass_totals)) / min(pass_totals) * 100, 2),
        "nodes": sum(node_sets[0]),
        "deterministic": all(n == node_sets[0] for n in node_sets) and all(m == move_sets[0] for m in move_sets),
        "per_position_ms": [round(x, 2) for x in best_per_pos],
        "bestmoves": move_sets[0],
    })
    return out


# ----------------------------------------------------------------------------- history


def stale(row):
    """Rows that should be measured again: failed builds, and verdicts from an older harness."""
    if row.get("status") in (None, "build-failed"):
        return True
    return row.get("h", 1) < HARNESS


def read_history():
    if not HISTORY.exists():
        return []
    return [json.loads(l) for l in HISTORY.read_text().splitlines() if l.strip()]


def append_history(row):
    with open(HISTORY, "a") as f:
        f.write(json.dumps(row, separators=(",", ":")) + "\n")


def env_info(builder=None):
    cpu = "?"
    try:
        for l in open("/proc/cpuinfo"):
            if l.startswith("model name"):
                cpu = l.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    gov = "?"
    try:
        gov = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip()
    except OSError:
        pass
    return {
        "host": platform.node(), "cpu": cpu, "governor": gov, "kernel": platform.release(),
        "image": builder.ident if builder else CONFIG["image"], "builder": builder.kind if builder else None,
        "load1": round(os.getloadavg()[0], 2), "pinned_cpu": CONFIG["measure_cpu"],
    }


def series_rows(rows):
    """The rows of one series (same `cfg`): the one the newest row belongs to. Rows from another build
    setup or suite are not comparable, so `list` and `report` never mix them."""
    if not rows:
        return []
    cfg = rows[-1].get("cfg")
    return [r for r in rows if r.get("cfg") == cfg]


def anchor_for(cfg):
    """The anchor of a series, for the report."""
    for f in (ANCHOR_NATIVE, ANCHOR):
        if f.exists():
            a = json.loads(f.read_text())
            if f == ANCHOR or a.get("cfg") == cfg:
                return a
    return None


def normalise(m, drift):
    """Add the drift-corrected fields to a measurement. `drift` > 1 means the machine is faster
    now than when the anchor was calibrated, so raw times are too short and raw nps too high:
    scale both back to the calibration machine."""
    m["ttd_light_norm_ms"] = round(m["ttd_light_ms"] * drift, 2)
    if m.get("ttd_ms"):
        m["ttd_norm_ms"] = round(m["ttd_ms"] * drift, 2)
    m["nps_norm"] = round(m["nps"] / drift)


def measure_anchor(builder):
    """Re-time the anchor binary to correct for machine drift between sessions."""
    a = builder.anchor()
    if a is None:
        return 1.0
    p = builder.bin(a["srchash"])
    if not p.exists() and a.get("commit"):  # a native anchor names its commit, so it can be rebuilt
        builder.build([(a["srchash"], a["commit"], None)])
    if not p.exists():
        print(f"warning: anchor binary {a['srchash']} is missing; rows are not drift-corrected", file=sys.stderr)
        return 1.0
    m = measure_binary(p)
    if m["status"] != "ok" or not m.get("ttd_ms"):
        print(f"warning: anchor measurement failed ({m.get('status')}); rows are not drift-corrected", file=sys.stderr)
        return 1.0
    return a["ttd_ms"] / m["ttd_ms"]  # >1 means the machine is currently faster than at calibration


def set_anchor(builder, entry, m):
    """The first good measurement of a series becomes its anchor. Only a commit can be one: its binary
    must be rebuildable."""
    if builder.anchor() is None and entry["commit"] != "WORKTREE" and m.get("status") == "ok" and m.get("ttd_ms"):
        builder.anchor_file.write_text(json.dumps({
            "srchash": entry["srchash"], "commit": entry["commit"], "cfg": builder.cfg, "build": builder.ident,
            "ttd_ms": m["ttd_ms"], "nps": m["nps"], "set": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2) + "\n")


def measure_rows(entries, builder, anchor_every=8):
    """entries: list of dicts with commit meta + srchash. Appends rows to history."""
    cfg = builder.cfg
    done_by_sh = {r["srchash"]: r for r in read_history() if r.get("cfg") == cfg and not stale(r)}
    env = env_info(builder)
    drift = measure_anchor(builder)
    since_anchor = 0
    for i, e in enumerate(entries, 1):
        sh = e["srchash"]
        base = {k: e[k] for k in ("commit", "short", "ts", "author", "subject")}
        base.update({"srchash": sh, "cfg": cfg, "h": HARNESS, "measured": int(time.time())})
        if sh in done_by_sh and not e.get("force"):
            src = done_by_sh[sh]
            row = {**src, **base, "dup_of": src.get("dup_of") or src["short"]}
            append_history(row)
            print(f"  [{i}/{len(entries)}] {e['short']} same source as {row['dup_of']}", flush=True)
            continue
        if builder.failed(sh) or not builder.bin(sh).exists():
            row = {**base, "status": "build-failed", "env": env}
            append_history(row)
            done_by_sh[sh] = row
            print(f"  [{i}/{len(entries)}] {e['short']} build failed", flush=True)
            continue
        if since_anchor >= anchor_every:
            drift = measure_anchor(builder)
            since_anchor = 0
        m = measure_binary(builder.bin(sh))
        since_anchor += 1
        set_anchor(builder, e, m)
        if m["status"] == "ok":
            normalise(m, drift)
        row = {**base, **m, "env": {**env, "drift": round(drift, 4)}}
        append_history(row)
        done_by_sh[sh] = row
        if m["status"] == "ok":
            full = f"{m['ttd_ms']:.0f} ms, {m['nodes']:,} nodes" if m.get("ttd_ms") else "d12 DNF"
            print(f"  [{i}/{len(entries)}] {e['short']} d7 {m['ttd_light_ms']:.0f} ms | {full} | "
                  f"{m['nps']:,} nps{'' if m['deterministic'] else ' NONDETERMINISTIC'}", flush=True)
        else:
            print(f"  [{i}/{len(entries)}] {e['short']} {m['status']}", flush=True)


def cmd_history(args):
    builder = Builder(args.builder)
    commits = list_commits(args.rev or CONFIG["branch"])
    if args.since:
        commits = [c for c in commits if c["ts"] >= int(time.mktime(time.strptime(args.since, "%Y-%m-%d")))]
    for c in commits:
        c["srchash"] = src_hash(c["commit"])
    cfg = builder.cfg
    have = {r["commit"] for r in read_history() if r.get("cfg") == cfg and not stale(r)}
    todo = [c for c in commits if c["commit"] not in have]
    if args.limit:
        todo = todo[: args.limit]
    # Builds: one per distinct source state.
    seen, jobs = set(), []
    for c in todo:
        if c["srchash"] not in seen:
            seen.add(c["srchash"])
            jobs.append((c["srchash"], c["commit"], None))
    print(f"{len(todo)} commits to record, {len(jobs)} distinct source states")
    builder.build(jobs)
    print("measuring (pinned to cpu %d)" % CONFIG["measure_cpu"])
    measure_rows(todo, builder)


def cmd_run(args):
    builder = Builder(args.builder)
    entries, jobs = [], []
    for rev in args.revs:
        if rev == "WORKTREE":
            sh, d = snapshot_worktree()
            e = {"commit": "WORKTREE", "short": sh[:11], "ts": int(time.time()), "author": "you",
                 "subject": "working tree", "srchash": sh, "force": True}
            jobs.append((sh, None, d))
        else:
            c = resolve(rev)
            line = git("log", "-1", "--format=%at%x1f%an%x1f%s", c).strip().split("\x1f")
            e = {"commit": c, "short": c[:7], "ts": int(line[0]), "author": line[1], "subject": line[2],
                 "srchash": src_hash(c), "force": args.force}
            if args.force:  # --force also retries a build that failed before
                builder.forget_failure(e["srchash"])
            jobs.append((e["srchash"], c, None))
        entries.append(e)
    builder.build(jobs)
    measure_rows(entries, builder)


# ----------------------------------------------------------------------------- compare


# ----------------------------------------------------------------------------- load guard
#
# Speed A/Bs on a busy bawn come out as noise, so `compare` and `check` first wait for the 1-minute
# load average to drop below a threshold, then sample the machine while they measure. The 1-minute
# average would count our own engines (16 in `check`), so the samples instead read the CPUs busy
# outside our engines: busy time from /proc/stat minus our own CPU time, in 5-second windows
# (1-second windows catch harmless blips on an idle bawn).

EXIT_BUSY = 4  # timed out waiting for a quiet machine; the pre-push hook warns and lets the push go


def load_opts(args):
    """(start threshold, noisy threshold, wait, timeout_s) from the flags, else LEMONATE_BENCH_* env, else config.json.
    Two thresholds: start only below quiet_load, but flag NOISY only above noisy_load, so an idle bawn's
    short spikes (~1.6 CPUs) do not cry wolf while a busy one (2.4+) still gets flagged."""
    env = os.environ
    thr = args.max_load if args.max_load is not None else float(env.get("LEMONATE_BENCH_MAX_LOAD", CONFIG["quiet_load"]))
    noisy = args.noisy_load if args.noisy_load is not None else \
        float(env.get("LEMONATE_BENCH_NOISY_LOAD", CONFIG["noisy_load"]))
    wait = not (args.no_wait or env.get("LEMONATE_BENCH_NO_WAIT", "") not in ("", "0"))
    timeout = args.wait_timeout if args.wait_timeout is not None else \
        float(env.get("LEMONATE_BENCH_WAIT_TIMEOUT", CONFIG["quiet_wait_s"]))
    return thr, noisy, wait, timeout


def wait_for_quiet(threshold, timeout_s, read_load=lambda: os.getloadavg()[0], sleep=time.sleep,
                   clock=time.monotonic, poll_s=15, label=None):
    """Block until the 1-minute load average is below `threshold`; exit with EXIT_BUSY after `timeout_s`.
    `read_load` and `label` swap in another measure (the E-core busy figure of `check --cores efficiency`)."""
    short, long = label or "load", label or "1-min load"
    t0 = clock()
    load = read_load()
    if load < threshold:
        print(f"{short} {load:.2f} < {threshold}: quiet enough, starting", flush=True)
        return load
    print(f"waiting for a quiet machine: {long} {load:.2f}, need < {threshold} "
          f"(up to {timeout_s:.0f}s; --no-wait or LEMONATE_BENCH_NO_WAIT=1 to skip)", flush=True)
    while True:
        if clock() - t0 >= timeout_s:
            print(f"gave up after {timeout_s:.0f}s: {long} still {load:.2f} (need < {threshold}). A timing "
                  "on a busy machine is noise; retry when it is quiet, or raise --max-load / pass --no-wait "
                  "and accept the warning.", file=sys.stderr)
            sys.exit(EXIT_BUSY)
        sleep(min(poll_s, max(0.0, timeout_s - (clock() - t0))))
        load = read_load()
        print(f"  {short} {load:.2f} after {clock() - t0:.0f}s", flush=True)
        if load < threshold:
            print("quiet enough, starting", flush=True)
            return load


def proc_stat_busy_ms():
    """CPU time spent busy on all CPUs since boot (user nice system irq softirq steal), in ms."""
    f = Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:]
    return sum(int(f[i]) for i in (0, 1, 2, 5, 6, 7)) * 1000 / os.sysconf("SC_CLK_TCK")


def proc_stat_cpus_busy_ms(cpus, text=None):
    """Busy CPU time (same fields as `proc_stat_busy_ms`), in ms, summed over the CPUs in `cpus` only,
    from the per-CPU `cpuN` lines of /proc/stat (`text`: a snapshot, default the live file)."""
    if text is None:
        text = Path("/proc/stat").read_text()
    want = {f"cpu{c}" for c in cpus}
    found, total = set(), 0
    for line in text.splitlines():
        f = line.split()
        if f and f[0] in want:
            found.add(f[0])
            total += sum(int(f[1 + i]) for i in (0, 1, 2, 5, 6, 7))
    if found != want:
        raise ValueError(f"/proc/stat has no line for {', '.join(sorted(want - found))}")
    return total * 1000 / os.sysconf("SC_CLK_TCK")


def read_cpus_busy(cpus, window_s=5.0, busy_ms=proc_stat_cpus_busy_ms, sleep=time.sleep, clock=time.monotonic):
    """Busy CPUs-worth on `cpus` (1.0 = one CPU busy the whole window) over one `window_s` window: the
    two-snapshot delta of /proc/stat. The unit of the 1-minute load average, so `quiet_load` and
    `noisy_load` apply to it as they are."""
    t0, b0 = clock(), busy_ms(cpus)
    sleep(window_s)
    t1, b1 = clock(), busy_ms(cpus)
    return max(0.0, (b1 - b0) / ((t1 - t0) * 1000)) if t1 > t0 else 0.0


class LoadMonitor:
    """Samples outside load (CPUs busy with anything but `own_ms()`'s processes) every `every_s`."""

    def __init__(self, own_ms, busy_ms=proc_stat_busy_ms, clock=time.monotonic, every_s=5.0, count_self=True):
        # count_self: bench.py's own threads (pumping engine output) are ours too, not outside load.
        self.own_ms, self.busy_ms, self.clock, self.every_s = own_ms, busy_ms, clock, every_s
        self.count_self = count_self
        self.samples = []
        self._last = None
        self._stop = threading.Event()
        self._thread = None

    def sample(self, force=False):
        """One sample per window; a window under a second (the tail at stop) is too spiky to count unless it is all we have."""
        now = (self.clock(), self.busy_ms(), self.own_ms() + (time.process_time() * 1000 if self.count_self else 0))
        if self._last:
            dt = (now[0] - self._last[0]) * 1000
            if dt < 1000 and not (force and not self.samples):
                return
            if dt > 0:
                self.samples.append(max(0.0, ((now[1] - self._last[1]) - (now[2] - self._last[2])) / dt))
        self._last = now

    def start(self):
        self.sample()

        def loop():
            while not self._stop.wait(self.every_s):
                try:
                    self.sample()
                except (OSError, ValueError):
                    pass  # an engine exiting mid-read; the next sample catches up
        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join()
        try:
            self.sample(force=True)
        except (OSError, ValueError):
            pass
        return self.summary()

    def summary(self):
        s = self.samples
        if not s:
            return None
        return {"min": round(min(s), 2), "median": round(statistics.median(s), 2), "max": round(max(s), 2), "n": len(s)}


def load_report(summary, threshold):
    """Summary lines about outside load; a loud warning when it went over the threshold. Returns (lines, noisy)."""
    if not summary:
        return ["outside load: no samples"], False
    line = (f"outside load during the run (CPUs busy besides our engines): "
            f"min {summary['min']:.2f}, median {summary['median']:.2f}, max {summary['max']:.2f}")
    if summary["max"] <= threshold:
        return [line], False
    bar = "!" * 78
    return [line, bar,
            f"!! NOISY: outside load reached {summary['max']:.2f}, above the {threshold} threshold.",
            "!! Treat this timing as noise, not as a clean result. Rerun on a quiet machine.",
            bar], True


def bootstrap_ratio(a, b, n=4000, seed=1):
    """95% CI of median(a)/median(b)."""
    rng = random.Random(seed)
    rs = []
    for _ in range(n):
        ra = statistics.median(rng.choices(a, k=len(a)))
        rb = statistics.median(rng.choices(b, k=len(b)))
        rs.append(ra / rb)
    rs.sort()
    return rs[int(n * 0.025)], rs[int(n * 0.975)]


def cmd_compare(args):
    thr, noisy_thr, wait, timeout = load_opts(args)
    if wait:
        wait_for_quiet(thr, timeout)
    builder = Builder(args.builder)
    sides = []
    jobs = []
    for rev in (args.a, args.b):
        if rev == "WORKTREE":
            sh, d = snapshot_worktree()
            jobs.append((sh, None, d))
            sides.append((rev, sh))
        else:
            c = resolve(rev)
            sh = src_hash(c)
            jobs.append((sh, c, None))
            sides.append((rev, sh))
    builder.build(jobs)
    for _, sh in sides:
        if not builder.bin(sh).exists():
            sys.exit(f"build failed for {sh}; see the log in {WORK / 'logs'} or {NATIVE / 'logs'}"
                     f"{' (delete ' + str(builder.bin(sh)) + '.fail to retry)' if builder.failed(sh) else ''}")
    positions = load_suite()
    cpu, cap = CONFIG["measure_cpu"], CONFIG["cap_s"]
    engines = [Engine(builder.bin(sh), cpu) for _, sh in sides]
    for e in engines:
        if not e.handshake():
            sys.exit("engine did not complete the UCI handshake")
        for fen, _ in positions[:3]:
            if e.search(fen, "go depth 5", 10) is None and e.error:
                sys.exit(f"warm-up search failed: {e.error}")
    totals = [[], []]
    nodes = [None, None]
    order = list(range(2))
    print(f"comparing {sides[0][0]} (A) vs {sides[1][0]} (B), {args.runs} interleaved runs each")
    mon = LoadMonitor(lambda: sum(e.cpu_ms() for e in engines)).start()
    for r in range(args.runs):
        random.shuffle(order)  # alternate who goes first so ordering effects cancel
        for i in order:
            t, n, _m, d = depth_pass(engines[i], positions, cap)
            if d:
                sys.exit(f"{sides[i][0]} did not finish within the cap" + (f": {engines[i].error}" if engines[i].error else ""))
            totals[i].append(sum(t))
            nodes[i] = sum(n)
        print(f"  run {r + 1}: A {totals[0][-1]:.0f} ms   B {totals[1][-1]:.0f} ms", flush=True)
    load = mon.stop()
    for e in engines:
        e.close()
    ma, mb = statistics.median(totals[0]), statistics.median(totals[1])
    lo, hi = bootstrap_ratio(totals[0], totals[1])
    print(f"\nA median {ma:.0f} ms | B median {mb:.0f} ms")
    print(f"B is {(ma / mb - 1) * 100:+.1f}% faster than A (A/B ratio 95% CI {lo:.3f} .. {hi:.3f})")
    if lo > 1.0:
        print("verdict: B is FASTER (CI excludes 1.0)")
    elif hi < 1.0:
        print("verdict: B is SLOWER (CI excludes 1.0)")
    else:
        print("verdict: no significant difference")
    if nodes[0] == nodes[1]:
        print(f"nodes identical ({nodes[0]:,}): same search tree, pure speed change")
    else:
        print(f"nodes differ: A {nodes[0]:,} vs B {nodes[1]:,} ({(nodes[1] / nodes[0] - 1) * 100:+.1f}%): search behaviour changed, "
              "so 'faster' may mean 'searches less' - check strength with the SPRT gate")
    print("\n".join(load_report(load, noisy_thr)[0]))


# ----------------------------------------------------------------------------- check (pre-push gate)
#
# `check` answers one question before a push: is this commit slower than the main it branches
# from? It builds both natively (no container: the result is a ratio measured in one session, so
# the toolchain only has to be the same for both sides), then runs interleaved A/B pairs on many
# cores at once. Each pair runs on one core, so a slow core or a busy neighbour hits both sides.
# Results go to git notes (refs/notes/bench) on the candidate commit.

NOTES_REF = "refs/notes/bench"
NATIVE = WORK / "native"
EXIT_REGRESS = 3  # distinct from 1 (any error), so the pre-push hook blocks only on a measured regression


def check_lock():
    """One check at a time per clone: worktrees share the git dir, and two checks on the same cores
    would each take twice as long."""
    import fcntl
    common = Path(git("rev-parse", "--git-common-dir").strip())
    if not common.is_absolute():
        common = ROOT / common
    f = open(common / "bench-check.lock", "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("waiting for another bench check in this clone to finish...", flush=True)
        fcntl.flock(f, fcntl.LOCK_EX)
    return f


def rust_env(pin=None):
    """Environment for cargo. `pin` (a rustup toolchain such as "1.99.1") is forced through RUSTUP_TOOLCHAIN,
    which beats each commit's rust-toolchain.toml. Without a pin, with rustup and no default toolchain, use
    the newest installed one. A cargo without rustup (the nix one) ignores the pin; the version is recorded."""
    env = dict(os.environ, CARGO_TERM_COLOR="never", CARGO_INCREMENTAL="0", RUSTFLAGS=CONFIG["rustflags"])
    if pin and shutil.which("rustup"):
        env["RUSTUP_TOOLCHAIN"] = pin
    elif subprocess.run(["rustc", "--version"], capture_output=True, env=env).returncode != 0 and shutil.which("rustup"):
        tcs = subprocess.run(["rustup", "toolchain", "list"], capture_output=True, text=True).stdout.split()
        tcs = [t for t in tcs if t[:1].isdigit() or t.startswith(("stable", "nightly", "beta"))]
        if tcs:
            env["RUSTUP_TOOLCHAIN"] = sorted(tcs)[-1]
    r = subprocess.run(["rustc", "--version"], capture_output=True, text=True, env=env)
    if r.returncode != 0:
        if "RUSTUP_TOOLCHAIN" in env and pin:
            sys.exit(f"toolchain {pin} (native_toolchain in bench/config.json) is not usable: rustup toolchain install {pin}")
        sys.exit("no working rustc (set RUSTUP_TOOLCHAIN or install one)")
    return env, r.stdout.strip()


def native_bin_dir(rustc):
    """Native binaries are cached per source hash under one folder per toolchain and rustflags, so `check`
    (the checkout's toolchain) and `history` (the pinned one) never evict each other's builds."""
    return NATIVE / "bin" / hashlib.sha1(f"{rustc}\n{CONFIG['rustflags']}".encode()).hexdigest()[:10]


def native_build(sh, srcdir, slot, env, jobs, bindir, cpu=None):
    """cargo build --release in its own target dir, optionally pinned to one CPU. Returns True on success."""
    out = bindir / sh
    if out.exists():
        return True
    log = NATIVE / "logs" / f"{sh}.log"
    target = NATIVE / f"target-{slot}"
    pin = ["taskset", "-c", str(cpu)] if cpu is not None else []
    with open(log, "wb") as lf:
        # Clean first: `git archive` mtimes can make cargo reuse the previous commit's artifacts (harness v3).
        subprocess.run([*pin, "cargo", "clean", "-p", "lemonate", "--release", "--target-dir", str(target)],
                       cwd=srcdir, env=env, stdout=lf, stderr=subprocess.STDOUT)
        built = target / "release" / "lemonate"
        built.unlink(missing_ok=True)
        r = subprocess.run([*pin, "cargo", "build", "--release", "--bin", "lemonate", "-j", str(jobs),
                            "--target-dir", str(target)], cwd=srcdir, env=env, stdout=lf, stderr=subprocess.STDOUT)
    if r.returncode != 0 or not built.exists():
        return False
    shutil.copy2(built, out.with_suffix(".tmp"))
    out.with_suffix(".tmp").rename(out)
    return True


def native_prepare(rev):
    """(label, commit or None, srchash, srcdir or None). WORKTREE snapshots the checkout."""
    if rev == "WORKTREE":
        sh, d = snapshot_worktree()
        return {"rev": rev, "commit": "WORKTREE", "short": sh[:11], "srchash": sh, "dir": d}
    c = resolve(rev)
    return {"rev": rev, "commit": c, "short": c[:7], "srchash": src_hash(c), "dir": None}


def native_build_many(sides, env, bindir, cpus=None, jobs=None, slot_prefix=""):
    """Build sides natively in parallel and return one ok flag per side. With `cpus`, one build per CPU,
    pinned there with taskset; without, all sides at once sharing the machine. A failed build leaves
    `<srchash>.fail` next to the binaries (history records it instead of retrying every run)."""
    for d in (bindir, NATIVE / "logs", NATIVE / "src"):
        d.mkdir(parents=True, exist_ok=True)
    n = len(cpus) if cpus else len(sides)
    jobs = jobs or max(1, (os.cpu_count() or 2) // len(sides))
    slots = queue.Queue()
    for i in range(n):
        slots.put((f"{slot_prefix}{i}", cpus[i] if cpus else None))
    done = [0]
    lock = threading.Lock()

    def one(s):
        if (bindir / s["srchash"]).exists():
            return True
        slot, cpu = slots.get()
        try:
            d = s["dir"]
            if d is None:
                d = NATIVE / "src" / s["srchash"]
                shutil.rmtree(d, ignore_errors=True)
                extract_commit(s["commit"], d)
                if needs_uci_overlay(s["commit"]):
                    (d / "src" / "main.rs").write_text(UCI_MAIN)
            t0 = time.time()
            ok = native_build(s["srchash"], d, slot, env, jobs, bindir, cpu)
            shutil.rmtree(d, ignore_errors=True)
            if not ok:
                (bindir / (s["srchash"] + ".fail")).write_text(f"build failed, see {NATIVE / 'logs' / (s['srchash'] + '.log')}\n")
            with lock:
                done[0] += 1
                print(f"  built [{done[0]}/{len(sides)}] {s['rev']} ({s['short']}) {'ok' if ok else 'FAILED'} "
                      f"in {time.time() - t0:.0f}s", flush=True)
            return ok
        finally:
            slots.put((slot, cpu))

    with ThreadPoolExecutor(max_workers=n) as ex:
        return list(ex.map(one, sides))


def native_build_sides(sides, env, rustc):
    """Build every side or exit; returns the folder holding the binaries."""
    bindir = native_bin_dir(rustc)
    for s, ok in zip(sides, native_build_many(sides, env, bindir)):
        if not ok:
            sys.exit(f"build failed for {s['rev']}; see {NATIVE / 'logs' / (s['srchash'] + '.log')}")
    return bindir


def t_quantile(df, z=1.959964):
    """Two-sided 95% Student t quantile (Cornish-Fisher expansion; within 0.2% of the table for df >= 5)."""
    df = max(df, 1)
    return (z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2)
            + (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / (384 * df ** 3))


def check_stats(ratios, tol_pct):
    """Slowdown of B over A from paired time ratios (B/A), with a 95% CI and a verdict.

    PASS when the whole CI is below the tolerance (B is not slower by `tol_pct` or more), REGRESS
    when the whole CI is above it, None when undecided. Percentages: +2.0 means B takes 2% longer.
    """
    logs = [math.log(r) for r in ratios]
    n = len(logs)
    mean = statistics.fmean(logs)
    se = statistics.stdev(logs) / math.sqrt(n) if n > 1 else float("inf")
    h = t_quantile(n - 1) * se
    pct = lambda x: (math.exp(x) - 1) * 100  # noqa: E731
    est, lo, hi = pct(mean), pct(mean - h), pct(mean + h)
    verdict = "PASS" if hi < tol_pct else "REGRESS" if lo > tol_pct else None
    return {"n": n, "est_pct": est, "lo_pct": lo, "hi_pct": hi, "verdict": verdict}


def final_verdict(stats, tol_pct):
    """At the run limit an undecided result fails only if the slowdown is both significant (the CI
    excludes zero) and larger than the tolerance; noise alone must not block a push."""
    if stats["verdict"]:
        return stats["verdict"], False
    return ("REGRESS" if stats["lo_pct"] > 0 and stats["est_pct"] > tol_pct else "PASS"), True


def default_base(cand):
    """The main commit this one branches from; for a commit already on main, its first parent."""
    for ref in ("origin/main", "main"):
        mb = git("merge-base", cand, ref, check=False).strip()
        if mb:
            return mb if mb != cand else resolve(cand + "^")
    sys.exit("cannot find main; pass --base")


# The fields `checks`, the trend line and the hook's reuse lookup read. Rows without them (another tool's
# results, a hand-written note, a future format) are skipped, not fatal.
CHECK_FIELDS = ("cand", "base", "cand_srchash", "base_srchash", "verdict", "tol_pct", "est_pct", "lo_pct",
                "hi_pct", "cand_ms", "pairs", "measured")
STS_FIELDS = ("subset", "nodes", "solved", "positions", "points", "max_points")


def parse_note_rows(text, fields):
    """JSON object lines of a note that carry all of `fields`; anything else is ignored."""
    rows = []
    for line in text.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and all(k in row for k in fields):
            rows.append(row)
    return rows


def read_notes(commit):
    """The `check` rows stored on a commit."""
    return parse_note_rows(git("notes", "--ref", NOTES_REF, "show", commit, check=False), CHECK_FIELDS)


def noted_commits(ref):
    return {l.split()[1] for l in git("notes", "--ref", ref, "list", check=False).splitlines() if len(l.split()) == 2}


def all_notes():
    rows = []
    for c in noted_commits(NOTES_REF):
        rows += read_notes(c)
    return rows


def write_note(commit, row):
    git("notes", "--ref", NOTES_REF, "append", "-m", json.dumps(row, separators=(",", ":")), commit)


def previous_check(cand_commit, limit=200):
    """Latest stored check on an ancestor of the candidate (first-parent), for the trend line."""
    if cand_commit == "WORKTREE":
        cand_commit = "HEAD"
    else:
        cand_commit += "^"
    revs = git("rev-list", "--first-parent", f"--max-count={limit}", cand_commit, check=False).split()
    noted = noted_commits(NOTES_REF)
    for r in revs:
        if r in noted:
            rows = read_notes(r)
            if rows:
                return rows[-1]
    return None


EFFICIENCY = "efficiency"  # `check --cores efficiency`: measure on the E-cores in `check_cores_efficiency`


def parse_cores(v):
    """`--cores` value: hyperthread pairs like 0+1,2+3, or the word `efficiency`."""
    if v == EFFICIENCY:
        return EFFICIENCY
    return [[int(c) for c in p.split("+")] for p in v.split(",")]


def efficiency_cores(cores):
    """The E-core slots, checked: each is two distinct CPUs (base on one, candidate on the other) and no
    CPU is in two slots, or two slots would fight over a core and the pairs would not be independent."""
    flat = [c for slot in cores for c in slot]
    if not cores or any(len(slot) != 2 or slot[0] == slot[1] for slot in cores) or len(set(flat)) != len(flat):
        sys.exit(f"check_cores_efficiency must be pairs of distinct CPUs, none used twice: {cores}")
    return cores


def draw_cpus(rng):
    """Per position and slot: which of the slot's two CPUs (indices) runs base and which the candidate.
    Always two different ones. P-core mode: the two hyperthreads; efficiency mode: the two E-cores."""
    base = rng.randrange(2)
    return base, 1 - base


def check_reuse(rows, cand_srchash, base_srchash, tol, cores_mode, cfg=None, pinned=None):
    """The stored clean PASS the hook may reuse for this source pair, tolerance and core mode, else None.
    A row without a `cores` field was measured on the P-cores; the modes never stand in for each other.
    Only the latest comparable run counts: a newer REGRESS (or noisy run) of the same pair is the answer,
    not an older PASS of it. Comparable also means the same suite and flags (`cfg`, when given: a row
    without one is not comparable) and the same CPUs (`pinned`, when given and the row records them)."""
    same = [(row.get("measured") or 0, i, row) for i, row in enumerate(rows)
            if (row.get("cand_srchash"), row.get("base_srchash"), row.get("tol_pct"), row.get("cores"))
            == (cand_srchash, base_srchash, tol, cores_mode)
            and (cfg is None or row.get("cfg") == cfg)
            and (pinned is None or (row.get("env") or {}).get("pinned_cpu", pinned) == pinned)]
    if not same:
        return None
    row = max(same, key=lambda t: t[:2])[2]
    return row if row.get("verdict") == "PASS" and not row.get("noisy") else None


def check_rounds(args, n_slots):
    """(min, max) rounds. Defaults 2 and 6 rounds of one pair per P-core pair; with fewer slots (the E-cores)
    the defaults grow in proportion, so a verdict rests on the same number of pairs."""
    scale = 1 if args.cores != EFFICIENCY else math.ceil(len(CONFIG["check_cores"]) / n_slots)
    return (args.min_rounds if args.min_rounds is not None else 2 * scale,
            args.max_rounds if args.max_rounds is not None else 6 * scale)


def cmd_check(args):
    tol = args.tolerance if args.tolerance is not None else CONFIG["check_tolerance_pct"]
    cand = native_prepare(args.rev)
    base_rev = args.base or default_base(cand["commit"] if cand["commit"] != "WORKTREE" else resolve("HEAD"))
    base = native_prepare(base_rev)
    label = cand['short'] if cand['rev'] == cand['commit'] else f"{cand['rev']} ({cand['short']})"
    print(f"check: {label} against base {base['short']}, tolerance {tol}%")
    if base["srchash"] == cand["srchash"]:
        print("verdict: PASS (no source change against the base)")
        return 0
    efficiency = args.cores == EFFICIENCY
    if args.hook and cand["commit"] != "WORKTREE":
        pinned = CONFIG["check_cores_efficiency"] if efficiency else (args.cores or CONFIG["check_cores"])
        row = check_reuse(all_notes(), cand["srchash"], base["srchash"], tol, EFFICIENCY if efficiency else None,
                          cfg=suite_hash(), pinned=pinned)
        if row:
            print(f"verdict: PASS (same source already checked on {row['cand'][:7]}: {row['est_pct']:+.2f}%)")
            return 0
    thr, noisy_thr, wait, timeout = load_opts(args)
    lock = check_lock()  # noqa: F841 (held until the process exits)
    if efficiency:
        cores = efficiency_cores(CONFIG["check_cores_efficiency"])
        flat = [c for slot in cores for c in slot]
        # The SPRT keeps CPUs 0-15 loaded all the time, so the global load average could never drop: only
        # the E-cores' own busy time (5 s windows) says whether this run would be disturbed.
        try:
            proc_stat_cpus_busy_ms(flat)
        except (OSError, ValueError) as e:
            sys.exit(f"cannot read the E-cores' load: {e}")
        if wait:
            wait_for_quiet(thr, timeout, read_load=lambda: read_cpus_busy(flat),
                           label=f"E-core busy (CPUs {min(flat)}-{max(flat)})")
    else:
        cores = args.cores or CONFIG["check_cores"]
        if wait:
            wait_for_quiet(thr, timeout)
    min_rounds, max_rounds = check_rounds(args, len(cores))
    env, rustc = rust_env()
    t0 = time.time()
    bindir = native_build_sides([base, cand], env, rustc)
    t_build = time.time() - t0
    load = os.getloadavg()[0]
    if efficiency:
        print(f"measuring on the E-cores ({' '.join(f'{x}|{y}' for x, y in cores)}, base and candidate on one each); "
              f"{min_rounds}-{max_rounds} rounds of {len(cores)} pairs, depth {CONFIG['depth']}", flush=True)
    else:
        print(f"measuring on {len(cores)} cores ({' '.join(f'{x}+{y}' for x, y in cores)}, load {load:.1f}); "
              f"{min_rounds}-{max_rounds} rounds of {len(cores)} pairs, depth {CONFIG['depth']}", flush=True)
    positions = load_suite()
    cap = CONFIG["cap_s"]

    def start(core):
        """Four engines per slot: each side on each of the slot's two CPUs (hyperthreads; E-cores in efficiency mode)."""
        es = {}
        for side, s in enumerate((base, cand)):
            for slot, cpu in enumerate(core):
                e = Engine(bindir / s["srchash"], cpu)
                if not e.handshake():
                    sys.exit(f"{s['rev']} did not complete the UCI handshake")
                for fen, _ in positions[:3]:
                    if e.search(fen, "go depth 5", 10) is None and e.error:
                        sys.exit(f"{s['rev']}: warm-up search failed: {e.error}")
                es[side, slot] = e
        return es

    with ThreadPoolExecutor(max_workers=len(cores)) as ex:
        workers = list(ex.map(start, cores))
    rng = random.Random()

    def pair(w):
        """One suite pass per side, with base and candidate searching each position at the same time on
        the two hyperthreads of one core. Both see the same clock speed and the same neighbours, so a
        burst of outside load hits both. Which side gets which hyperthread is drawn per position."""
        es = workers[w]
        res = [[0.0, 0, 0.0], [0.0, 0, 0.0]]  # cpu ms, nodes, wall ms
        cpu0 = {k: e.cpu_ms() for k, e in es.items()}
        for fen, depth in positions:
            slot_a, slot_b = draw_cpus(rng)
            run = [es[0, slot_a], es[1, slot_b]]
            # Both clear their hash and set up first, then start in random order: a side that set up
            # while the other already searched would slow it, and a fixed start order is a bias.
            if not all(e.prepare(fen) for e in run):
                return None
            for e in rng.sample(run, 2):
                e.go(f"go depth {depth}")
            for side, e in enumerate(run):
                r = e.finish(cap)
                if r is None:
                    return None
                res[side][1] += r["nodes"]
                res[side][2] += r["wall_ms"]
        # One CPU reading per engine per pass: the clock-tick rounding is paid once, not per position.
        for (side, _slot), e in es.items():
            res[side][0] += e.cpu_ms() - cpu0[side, _slot]
        return res

    samples, stats = [], None
    own_ms = lambda: sum(e.cpu_ms() for es in workers for e in es.values())  # noqa: E731
    if efficiency:
        # Only the E-cores' busy time, minus our engines on them (bench.py itself is not pinned there).
        mon = LoadMonitor(own_ms, busy_ms=lambda: proc_stat_cpus_busy_ms(flat), count_self=False).start()
    else:
        mon = LoadMonitor(own_ms).start()
    t1 = time.time()
    with ThreadPoolExecutor(max_workers=len(cores)) as ex:
        for rnd in range(1, max_rounds + 1):
            got = list(ex.map(pair, range(len(cores))))
            if any(g is None for g in got):
                why = sorted({e.error for es in workers for e in es.values() if getattr(e, "error", None)})
                sys.exit("an engine did not finish the suite within the cap"
                         + (f" (or a search did not count): {'; '.join(why)}" if why else ""))
            samples += got
            # CPU time per node: equal to the time-to-depth ratio when the search tree is unchanged, and
            # still a pure speed measure when a search change alters the node count.
            ratios = [(b[0] / b[1]) / (a[0] / a[1]) for a, b in samples]
            stats = check_stats(ratios, tol)
            print(f"  round {rnd}: {stats['n']} pairs, B {stats['est_pct']:+.2f}% "
                  f"(95% CI {stats['lo_pct']:+.2f} .. {stats['hi_pct']:+.2f})", flush=True)
            if rnd >= min_rounds and stats["verdict"]:
                break
    outside = mon.stop()
    load_lines, noisy = load_report(outside, noisy_thr)
    for es in workers:
        for e in es.values():
            e.close()
    verdict, forced = final_verdict(stats, tol)
    a_ms = statistics.median(a[0] for a, _ in samples)
    b_ms = statistics.median(b[0] for _, b in samples)
    a_nodes, b_nodes = samples[0][0][1], samples[0][1][1]
    deterministic = all(a[1] == a_nodes and b[1] == b_nodes for a, b in samples)
    row = {
        "cand": cand["commit"], "base": base["commit"], "cand_srchash": cand["srchash"], "base_srchash": base["srchash"],
        "verdict": verdict, "forced": forced, "tol_pct": tol,
        "est_pct": round(stats["est_pct"], 3), "lo_pct": round(stats["lo_pct"], 3), "hi_pct": round(stats["hi_pct"], 3),
        "pairs": stats["n"], "ratios": [round(r, 4) for r in ratios], "base_ms": round(a_ms, 1), "cand_ms": round(b_ms, 1),
        "base_wall_ms": round(statistics.median(a[2] for a, _ in samples), 1),
        "cand_wall_ms": round(statistics.median(b[2] for _, b in samples), 1),
        "base_nodes": a_nodes, "cand_nodes": b_nodes, "deterministic": deterministic,
        "ttd_pct": round((b_ms / a_ms - 1) * 100, 3), "build_s": round(t_build), "measure_s": round(time.time() - t1),
        "cfg": suite_hash(), "measured": int(time.time()),
        "env": {**env_info(), "pinned_cpu": cores, "rustc": rustc, "load1": round(load, 2)},
        "load_outside": outside, "quiet_load": thr, "noisy_load": noisy_thr, "noisy": noisy,
    }
    if efficiency:
        row["cores"] = EFFICIENCY  # P-core rows carry no such field; the hook's reuse lookup keys on it
    print(f"\nbase {base['short']}: {a_ms:.0f} ms CPU, {a_nodes:,} nodes | cand {cand['short']}: {b_ms:.0f} ms CPU, {b_nodes:,} nodes")
    if a_nodes == b_nodes:
        print("nodes identical: same search tree, so this is a pure speed change")
    else:
        print(f"nodes differ ({(b_nodes / a_nodes - 1) * 100:+.1f}%): the verdict uses time per node; "
              f"time to depth changed {row['ttd_pct']:+.1f}%. Strength is the SPRT's question.")
    prev = previous_check(cand["commit"])
    if prev:
        print(f"previous check {prev['cand'][:7]} (vs {prev['base'][:7]}): {prev['verdict']} {prev['est_pct']:+.2f}%, "
              f"{prev['cand_ms']:.0f} ms then vs {b_ms:.0f} ms now (different sessions; the ratio is what counts)")
    print(f"took {row['build_s']}s to build, {row['measure_s']}s to measure")
    if cand["commit"] != "WORKTREE" and not args.no_record:
        write_note(cand["commit"], row)
        print(f"recorded in git notes ({NOTES_REF}) on {cand['short']}")
    print("\n".join(load_lines))
    print(f"verdict: {verdict}{' (undecided at the run limit)' if forced else ''}{' (NOISY)' if noisy else ''}: "
          f"CPU time per node {stats['est_pct']:+.2f}% (95% CI {stats['lo_pct']:+.2f} .. {stats['hi_pct']:+.2f}), tolerance {tol}%")
    return EXIT_REGRESS if verdict == "REGRESS" else 0


def cmd_checks(args):
    """Stored checks along the first-parent history of REV, newest first, each commit's STS scores under them."""
    revs = git("rev-list", "--first-parent", f"--max-count={args.limit}", args.rev).split()
    noted = noted_commits(NOTES_REF)
    sts = set() if args.no_sts else noted_commits(STS_NOTES_REF)
    for r in revs:
        if r not in noted and r not in sts:
            continue
        subj = git("log", "-1", "--format=%s", r).strip()
        for row in read_notes(r) if r in noted else []:
            when = time.strftime("%Y-%m-%d %H:%M", time.localtime(row["measured"]))
            print(f"{r[:7]} vs {row['base'][:7]}  {row['verdict']:<7} {row['est_pct']:+6.2f}% "
                  f"[{row['lo_pct']:+.2f}, {row['hi_pct']:+.2f}]  {row['cand_ms']:>7.0f} ms  {row['pairs']:>3} pairs  {when}  "
                  f"{'[E-cores] ' if row.get('cores') == EFFICIENCY else ''}{subj[:50]}")
        for row in sts_notes(r) if r in sts else []:
            print(f"{r[:7]} STS {row['subset']:<4} {row['nodes']:>8} nodes  solved {row['solved']:>4}/{row['positions']}  "
                  f"points {row['points']:>5}/{row['max_points']}  {subj[:50]}")



# ----------------------------------------------------------------------------- sts
# Strategic Test Suite (bench/sts/sts.epd) at a fixed node budget: a quick strength signal before an
# SPRT. A fixed node count makes the result independent of machine load and CPU speed, so every
# position can run in parallel and the same binary scores the same on any machine. tests/sts.rs runs
# the CI subset with the same rules and holds a floor.

STS_FILE = BENCH / "sts" / "sts.epd"
STS_NOTES_REF = "refs/notes/sts"
STS_HASH_MB = 16       # same as tests/sts.rs; ucinewgame clears it before every position
STS_CI_EVERY = 10      # the CI subset is every 10th position (10 per theme), as in tests/sts.rs


def parse_sts(text):
    """[{fen, id, theme, points: {uci: pts}, best}] from STS EPD lines with c8 (points) and c9 (UCI moves)."""
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        fields = line.split()
        fen = " ".join(fields[:4])
        ops = {}
        for op in " ".join(fields[4:]).split(";"):
            op = op.strip()
            if op:
                k, _, v = op.partition(" ")
                ops[k] = v.strip().strip('"')
        moves, pts = ops["c9"].split(), [int(p) for p in ops["c8"].split()]
        if len(moves) != len(pts):
            raise ValueError(f"c8/c9 length mismatch in {ops.get('id')}")
        points = dict(zip(moves, pts))
        theme = ops["id"].split(")")[0].split("(v")[1].split(".")[0]  # 'STS(v12.0) Center Control.003' -> '12'
        out.append({"fen": fen, "id": ops["id"], "theme": int(theme), "points": points,
                    "best": max(points, key=points.get)})
    return out


def sts_select(positions, subset):
    return positions[::STS_CI_EVERY] if subset == "ci" else positions


def sts_score(positions, moves):
    """Solved count (the 10-point move), STS points, and points per theme, for the engine's moves."""
    solved = sum(m == p["best"] for p, m in zip(positions, moves))
    by_theme = {}
    for p, m in zip(positions, moves):
        by_theme[p["theme"]] = by_theme.get(p["theme"], 0) + p["points"].get(m, 0)
    return {"solved": solved, "points": sum(by_theme.values()),
            "max_points": sum(max(p["points"].values()) for p in positions),
            "by_theme": [by_theme[t] for t in sorted(by_theme)]}


def sts_suite_hash(positions):
    """Changes when the positions, their points or the hash size change; results then start a new series."""
    blob = json.dumps([STS_HASH_MB, [[p["fen"], p["points"]] for p in positions]])
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def sts_run(binary, positions, nodes, jobs, cpus):
    """Best move per position at `nodes` nodes, one fresh game each, over `jobs` engines in parallel."""
    todo = queue.Queue()
    for i, p in enumerate(positions):
        todo.put((i, p["fen"]))
    moves = [None] * len(positions)

    def worker(_):
        e = Engine(binary, cpus)
        try:
            if not e.handshake():
                raise RuntimeError("engine did not complete the UCI handshake")
            e.send(f"setoption name Hash value {STS_HASH_MB}")
            while True:
                try:
                    i, fen = todo.get_nowait()
                except queue.Empty:
                    return
                if not e.prepare(fen):
                    raise RuntimeError(f"engine stopped responding at {positions[i]['id']}"
                                       + (f": {e.error}" if e.error else ""))
                e.go(f"go nodes {nodes}")
                r = e.finish(max(60, nodes / 20_000))
                if r is None:
                    raise RuntimeError(f"no bestmove for {positions[i]['id']}")
                moves[i] = r["bestmove"]
        finally:
            e.close()

    with ThreadPoolExecutor(max_workers=jobs) as ex:
        list(ex.map(worker, range(jobs)))
    return moves


def sts_notes(commit):
    return parse_note_rows(git("notes", "--ref", STS_NOTES_REF, "show", commit, check=False), STS_FIELDS)


def cmd_sts(args):
    os.nice(10)  # fixed nodes: priority changes only the wall time, so stay out of the way of matches
    positions = sts_select(parse_sts(STS_FILE.read_text()), args.subset)
    suite = sts_suite_hash(positions)
    budgets = args.nodes or CONFIG["sts_nodes"]
    jobs = args.jobs or max(1, (os.cpu_count() or 2) - 2)
    sides = [native_prepare(r) for r in args.revs]
    todo = []
    for s in sides:
        for n in budgets:
            old = [] if s["commit"] == "WORKTREE" or args.force else \
                [r for r in sts_notes(s["commit"]) if (r.get("suite"), r.get("nodes")) == (suite, n)]
            # Fixed nodes: same binary, same score. Reuse a result for the same source on any commit.
            if not old and not args.force:
                old = [r for c in sts_noted() for r in sts_notes(c)
                       if (r.get("srchash"), r.get("suite"), r.get("nodes")) == (s["srchash"], suite, n)]
                if old and s["commit"] != "WORKTREE" and not args.no_record:
                    write_sts_note(s["commit"], {**old[-1], "commit": s["commit"], "reused_from": old[-1]["commit"]})
            if old:
                sts_print(s, old[-1], "stored")
            else:
                todo.append((s, n))
    if not todo:
        return 0
    env, rustc = rust_env()
    bindir = native_build_sides(list({s["srchash"]: s for s, _ in todo}.values()), env, rustc)
    for s, n in todo:
        t0 = time.time()
        moves = sts_run(bindir / s["srchash"], positions, n, jobs, args.cpus or f"0-{(os.cpu_count() or 1) - 1}")
        row = {"commit": s["commit"], "srchash": s["srchash"], "suite": suite, "subset": args.subset,
               "positions": len(positions), "nodes": n, **sts_score(positions, moves), "hash_mb": STS_HASH_MB,
               "wall_s": round(time.time() - t0, 1), "jobs": jobs, "rustc": rustc, "measured": int(time.time())}
        sts_print(s, row, f"{row['wall_s']:.0f}s on {jobs} engines")
        if args.moves:
            for p, m in zip(positions, moves):
                print(f"  {p['id']:<60} {m:<6} best {p['best']:<6} {p['points'].get(m, 0):>2}")
        if s["commit"] != "WORKTREE" and not args.no_record:
            write_sts_note(s["commit"], row)
    return 0


def sts_noted():
    return sorted(noted_commits(STS_NOTES_REF))


def write_sts_note(commit, row):
    git("notes", "--ref", STS_NOTES_REF, "append", "-m", json.dumps(row, separators=(",", ":")), commit)


def sts_print(side, row, how):
    print(f"{side['short']} {row['subset']:<4} {row['nodes']:>8} nodes: solved {row['solved']:>4}/{row['positions']}, "
          f"points {row['points']:>5}/{row['max_points']} ({row['points'] / row['max_points'] * 100:.1f}%)  [{how}]",
          flush=True)


def cmd_sts_log(args):
    """Stored STS results along the first-parent history of REV, newest first."""
    noted = set(sts_noted())
    for r in git("rev-list", "--first-parent", f"--max-count={args.limit}", args.rev).split():
        if r not in noted:
            continue
        subj = git("log", "-1", "--format=%s", r).strip()
        for row in sts_notes(r):
            print(f"{r[:7]} {row['subset']:<4} {row['nodes']:>8} nodes  solved {row['solved']:>4}/{row['positions']}  "
                  f"points {row['points']:>5}/{row['max_points']}  {subj[:50]}")



# ----------------------------------------------------------------------------- records


def points(rows, metric):
    """Unique-source points in time order, with their value for `metric`."""
    pts = []
    for r in rows:
        if r.get("status") != "ok" or r.get("dup_of"):
            continue
        key = {"ttd_ms": "ttd_norm_ms", "ttd_light_ms": "ttd_light_norm_ms", "nps": "nps_norm"}.get(metric, metric)
        v = r.get(key, r.get(metric))
        if v is None:
            continue
        pts.append({"commit": r["commit"], "short": r["short"], "ts": r["ts"], "author": r["author"],
                    "subject": r["subject"], "value": v, "err": r.get("elo_err") if metric == "elo" else None})
    pts.sort(key=lambda p: p["ts"])
    return pts


def records(pts, lower_is_better, metric=None):
    """Running record progression: each time a point beats the standing record by the
    metric's noise floor (RECORD_MIN_PCT)."""
    out, best, prev_ts = [], None, None
    margin = RECORD_MIN_PCT.get(metric, 0.0) / 100.0
    best_err = 0.0
    for p in pts:
        if best is None:
            better = True
        elif metric == "elo" and ELO_SIGNIFICANT:
            better = p["value"] - best > math.hypot(p.get("err") or 0.0, best_err)
        elif lower_is_better:
            better = p["value"] < best * (1 - margin) if margin else p["value"] < best
        else:
            better = p["value"] > best * (1 + margin) if margin else p["value"] > best
        if better:
            rec = dict(p)
            rec["previous"] = best
            rec["improvement_pct"] = None if best is None else abs(p["value"] / best - 1) * 100
            rec["improvement_abs"] = None if best is None else abs(p["value"] - best)
            if out:
                out[-1]["held_days"] = round((p["ts"] - out[-1]["ts"]) / 86400, 1)
            out.append(rec)
            best = p["value"]
            best_err = p.get("err") or 0.0
    if out:
        out[-1]["held_days"] = round((time.time() - out[-1]["ts"]) / 86400, 1)
        out[-1]["current"] = True
    return out


def read_sprt():
    """Head-to-head SPRT results from research/experiments/*/result.json, oldest experiment first."""
    out = []
    for f in sorted((ROOT / "research" / "experiments").glob("*/result.json")):
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        t = d.get("sprt") or {}
        if not t.get("games"):
            continue
        out.append({"name": f.parent.name, "candidate": (d.get("candidate_commit") or "?")[:7],
                    "baseline": (d.get("baseline_commit") or "?")[:7],
                    "games": t["games"], "elo": t.get("elo"), "elo_err": t.get("elo_err"),
                    "verdict": t.get("verdict", "?"), "status": d.get("status", "")})
    return out


def read_elo_rows():
    if not ELO_FILE.exists():
        return []
    return [{**json.loads(l), "status": "ok"} for l in ELO_FILE.read_text().splitlines() if l.strip()]


def cmd_list(args):
    hist = series_rows(read_history())
    if hist:
        print(f"series {hist[-1].get('cfg')}: {(hist[-1].get('env') or {}).get('image', '?')}, {len(hist)} rows")
    rows = hist + read_elo_rows()
    for metric, (label, unit, lower) in METRICS.items():
        recs = records(points(rows, metric), lower, metric)
        print(f"\n== {label} ({'lower' if lower else 'higher'} is better) ==")
        for r in recs:
            d = time.strftime("%Y-%m-%d", time.gmtime(r["ts"]))
            if r["improvement_pct"] is None:
                imp = ""
            elif unit == "Elo":
                imp = f"  +{r['improvement_abs']:.0f}"
            else:
                imp = f"  -{r['improvement_pct']:.1f}%" if lower else f"  +{r['improvement_pct']:.1f}%"
            print(f"  {d}  {r['short']}  {r['value']:>12,.0f} {unit}{imp:>9}  held {r.get('held_days', 0):>6} d  {r['subject'][:60]}")


# ----------------------------------------------------------------------------- doctor


def cmd_doctor(args):
    ok = True

    def check(name, good, detail=""):
        nonlocal ok
        ok &= bool(good)
        print(f"  [{'ok' if good else '!!'}] {name} {detail}")

    kind = args.builder or CONFIG.get("builder", "native")
    check("taskset", shutil.which("taskset"))
    build = CONFIG["image"]
    if kind == "podman":
        check("podman", shutil.which("podman"))
        r = subprocess.run(["podman", "image", "exists", CONFIG["image"]]) if shutil.which("podman") else None
        check("rust image present", r and r.returncode == 0,
              CONFIG["image"] + ("" if r and r.returncode == 0 else "  (podman pull it)"))
    else:
        check("cargo", shutil.which("cargo"))
        pin = CONFIG.get("native_toolchain")
        try:
            _env, rustc = rust_env(pin)
            build = f"native {rustc}"
            check("rustc", True, rustc + (f" (pinned to {pin} through rustup)" if pin and shutil.which("rustup") else ""))
        except SystemExit as e:
            check("rustc", False, str(e))
    env = env_info()
    check("governor", env["governor"] in ("performance",), f"{env['governor']} (performance is steadier; changing it needs root)")
    check("load", env["load1"] < 2.0, f"load1={env['load1']}")
    cpu = CONFIG["measure_cpu"]
    sib = ""
    try:
        sib = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text().strip()
    except OSError:
        pass
    print(f"  measuring on cpu {cpu} (siblings: {sib}); keep the sibling idle for best results")
    print(f"  builder {kind}, series {suite_hash(build)}, depth {CONFIG['depth']}, {len(load_suite())} positions")
    sys.exit(0 if ok else 1)


# ----------------------------------------------------------------------------- report


def cmd_report(args):
    import report as rpt  # sibling module

    rows = series_rows(read_history())
    out = Path(args.output)
    # Elo ratings come from elo.py, one row per rated version; they join the speed rows as extra points.
    elo_rows = []
    if ELO_FILE.exists():
        for line in ELO_FILE.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                elo_rows.append({**r, "status": "ok"})
    rpt.write(rows, out, METRICS, points, records, anchor_for(rows[-1]["cfg"] if rows else None), CONFIG, fragment=args.fragment,
              extra_rows=elo_rows, sprt=read_sprt())
    print(f"wrote {out}")


def load_args(p):
    p.add_argument("--max-load", type=float, help="wait for the 1-min load average to drop below this before starting "
                   "(default: LEMONATE_BENCH_MAX_LOAD or config quiet_load)")
    p.add_argument("--noisy-load", type=float, help="flag the result NOISY if outside load passes this during the run "
                   "(default: LEMONATE_BENCH_NOISY_LOAD or config noisy_load)")
    p.add_argument("--no-wait", action="store_true", help="start at once (also LEMONATE_BENCH_NO_WAIT=1); "
                   "the run is still sampled and warned about")
    p.add_argument("--wait-timeout", type=float, help="seconds to wait for a quiet machine before giving up with "
                   f"exit {EXIT_BUSY} (default: LEMONATE_BENCH_WAIT_TIMEOUT or config quiet_wait_s)")


def builder_arg(p):
    p.add_argument("--builder", choices=["native", "podman"],
                   help="how to build: native cargo (default, see config.json) or the podman image")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("history")
    s.add_argument("--rev")
    s.add_argument("--limit", type=int)
    s.add_argument("--since", help="YYYY-MM-DD")
    s.set_defaults(fn=cmd_history)
    builder_arg(s)
    s = sub.add_parser("run")
    s.add_argument("revs", nargs="+")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_run)
    builder_arg(s)
    s = sub.add_parser("compare")
    s.add_argument("a")
    s.add_argument("b")
    s.add_argument("--runs", type=int, default=8)
    s.set_defaults(fn=cmd_compare)
    load_args(s)
    builder_arg(s)
    s = sub.add_parser("check", help="pre-push gate: is REV slower than its main base?")
    s.add_argument("rev", nargs="?", default="HEAD", help="commit to check, or WORKTREE (default HEAD)")
    s.add_argument("--base", help="baseline revision (default: merge-base with origin/main)")
    s.add_argument("--tolerance", type=float, help="allowed slowdown in percent (default from config.json)")
    s.add_argument("--cores", type=parse_cores,
                   help="hyperthread pairs of physical cores, e.g. 0+1,2+3 (default from config.json), or "
                   "'efficiency': base and candidate on separate E-cores (check_cores_efficiency), waiting on "
                   "and sampling only those cores' load, so a running SPRT on the P-cores does not block it")
    s.add_argument("--min-rounds", type=int, help="default 2 (efficiency: 8, the same number of pairs)")
    s.add_argument("--max-rounds", type=int, help="default 6 (efficiency: 24)")
    s.add_argument("--no-record", action="store_true", help="do not write the result to git notes")
    s.add_argument("--hook", action="store_true", help="reuse an earlier PASS for the same source pair")
    s.set_defaults(fn=cmd_check)
    load_args(s)
    s = sub.add_parser("checks", help="stored check results (and STS scores) along the history")
    s.add_argument("rev", nargs="?", default="HEAD")
    s.add_argument("--limit", type=int, default=100)
    s.add_argument("--no-sts", action="store_true", help="leave out the STS scores (refs/notes/sts)")
    s.set_defaults(fn=cmd_checks)
    s = sub.add_parser("sts", help="Strategic Test Suite score at a fixed node budget, stored in git notes")
    s.add_argument("revs", nargs="*", default=["HEAD"], help="commits, or WORKTREE (default HEAD)")
    s.add_argument("--nodes", type=int, action="append", help="node budget; repeat for several (default from config.json)")
    s.add_argument("--subset", choices=["full", "ci"], default="full", help="ci: the 150 positions tests/sts.rs runs")
    s.add_argument("--jobs", type=int, help="engines in parallel (default: CPUs - 2)")
    s.add_argument("--cpus", help="taskset CPU list for the engines (default: all)")
    s.add_argument("--moves", action="store_true", help="print each position's move and points")
    s.add_argument("--force", action="store_true", help="run even if a result for the same source is stored")
    s.add_argument("--no-record", action="store_true", help="do not write the result to git notes")
    s.set_defaults(fn=cmd_sts)
    s = sub.add_parser("sts-log", help="stored STS results along the history")
    s.add_argument("rev", nargs="?", default="HEAD")
    s.add_argument("--limit", type=int, default=100)
    s.set_defaults(fn=cmd_sts_log)
    sub.add_parser("list").set_defaults(fn=cmd_list)
    s = sub.add_parser("doctor")
    s.set_defaults(fn=cmd_doctor)
    builder_arg(s)
    s = sub.add_parser("report")
    s.add_argument("-o", "--output", default=str(BENCH / "report.html"))
    s.add_argument("--fragment", action="store_true",
                   help="omit doctype/html/head/body, for hosts that add their own (e.g. Artifacts)")
    s.set_defaults(fn=cmd_report)
    args = ap.parse_args()
    sys.path.insert(0, str(BENCH))
    sys.exit(args.fn(args) or 0)


if __name__ == "__main__":
    main()
