#!/usr/bin/env python3
"""SPSA tuning of the search constants in src/search/params.rs, OpenBench style.

The engine is a `--features tune` build: every tunable is a UCI spin option, and the `spsa`
command lists them as `NAME, int, default, min, max, c_end, r_end`. Each worker plays a batch
of game pairs (fastchess or cutechess-cli, one game at a time, colours swapped within a pair)
between theta+c*delta and theta-c*delta for a random +-1 vector delta, then moves theta by
r*c*(wins-losses)*delta. Workers run side by side, so the update rate scales with cores.

    spsa.py new NAME --games 30000 [--rev HEAD | --engine BIN] [--tc 5+0.05] [--workers 16]
                     [--batch-pairs 4] [--hash 16] [--cpus 0-15] [--params A,B,...] [--seed N]
                     [--lock FILE | --no-lock] [--book EPD] [--tool fastchess|cutechess] [--tool-bin PATH]
    spsa.py run NAME          start or resume (a killed run loses only its unfinished batches)
    spsa.py stop NAME         SIGTERM a running driver; `run` resumes it
    spsa.py status NAME       progress, Elo of plus vs minus, theta against the start
    spsa.py patch NAME [--src src/search/params.rs]   write the rounded theta into the table

State lives in bench/.work/spsa/NAME/: config.json (fixed at `new`), state.json (theta and
counters, rewritten atomically after every batch), log.jsonl (one line per finished batch:
iteration, result, Elo, theta). Python 3 stdlib only.

Schedule (OpenBench's): N = games / 2 iterations, one per game pair, A = N / 10,
alpha = 0.602, gamma = 0.101. Per parameter c = c_end * N^gamma, a = r_end * c_end^2 * (A + N)^alpha;
at iteration k, c_k = c / (k + 1)^gamma, a_k = a / (A + k + 1)^alpha, r_k = a_k / c_k^2.
A batch dispatched at iteration k uses c_k and r_k and advances k by its pairs.
"""
import argparse
import ctypes
import fcntl
import hashlib
import io
import json
import math
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
WORK = Path(os.environ.get("LEMONATE_SPSA_WORK") or BENCH / ".work" / "spsa")
ALPHA, GAMMA = 0.602, 0.101
NAME_OK = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
# Abort when this many batches in a row produce no games: the setup is broken, not unlucky.
MAX_FAILS = 5
# Seconds to wait after a failed batch, doubled per failure in a row (capped at 60).
BACKOFF_S = float(os.environ.get("LEMONATE_SPSA_BACKOFF", "1"))


# ---------------------------------------------------------------- SPSA math

def parse_spec(text):
    """Parameters from the engine's `spsa` reply (OpenBench's input format)."""
    params = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 7 or parts[1] not in ("int", "float"):
            continue
        name, kind = parts[0], parts[1]
        default, lo, hi, c_end, r_end = map(float, parts[2:])
        params.append({"name": name, "int": kind == "int", "default": default, "min": lo, "max": hi,
                       "c_end": c_end, "r_end": r_end})
    return params


def schedule(param, n_iter):
    """The constants (c, a, A) of one parameter for a run of n_iter iterations."""
    big_a = 0.1 * n_iter
    c = param["c_end"] * n_iter ** GAMMA
    a = param["r_end"] * param["c_end"] ** 2 * (big_a + n_iter) ** ALPHA
    return c, a, big_a


def step(param, n_iter, k):
    """(c_k, r_k) at iteration k (0-based)."""
    c, a, big_a = schedule(param, n_iter)
    c_k = c / (k + 1) ** GAMMA
    a_k = a / (big_a + k + 1) ** ALPHA
    return c_k, a_k / c_k ** 2


def clamp(x, p):
    return min(p["max"], max(p["min"], x))


def engine_value(x, p):
    return int(round(x)) if p["int"] else round(x, 4)


def perturb(theta, params, n_iter, k, rng):
    """Draw delta and return (delta, c_k, r_k, plus, minus) as dicts by name."""
    delta, ck, rk, plus, minus = {}, {}, {}, {}, {}
    for p in params:
        n = p["name"]
        delta[n] = rng.choice((-1, 1))
        ck[n], rk[n] = step(p, n_iter, k)
        plus[n] = engine_value(clamp(theta[n] + ck[n] * delta[n], p), p)
        minus[n] = engine_value(clamp(theta[n] - ck[n] * delta[n], p), p)
    return delta, ck, rk, plus, minus


def update(theta, params, delta, ck, rk, wins, losses):
    """theta after a batch in which the plus side scored wins-losses."""
    out = dict(theta)
    for p in params:
        n = p["name"]
        out[n] = clamp(theta[n] + rk[n] * ck[n] * (wins - losses) * delta[n], p)
    return out


def elo(w, l, d):
    n = w + l + d
    if not n:
        return None
    s = (w + d / 2) / n
    if s <= 0 or s >= 1:
        return None
    return -400 * math.log10(1 / s - 1)


# ---------------------------------------------------------------- games

PGN_TAG = re.compile(r'^\[(\w+) "(.*)"\]\s*$')


def parse_pgn(text, plus="plus", minus="minus"):
    """(wins, losses, draws, time forfeits) of `plus` in a PGN file."""
    w = l = d = tf = 0
    tags = {}

    def flush():
        nonlocal w, l, d, tf
        if not tags:
            return
        white, black, res = tags.get("White"), tags.get("Black"), tags.get("Result")
        if {white, black} == {plus, minus} and res in ("1-0", "0-1", "1/2-1/2"):
            if res == "1/2-1/2":
                d += 1
            elif (res == "1-0") == (white == plus):
                w += 1
            else:
                l += 1
            if "time" in tags.get("Termination", "").lower():
                tf += 1

    in_tags = False
    for line in text.splitlines():
        m = PGN_TAG.match(line)
        if m:
            if not in_tags:
                flush()
                tags = {}
                in_tags = True
            tags[m.group(1)] = m.group(2)
        elif line.strip():
            in_tags = False
    flush()
    return w, l, d, tf


def sample_book(book, n, rng, out):
    """Write n random openings of `book` to `out`. Seeking to random offsets instead of loading the
    file keeps each batch's match tool small: the research book is 175 MB, and every fastchess
    process would hold a copy."""
    size = os.path.getsize(book)
    lines = []
    with open(book, "rb") as f:
        while len(lines) < n:
            f.seek(rng.randrange(size))
            f.readline()  # skip to the start of the next line
            line = f.readline() or (f.seek(0) or f.readline())
            if line.strip():
                lines.append(line.strip())
    out.write_bytes(b"\n".join(lines) + b"\n")


def match_cmd(cfg, plus, minus, pairs, pgn, seed, book=None):
    """The fastchess / cutechess-cli command for one batch."""
    eng = cfg["engine"]

    def side(name, values):
        return ["-engine", f"cmd={eng}", f"name={name}"] + [f"option.{k}={v}" for k, v in values.items()]

    common = ["-each", "proto=uci", f"tc={cfg['tc']}", f"option.Hash={cfg['hash']}", "option.Threads=1",
              "-games", "2", "-repeat", "-rounds", str(pairs), "-concurrency", "1",
              "-openings", f"file={book or cfg['book']}", "format=epd", "order=sequential",
              "-srand", str(seed),
              "-resign", "movecount=3", "score=400", "-draw", "movenumber=40", "movecount=8", "score=10"]
    if cfg["tool"] == "fastchess":
        out = ["-pgnout", f"file={pgn}"]
    else:
        out = ["-pgnout", str(pgn)]
    cmd = [cfg["tool_bin"]] + side("plus", plus) + side("minus", minus) + common + out
    prefix = ["nice", "-n", str(cfg.get("nice", 10))]
    if cfg.get("cpus"):
        prefix = ["taskset", "-c", cfg["cpus"]] + prefix
    return prefix + cmd


def _die_with_parent():
    """Child processes get SIGKILL if the driver dies, so a killed run leaves no matches behind."""
    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
    except OSError:
        pass
    os.setpgrp()


def play(cfg, plus, minus, pairs, seed, tmp):
    """Play one batch in its own directory; returns (w, l, d, tf, error text or None)."""
    tmp.mkdir(parents=True, exist_ok=True)
    pgn = tmp / "games.pgn"
    book = tmp / "book.epd"
    sample_book(cfg["book"], pairs, random.Random(seed), book)
    cmd = match_cmd(cfg, plus, minus, pairs, pgn, seed, book)
    with open(tmp / "log", "wb") as lf:
        proc = subprocess.Popen(cmd, cwd=tmp, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                preexec_fn=_die_with_parent)
        with RUNNING_LOCK:
            RUNNING.add(proc)
        rc = proc.wait()
        with RUNNING_LOCK:
            RUNNING.discard(proc)
    text = pgn.read_text(errors="replace") if pgn.exists() else ""
    w, l, d, tf = parse_pgn(text)
    err = None
    if w + l + d != 2 * pairs:
        tail = (tmp / "log").read_text(errors="replace")[-600:]
        err = f"rc={rc}, {w + l + d} of {2 * pairs} games; log tail: {tail}"
    return w, l, d, tf, err


RUNNING = set()
RUNNING_LOCK = threading.Lock()


# ---------------------------------------------------------------- state

def run_dir(name):
    if not NAME_OK.fullmatch(name) or ".." in name:
        sys.exit(f"bad run name '{name}'")
    return WORK / name


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load(name):
    d = run_dir(name)
    if not (d / "config.json").exists():
        sys.exit(f"no run '{name}' (create it with `spsa.py new`)")
    return d, json.loads((d / "config.json").read_text()), json.loads((d / "state.json").read_text())


class Tuner:
    """Shared state of a run; workers call `dispatch` and `finish` under its lock."""

    def __init__(self, d, cfg, state, play_fn=play):
        self.d, self.cfg, self.state = d, cfg, state
        self.params = [p for p in cfg["params"] if p["name"] in cfg["tuned"]]
        self.fixed = {p["name"]: int(p["default"]) for p in cfg["params"] if p["name"] not in cfg["tuned"]}
        self.lock = threading.Lock()
        self.play_fn = play_fn
        self.stop = threading.Event()
        self.fails = 0
        self.error = None

    @property
    def n_iter(self):
        return self.cfg["games"] // 2

    def dispatch(self):
        """Next batch, or None when the run is fully dispatched."""
        with self.lock:
            st = self.state
            k = st["dispatched"]
            if k >= self.n_iter or self.stop.is_set():
                return None
            pairs = min(self.cfg["batch_pairs"], self.n_iter - k)
            batch = st["next_batch"]
            st["next_batch"] += 1
            st["dispatched"] += pairs
            rng = random.Random(f"{self.cfg['seed']}:{batch}")
            delta, ck, rk, plus, minus = perturb(st["theta"], self.params, self.n_iter, k, rng)
            return {"batch": batch, "k": k, "pairs": pairs, "delta": delta, "ck": ck, "rk": rk,
                    "plus": {**self.fixed, **plus}, "minus": {**self.fixed, **minus},
                    "seed": rng.randrange(1, 2**31)}

    def finish(self, b, w, l, d, tf, err):
        with self.lock:
            st = self.state
            if err:
                st["dispatched"] -= b["pairs"]  # give the iterations back; theta is unchanged
                self.fails += 1
                self._log({"t": int(time.time()), "batch": b["batch"], "k": b["k"], "error": err})
                if self.fails >= MAX_FAILS:
                    self.error = f"{MAX_FAILS} batches in a row failed; last: {err}"
                    self.stop.set()
                return
            self.fails = 0
            st["theta"] = update(st["theta"], self.params, b["delta"], b["ck"], b["rk"], w, l)
            st["pairs_done"] += b["pairs"]
            st["games"] += w + l + d
            st["w"] += w
            st["l"] += l
            st["d"] += d
            st["time_forfeits"] += tf
            # Iterations are counted by finished pairs; a crash loses only unfinished batches.
            st["dispatched"] = max(st["dispatched"], st["pairs_done"])
            write_json(self.d / "state.json", st)
            e = elo(w, l, d)
            self._log({"t": int(time.time()), "batch": b["batch"], "k": b["k"], "pairs": b["pairs"],
                       "w": w, "l": l, "d": d, "tf": tf, "elo": None if e is None else round(e, 1),
                       "games": st["games"], "plus": b["plus"], "minus": b["minus"],
                       "theta": {k: round(v, 3) for k, v in st["theta"].items()}})

    def _log(self, row):
        with open(self.d / "log.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")

    def worker(self, wid):
        while not self.stop.is_set():
            b = self.dispatch()
            if b is None:
                return
            tmp = self.d / "batches" / f"w{wid}"
            if tmp.exists():
                shutil.rmtree(tmp)
            try:
                w, l, d, tf, err = self.play_fn(self.cfg, b["plus"], b["minus"], b["pairs"], b["seed"], tmp)
            except Exception as ex:  # noqa: BLE001 - one bad batch must not kill the run
                w = l = d = tf = 0
                err = f"{type(ex).__name__}: {ex}"
            if self.stop.is_set() and err:
                return  # interrupted mid-batch: drop it silently, a resume replays the iterations
            self.finish(b, w, l, d, tf, err)
            if err:
                time.sleep(min(60, 2 ** self.fails) * BACKOFF_S)

    def run(self):
        # Batches dispatched but not finished when the run stopped are replayed.
        with self.lock:
            self.state["dispatched"] = self.state["pairs_done"]
        threads = [threading.Thread(target=self.worker, args=(i,), daemon=True) for i in range(self.cfg["workers"])]
        for t in threads:
            t.start()
        for t in threads:
            while t.is_alive():
                t.join(0.5)
        return self.error


# ---------------------------------------------------------------- commands

def build_engine(rev, out):
    """Release `--features tune` build of git revision `rev`, with the compiler and flags sprt.py
    uses for its matches."""
    import sprt
    commit = sprt.resolve(rev)
    env, _rustc = sprt.rust_env()
    env["CARGO_TARGET_DIR"] = str(WORK / "target")
    with tempfile.TemporaryDirectory(dir=WORK) as src:
        data = subprocess.run(["git", "-C", str(ROOT), "archive", commit], capture_output=True, check=True).stdout
        with tarfile.open(fileobj=io.BytesIO(data)) as tf:
            tf.extractall(src, filter="data")
        r = subprocess.run(["cargo", "build", "--release", "--features", "tune", "--bin", "lemonate"],
                           cwd=src, env=env, capture_output=True, text=True)
        if r.returncode:
            sys.exit(f"tune build of {commit[:12]} failed:\n{r.stderr[-2000:]}")
    shutil.copy2(WORK / "target" / "release" / "lemonate", out)
    return commit


def engine_spec(binary):
    r = subprocess.run([str(binary)], input="spsa\nquit\n", capture_output=True, text=True, timeout=30)
    params = parse_spec(r.stdout)
    if not params:
        sys.exit(f"{binary} lists no tunables: is it a `--features tune` build?")
    return params


def cmd_new(args):
    d = run_dir(args.name)
    if d.exists() and not args.force:
        sys.exit(f"{d} exists; pick another name or --force")
    if not args.book or not args.tool_bin:
        import sprt  # the pinned fastchess and the research book, as the SPRT matches use them
        if args.tool == "fastchess" and not args.tool_bin:
            args.tool_bin = str(sprt.ensure_fastchess())
        if not args.book:
            args.book = str(sprt.ensure_book())
    if not args.tool_bin:
        sys.exit("--tool-bin is required with --tool cutechess")
    book = Path(args.book).resolve()
    tool_bin = shutil.which(args.tool_bin) or str(Path(args.tool_bin).resolve())
    for f in (book, Path(tool_bin)):
        if not f.exists():
            sys.exit(f"missing {f}")
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    eng = d / "lemonate-tune"
    commit = None
    if args.engine:
        shutil.copy2(args.engine, eng)
    else:
        commit = build_engine(args.rev, eng)
    params = engine_spec(eng)
    names = [p["name"] for p in params]
    tuned = args.params.split(",") if args.params else names
    unknown = set(tuned) - set(names)
    if unknown:
        sys.exit(f"not tunables: {', '.join(sorted(unknown))}")
    if args.no_lock:
        args.lock = None
    elif not args.lock:
        import sprt
        args.lock = str(sprt.LOCAL_LOCK)
    cfg = {"name": args.name, "engine": str(eng), "engine_sha256": hashlib.sha256(eng.read_bytes()).hexdigest(),
           "commit": commit, "tool": args.tool, "tool_bin": tool_bin, "book": str(book), "tc": args.tc,
           "hash": args.hash, "games": args.games, "batch_pairs": args.batch_pairs, "workers": args.workers,
           "cpus": args.cpus, "nice": 10, "seed": args.seed if args.seed is not None else random.randrange(2**31),
           "lock": args.lock, "params": params, "tuned": tuned, "created": int(time.time())}
    write_json(d / "config.json", cfg)
    theta = {p["name"]: p["default"] for p in params if p["name"] in tuned}
    state = {"theta": theta, "dispatched": 0, "pairs_done": 0, "next_batch": 0, "games": 0,
             "w": 0, "l": 0, "d": 0, "time_forfeits": 0}
    write_json(d / "state.json", state)
    print(f"created {d}: {len(tuned)} parameters, {args.games} games, {args.workers} workers x "
          f"{args.batch_pairs} pairs, tc {args.tc}")
    print(f"start it with: {Path(__file__).resolve()} run {args.name}")


def cmd_run(args):
    d, cfg, state = load(args.name)
    lock_file = None
    if cfg.get("lock"):
        lock_file = open(cfg["lock"], "a")
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"waiting for {cfg['lock']} (another match holds the machine) ...", flush=True)
            fcntl.flock(lock_file, fcntl.LOCK_EX)
    own = open(d / "run.lock", "a")
    try:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f"'{args.name}' is already running")
    (d / "pid").write_text(f"{os.getpid()}\n")
    state["session"] = {"t": int(time.time()), "games": state["games"]}
    tuner = Tuner(d, cfg, state)

    def on_signal(signum, _frame):
        tuner.stop.set()
        with RUNNING_LOCK:
            for p in list(RUNNING):
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    print(f"{args.name}: resuming at {state['pairs_done']} of {cfg['games'] // 2} pairs" if state["pairs_done"]
          else f"{args.name}: starting, {cfg['games'] // 2} pairs", flush=True)
    err = tuner.run()
    with tuner.lock:
        write_json(d / "state.json", tuner.state)
    if err:
        sys.exit(f"{args.name}: stopped: {err}")
    if tuner.stop.is_set():
        print(f"{args.name}: interrupted at {tuner.state['pairs_done']} pairs; `run` resumes it")
        sys.exit(130)
    print(f"{args.name}: finished, {tuner.state['games']} games")
    status_print(args.name)


def status_print(name):
    d, cfg, st = load(name)
    params = {p["name"]: p for p in cfg["params"]}
    n_iter = cfg["games"] // 2
    rows = [json.loads(line) for line in (d / "log.jsonl").read_text().splitlines()] if (d / "log.jsonl").exists() else []
    ok = [r for r in rows if "error" not in r]
    errors = len(rows) - len(ok)
    line = f"{name}: {st['games']} / {cfg['games']} games ({100 * st['pairs_done'] / n_iter:.1f}%)"
    e = elo(st["w"], st["l"], st["d"])
    line += f"  plus vs minus {st['w']}-{st['l']}-{st['d']}" + (f" ({e:+.1f} Elo)" if e is not None else "")
    line += f"  time forfeits {st['time_forfeits']}  failed batches {errors}"
    # The rate of the latest `run` (a pause before a resume would dilute an overall one).
    sess = st.get("session")
    if sess and ok:
        span = ok[-1]["t"] - sess["t"]
        games = st["games"] - sess["games"]
        if span > 60 and games:
            rate = games / span * 3600
            left = (cfg["games"] - st["games"]) / rate
            line += f"  {rate:.0f} games/h, {left:.1f} h left"
    print(line)
    print(f"{'parameter':<28}{'start':>8}{'theta':>10}{'engine':>8}{'range':>14}{'moved/c_end':>13}")
    for n, x in st["theta"].items():
        p = params[n]
        rng = "%d..%d" % (p["min"], p["max"])
        print(f"{n:<28}{p['default']:>8.0f}{x:>10.2f}{engine_value(x, p):>8}"
              f"{rng:>14}{(x - p['default']) / p['c_end']:>+13.2f}")


def cmd_stop(args):
    """SIGTERM the running driver: it kills its matches, saves state and exits; `run` resumes."""
    d, _cfg, _st = load(args.name)
    own = open(d / "run.lock", "a")
    try:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sys.exit(f"'{args.name}' is not running")
    except BlockingIOError:
        pass
    pid = int((d / "pid").read_text())
    os.kill(pid, signal.SIGTERM)
    print(f"sent SIGTERM to {pid}; `spsa.py run {args.name}` resumes it")


def cmd_status(args):
    status_print(args.name)


ROW = re.compile(r"^(\s*)([A-Z][A-Z0-9_]*) = (-?\d+), (-?\d+), (-?\d+), ([\d.]+);", re.M)


def patch_text(text, values):
    """params.rs with the defaults in `values` (name -> int); other rows untouched."""
    seen = set()

    def sub(m):
        name = m.group(2)
        if name not in values:
            return m.group(0)
        seen.add(name)
        lo, hi = int(m.group(4)), int(m.group(5))
        v = min(hi, max(lo, int(values[name])))
        return f"{m.group(1)}{name} = {v}, {lo}, {hi}, {m.group(6)};"

    out = ROW.sub(sub, text)
    missing = set(values) - seen
    if missing:
        raise ValueError(f"rows not found in params.rs: {', '.join(sorted(missing))}")
    return out


def cmd_patch(args):
    d, cfg, st = load(args.name)
    params = {p["name"]: p for p in cfg["params"]}
    values = {n: engine_value(x, params[n]) for n, x in st["theta"].items()}
    src = Path(args.src)
    old = src.read_text()
    new = patch_text(old, values)
    src.write_text(new)
    diff = subprocess.run(["git", "-C", str(src.parent), "diff", "--", src.name], capture_output=True, text=True).stdout
    (d / "tuned.diff").write_text(diff)
    print(diff or "no change")
    print(f"wrote {src} (diff also in {d / 'tuned.diff'})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("new", help="create a run")
    s.add_argument("name")
    g = s.add_mutually_exclusive_group()
    g.add_argument("--rev", default="HEAD", help="git revision to build with --features tune (default HEAD)")
    g.add_argument("--engine", help="an existing tune build instead")
    s.add_argument("--games", type=int, required=True, help="total games (2 per iteration)")
    s.add_argument("--book", help="EPD opening book (default: the research book, fetched like sprt.py does)")
    s.add_argument("--tool", choices=("fastchess", "cutechess"), default="fastchess")
    s.add_argument("--tool-bin", help="fastchess or cutechess-cli binary (default: the fastchess pinned in bench/fastchess.nix)")
    s.add_argument("--tc", default="5+0.05")
    s.add_argument("--hash", type=int, default=16)
    s.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                   help="batches played at once, one game each (default: cpus - 1)")
    s.add_argument("--batch-pairs", type=int, default=4, help="game pairs per batch (default 4)")
    s.add_argument("--cpus", help="taskset cpu list for the matches, e.g. 0-15")
    s.add_argument("--params", help="comma-separated subset to tune (the rest stay at their defaults)")
    s.add_argument("--seed", type=int)
    s.add_argument("--lock", help="flock held while the run plays (default: sprt.py's machine-wide match lock, "
                   "~/.cache/lemonate-sprt.lock, so SPSA and SPRT matches take turns instead of sharing cores)")
    s.add_argument("--no-lock", action="store_true", help="take no lock")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_new)
    s = sub.add_parser("run", help="start or resume a run")
    s.add_argument("name")
    s.set_defaults(fn=cmd_run)
    s = sub.add_parser("stop", help="stop a running run (resume it with `run`)")
    s.add_argument("name")
    s.set_defaults(fn=cmd_stop)
    s = sub.add_parser("status")
    s.add_argument("name")
    s.set_defaults(fn=cmd_status)
    s = sub.add_parser("patch", help="write the rounded theta into params.rs")
    s.add_argument("name")
    s.add_argument("--src", default=str(ROOT / "src" / "search" / "params.rs"))
    s.set_defaults(fn=cmd_patch)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
