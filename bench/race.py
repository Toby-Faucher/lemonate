"""Race 2-6 candidates against one base in one job: `bench/sprt.py race ...` (the code is here).

Every arm is an ordinary SPRT of its candidate against the shared base, with its own pentanomial LLR,
bounds and error rates; the race only plays them together:

- One controller holds the machine for the whole race (on bawn the SPRT lock, so normal matches queue
  behind it, and it queues behind them). Workers play small batches of game pairs, each batch its own
  fastchess: on bawn 16 workers at one game at a time on the P-cores (like `spsa.py`), on the batch host
  one batch at a time at the host's game count (one match process on the slice).
- Each batch goes to the live arm with the fewest pairs played or in play, so the arms move in lockstep
  and their games are interleaved on the same cores at the same time. Pair k of every arm is played on
  opening k of one seeded sample of the research book, so all arms also see the same openings.
- After each batch the arm's LLR (the logistic pentanomial LLR `status` computes) is compared with its
  Wald bounds. H0 ends the arm and its share of the machine goes to the arms still playing. H1 ends it as
  a winner, to be confirmed by a normal SPRT. The cap, or the per-arm budget `--arm-games`, ends it
  undecided. Batches of an arm still in play when it ends are stopped and not counted.
- Each arm is also a normal match (bench/.work/sprt/ARM.json and ARM/ with config.json, games.pgn,
  started, finished), so `status`, `wait`, `queue`, `record` and `autorecord` work on it.

    sprt.py race start RACE BASE ARM=CAND ARM=CAND [...] [--elo0 0] [--elo1 10] [--guard] [--alpha A] [--beta B]
                       [--games N] [--arm-games N] [--tc 10+0.1] [--runner bawn|batch] [--batch-pairs P] [--seed S]
    sprt.py race status [RACE...]       the race and its arms; the confirm command for each winner
    sprt.py race cancel RACE            stop the whole race (`sprt.py cancel ARM` drops one arm, the rest play on)
    sprt.py race resume RACE            continue a stopped race from its saved state
    sprt.py race power [--arm-games N]  simulated error rates and games per arm, with and without a budget

Error rates, per arm (the README's "Racing candidates" has the details): P(H1) for a true Elo <= elo0 is
alpha, as for any SPRT here (Wald's approximation; the rigorous bound is alpha / (1 - beta), and stopping
an arm without H1 can only lower it). P(no H1) at elo1 is beta, plus what `--arm-games` costs (see
`race power`). Across K arms the chance that at least one arm with no real gain reads H1 is up to K * alpha
(6 arms at alpha 0.05: up to 0.3), and a winner's Elo is biased up: a race H1 is a screen, and a winner
needs a normal SPRT before it is merged. The race does not cut the games each arm needs (with the same
alpha and beta no test needs fewer games on average than the SPRT at elo0 or at elo1); it runs the tests
side by side.
"""
import argparse
import fcntl
import json
import math
import os
import random
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import batch
import spsa
import sprt

MIN_ARMS, MAX_ARMS = 2, 6
# Pairs per batch. bawn: 4 pairs (8 games at one game at a time, a few minutes at 10+0.1) on each of 16
# workers. The batch host: one fastchess at a time playing `threads` games at once, so a batch of 32 pairs
# (64 games) keeps its 8 threads busy and pays the job start and the polling once per 64 games.
BATCH_PAIRS = {"bawn": 4, "batch": 32}
MAX_FAILS = 5  # batches in a row that fail: the setup is broken, the race stops
BACKOFF_S = float(os.environ.get("LEMONATE_RACE_BACKOFF", "1"))
WAIT_S = 0.2  # a worker with nothing to dispatch looks again after this
POLL_S = 15  # the batch host's job state is read this often
UNREACHABLE_POLLS = 20  # about 5 minutes of a batch host that cannot be reached, then the race stops
# The batch runner's own lock: two races never share the batch slot (a plain `start --runner batch` does not
# take it; `race start` refuses while one of this worktree's batch matches is live).
BATCH_LOCK = sprt.CACHE / "lemonate-sprt-batch.lock"
RACES = "_races"  # under bench/.work/sprt; a leading '_' is never a match name, so no match dir collides with it
CELLS = ("LL", "LD", "WL", "DD", "WD", "WW")
CELL_OF = {(0.0, 0.0): "LL", (0.0, 0.5): "LD", (0.0, 1.0): "WL", (0.5, 0.5): "DD", (0.5, 1.0): "WD", (1.0, 1.0): "WW"}
ROUND = re.compile(r'^\[Round "([^"]*)"\]', re.M)


def race_dir(name):
    return sprt.WORK / RACES / sprt.check_name(name)


def parse_arms(specs):
    """[(name, rev)] from NAME=REV arguments: 2 to 6 arms with distinct names that are valid match names."""
    arms = []
    for spec in specs:
        name, sep, rev = spec.partition("=")
        if not sep or not rev:
            sys.exit(f"arm '{spec}': write it as NAME=REV (NAME is the arm's match name)")
        arms.append((sprt.check_name(name), rev))
    if not MIN_ARMS <= len(arms) <= MAX_ARMS:
        sys.exit(f"a race takes {MIN_ARMS} to {MAX_ARMS} arms, not {len(arms)}")
    names = [a for a, _ in arms]
    if len(set(names)) != len(names):
        sys.exit("arm names must differ")
    return arms


# ---------------------------------------------------------------- an arm's score

def penta(cells):
    return [cells["LL"], cells["LD"], cells["WL"] + cells["DD"], cells["WD"], cells["WW"]]


def wld(cells):
    w = cells["WL"] + cells["WD"] + 2 * cells["WW"]
    l = 2 * cells["LL"] + cells["LD"] + cells["WL"]
    d = cells["LD"] + 2 * cells["DD"] + cells["WD"]
    return w, l, d


def cell(scores):
    """The pentanomial cell of a pair from the candidate's two game scores."""
    return CELL_OF[tuple(sorted(scores))]


def judge(cells, cfg):
    """(H1, H0 or None, LLR or None) of an arm's pairs: the logistic pentanomial LLR against the unrounded
    Wald bounds of the race's alpha and beta, as `sprt.py status` computes it from the arm's config.json."""
    st = sprt.penta_stats(penta(cells), cfg["elo0"], cfg["elo1"], cfg["alpha"], cfg["beta"])
    if st.get("llr") is None:
        return None, None
    return sprt.decide(st["llr"], st["llr_bounds_exact"])[0], st["llr"]


def tag_rounds(pgn, start):
    """A batch's PGN with its Round tags made unique within the arm: both games of a pair keep one tag."""
    return ROUND.sub(lambda m: f'[Round "p{start}.{m.group(1)}"]', pgn)


# ---------------------------------------------------------------- the controller

class Race:
    """The state of a race; workers call `dispatch` and `finish` under its lock. state.json is rewritten after
    every change, together with the length of each arm's games.pgn, so a killed race resumes exactly: batches
    in play are played again, a games.pgn longer than its saved length is cut back."""

    def __init__(self, d, cfg, state, play_fn):
        self.d, self.cfg, self.state, self.play_fn = Path(d), cfg, state, play_fn
        self.order = [a["name"] for a in cfg["arms"]]
        self.arms = {a["name"]: a for a in cfg["arms"]}
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.jobs = {}
        self.fails = 0
        self.error = None
        self.openings = (self.d / "openings.epd").read_text().splitlines()
        for st in state["arms"].values():  # in play when the last run stopped: play them again
            st["retry"] = sorted(st["retry"] + [[int(s), p] for s, p in st["issued"].items()])
            st["issued"] = {}

    @staticmethod
    def new_state(cfg):
        return {"arms": {a["name"]: {"status": "live", "next": 0, "retry": [], "issued": {}, "pairs": 0,
                                     "cells": dict.fromkeys(CELLS, 0), "llr": None, "pgn_bytes": 0}
                         for a in cfg["arms"]}}

    @classmethod
    def load(cls, d, play_fn):
        d = Path(d)
        cfg = json.loads((d / "race.json").read_text())
        sf = d / "state.json"
        state = json.loads(sf.read_text()) if sf.exists() else cls.new_state(cfg)
        race = cls(d, cfg, state, play_fn)
        for arm in race.order:
            st = state["arms"][arm]
            pgn = race.arm_dir(arm) / "games.pgn"
            if pgn.exists() and pgn.stat().st_size > st["pgn_bytes"]:
                with open(pgn, "r+b") as f:  # a batch appended after the last save: it is played again
                    f.truncate(st["pgn_bytes"])
            race.write_score(arm)
            if st["status"] in ("H0", "H1", "budget", "cap"):
                race.write_finished(arm)
        return race

    def limit(self):
        """Pairs per arm: the budget's, else the cap's."""
        return (self.cfg["budget"] or self.cfg["game_cap"]) // 2

    def arm_dir(self, arm):
        return Path(self.cfg["work"]) / arm

    def say(self, msg):
        print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)

    def event(self, row):
        with open(self.d / "events.jsonl", "a") as f:
            f.write(json.dumps(dict(t=int(time.time()), **row)) + "\n")

    def save(self):
        spsa.write_json(self.d / "state.json", self.state)

    def write_score(self, arm):
        """The arm's config.json in the shape fastchess saves, so `status` reads the arm like any match."""
        st = self.state["arms"][arm]
        w, l, d = wld(st["cells"])
        stats = {"wins": w, "losses": l, "draws": d, **{f"penta_{c}": st["cells"][c] for c in CELLS}}
        spsa.write_json(self.arm_dir(arm) / "config.json", {"stats": {"new vs old": stats}, "race": self.cfg["name"]})

    def write_finished(self, arm):
        f = self.arm_dir(arm) / "finished"
        if not f.exists():
            f.write_text(f"finished={int(time.time())} rc=0 race={self.state['arms'][arm]['status']}\n")

    def stop_jobs(self, arm=None):
        """Stop the batches in play (of one arm, or all): a local fastchess is killed with its process group, a
        batch-host job is stopped by its worker, which watches the job's `cancel`."""
        for job in list(self.jobs.values()):
            if arm is None or job["arm"] == arm:
                job["cancel"].set()
                proc = job.get("proc")
                if proc is not None and proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except (ProcessLookupError, PermissionError):
                        pass

    def _drop_cancelled(self):
        """An arm whose meta was renamed by `sprt.py cancel ARM` leaves the race; it gets no `finished`, so it
        reads CANCELLED."""
        for arm in self.order:
            st = self.state["arms"][arm]
            if st["status"] == "live" and not (Path(self.cfg["work"]) / f"{arm}.json").exists():
                st["status"] = "cancelled"
                self.stop_jobs(arm)
                self.event({"arm": arm, "end": "cancelled", "pairs": st["pairs"]})
                self.say(f"{arm}: cancelled by hand at {2 * st['pairs']} games")

    def _settle(self, arm, verdict=None):
        """End the arm if it has a verdict or has played all its pairs."""
        st = self.state["arms"][arm]
        if st["status"] != "live":
            return
        done = st["pairs"] >= self.limit()
        why = verdict or (("budget" if self.cfg["budget"] else "cap") if done else None)
        if not why:
            return
        st["status"] = why
        self.stop_jobs(arm)
        self.save()
        self.write_finished(arm)
        w, l, d = wld(st["cells"])
        self.event({"arm": arm, "end": why, "pairs": st["pairs"], "llr": st["llr"], "penta": penta(st["cells"])})
        self.say(f"{arm}: {why} at {2 * st['pairs']} games ({w}-{l}-{d}, LLR {st['llr']:.2f})"
                 + ("; a winner: confirm it with a normal SPRT" if why == "H1" else ""))

    def in_play(self, arm):
        st = self.state["arms"][arm]
        return st["pairs"] + sum(st["issued"].values())

    def dispatch(self):
        """The next batch for a worker, "wait" while only batches in play are left, None when the race is over."""
        with self.lock:
            if self.stop.is_set():
                return None
            self._drop_cancelled()
            arms = self.state["arms"]
            ready = [a for a in self.order if arms[a]["status"] == "live"
                     and (arms[a]["retry"] or arms[a]["next"] < self.limit())]
            if not ready:
                return "wait" if self.jobs else None
            # Lockstep: the arm furthest behind goes first, so no arm runs ahead of the others in time.
            arm = min(ready, key=lambda a: (self.in_play(a), self.order.index(a)))
            st = arms[arm]
            if st["retry"]:
                start, pairs = st["retry"].pop(0)
            else:
                start, pairs = st["next"], min(self.cfg["batch_pairs"], self.limit() - st["next"])
                st["next"] += pairs
            st["issued"][str(start)] = pairs
            job = {"id": f"{arm}-p{start}", "arm": arm, "start": start, "pairs": pairs,
                   "cancel": threading.Event(), "proc": None}
            self.jobs[job["id"]] = job
            self.save()
            return job

    def finish(self, job, pgn, err):
        with self.lock:
            self.jobs.pop(job["id"], None)
            arm = job["arm"]
            st = self.state["arms"][arm]
            st["issued"].pop(str(job["start"]), None)
            if st["status"] != "live":  # decided or cancelled while this batch played: not counted
                self.save()
                return
            if self.stop.is_set():  # the race is stopping: the batch is played again on resume
                st["retry"] = sorted(st["retry"] + [[job["start"], job["pairs"]]])
                self.save()
                return
            scores = [] if err else sprt.pair_scores(pgn or "")
            if not err and len(scores) != job["pairs"]:
                err = f"{len(scores)} of {job['pairs']} pairs in its PGN"
            if err:
                st["retry"] = sorted(st["retry"] + [[job["start"], job["pairs"]]])
                self.fails += 1
                self.event({"arm": arm, "start": job["start"], "error": err[-500:]})
                self.say(f"{arm}: batch at pair {job['start']} failed ({self.fails} in a row): {err[-300:]}")
                if self.fails >= MAX_FAILS:
                    self.error = f"{MAX_FAILS} batches in a row failed; last ({job['id']}): {err[-300:]}"
                    self.stop.set()
                    self.stop_jobs()
                self.save()
                return
            self.fails = 0
            with open(self.arm_dir(arm) / "games.pgn", "a") as f:
                f.write(tag_rounds(pgn, job["start"]))
            st["pgn_bytes"] = (self.arm_dir(arm) / "games.pgn").stat().st_size
            for sc in scores:
                st["cells"][cell(sc)] += 1
            st["pairs"] += job["pairs"]
            verdict, st["llr"] = judge(st["cells"], self.cfg)
            self.write_score(arm)
            self.event({"arm": arm, "start": job["start"], "pairs": job["pairs"],
                        "digits": "".join(str(int(2 * (a + b))) for a, b in scores), "llr": st["llr"]})
            self.save()
            self._settle(arm, verdict)

    def worker(self, wid):
        while True:
            job = self.dispatch()
            if job is None:
                return
            if job == "wait":
                time.sleep(WAIT_S)
                continue
            bdir = self.d / "batches" / f"w{wid}"
            shutil.rmtree(bdir, ignore_errors=True)
            bdir.mkdir(parents=True)
            fatal = None
            try:
                pgn, err = self.play_fn(self, job, bdir)
            except Fatal as ex:
                pgn, err, fatal = "", str(ex), str(ex)
            except (Exception, SystemExit) as ex:  # noqa: BLE001 - one bad batch must not kill the race
                pgn, err = "", f"{type(ex).__name__}: {ex}"
            self.finish(job, pgn, err)
            if fatal:
                with self.lock:
                    self.error = self.error or fatal
                    self.stop.set()
                    self.stop_jobs()
                return
            if err and not self.stop.is_set():
                self.stop.wait(min(60, 2 ** self.fails) * BACKOFF_S)

    def run(self):
        with self.lock:
            for arm in self.order:  # e.g. the last batch was counted but the race was killed before it ended the arm
                st = self.state["arms"][arm]
                if st["status"] == "live" and st["pairs"]:
                    self._settle(arm, judge(st["cells"], self.cfg)[0])
            self.save()
        threads = [threading.Thread(target=self.worker, args=(i,), daemon=True) for i in range(self.cfg["workers"])]
        for t in threads:
            t.start()
        for t in threads:
            while t.is_alive():
                t.join(0.5)
        return self.error


class Fatal(Exception):
    """A batch failure that must stop the race rather than be retried (a batch-host job that may still run)."""


# ---------------------------------------------------------------- playing a batch

def batch_book(race, job, bdir):
    """The batch's openings: pairs start..start+pairs-1 of the race's sample, the same for every arm."""
    book = bdir / "book.epd"
    book.write_text("\n".join(race.openings[job["start"]:job["start"] + job["pairs"]]) + "\n")
    return book


def local_cmd(cfg, cand, book, pgn, pairs):
    """One race batch on bawn: fastchess at one game at a time, no SPRT of its own, openings in file order,
    pinned and niced like a normal match."""
    cmd = sprt.fastchess_cmd(cfg["fastchess"], str(cand), cfg["base_bin"], str(book), str(pgn), pairs,
                             cfg["elo0"], cfg["elo1"], cfg["tc"], 1, cfg["alpha"], cfg["beta"],
                             concurrency=1, sprt_test=False, order="sequential")
    prefix = ["nice", "-n", "10"]
    if cfg.get("cpus"):
        prefix = ["taskset", "-c", cfg["cpus"]] + prefix
    return prefix + cmd


def play_local(race, job, bdir):
    """(PGN text, error or None) of one batch played here. The fastchess process group dies with the
    controller (PR_SET_PDEATHSIG) and is killed when its arm ends."""
    book = batch_book(race, job, bdir)
    pgn = bdir / "games.pgn"
    cmd = local_cmd(race.cfg, race.arms[job["arm"]]["bin"], book, pgn, job["pairs"])
    with open(bdir / "log", "wb") as lf:
        proc = subprocess.Popen(cmd, cwd=bdir, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                preexec_fn=spsa._die_with_parent)
        job["proc"] = proc
        if job["cancel"].is_set():
            race.stop_jobs(job["arm"])
        rc = proc.wait()
    text = pgn.read_text(errors="replace") if pgn.exists() else ""
    if rc:
        return text, f"rc={rc}; log tail: {(bdir / 'log').read_text(errors='replace')[-400:]}"
    return text, None


def remote_job(cfg, job):
    return batch.job_name(f"race-{cfg['name']}-{job['id']}", cfg["dir"])


def play_remote(race, job, bdir):
    """(PGN text, error or None) of one batch played on the batch host as its own job, which is removed
    (directory included) when the batch ends. A job that may still be running when it cannot be stopped or
    reached raises Fatal: retrying would put a second match process on the slot."""
    cfg, r = race.cfg, race.cfg["remote"]
    book = batch_book(race, job, bdir)
    name = remote_job(cfg, job)
    batch.remove_job(name)  # a leftover of an earlier run of this race
    up = batch.ssh(f"mkdir -p jobs/{shlex.quote(name)}")
    if up.returncode:
        return "", f"cannot reach {batch.HOST}: {(up.stderr or '').strip()[-200:]}"
    cp = batch.run("scp", "-q", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", str(book),
                   f"batch@{batch.ADDR}:jobs/{name}/book.epd", timeout=batch.TIMEOUT)
    if cp.returncode:
        return "", f"copying the openings to {batch.HOST} failed: {(cp.stderr or '').strip()[-200:]}"
    cmd = batch.remote_cmd(r["arms"][job["arm"]], r["base"], "book.epd", job["pairs"], cfg["elo0"], cfg["elo1"],
                           cfg["alpha"], cfg["beta"], cfg["model"], cfg["tc"], sprt_test=False, order="sequential")
    batch.start_job(name, cmd)
    meta, down = {"dir": str(bdir), "job": name}, 0
    while True:
        if job["cancel"].wait(POLL_S):
            try:
                batch.stop_job(name)
            except RuntimeError as e:
                raise Fatal(f"{e}; job {name} may still run on {batch.HOST}") from None
            batch.remove_job(name)
            return "", "stopped"
        state = batch.sync(meta)
        if state == "done":
            break
        if state == "gone":
            batch.remove_job(name)
            return "", f"job {name} vanished from {batch.HOST}"
        down = down + 1 if state == "unreachable" else 0
        if down >= UNREACHABLE_POLLS:
            raise Fatal(f"{batch.HOST} unreachable for {down} checks; job {name} may still run there")
    fin = (bdir / "finished").read_text() if (bdir / "finished").exists() else ""
    rc = int(m.group(1)) if (m := re.search(r"rc=(\d+)", fin)) else 1
    text = (bdir / "games.pgn").read_text(errors="replace") if (bdir / "games.pgn").exists() else ""
    batch.remove_job(name)
    if rc:
        log = (bdir / "log").read_text(errors="replace")[-400:] if (bdir / "log").exists() else ""
        return text, f"rc={rc}; log tail: {log}"
    return text, None


PLAYERS = {"bawn": play_local, "batch": play_remote}


# ---------------------------------------------------------------- commands

def batch_matches_live():
    """This worktree's plain batch matches that have not ended (the slot takes one match process at a time)."""
    out = []
    for mp in sorted(sprt.WORK.glob("*.json")):
        try:
            m = json.loads(mp.read_text())
        except (OSError, ValueError):
            continue
        if m.get("runner") == "batch" and not m.get("race") and not (Path(m["dir"]) / "finished").exists():
            out.append(m["name"])
    return out


def launch(d):
    """Detach the controller. It takes the machine's lock itself; `finished` records its exit code."""
    q = shlex.quote(str(d))
    script = (f"cd {q} || exit 1; rm -f finished pid; "
              f"{shlex.quote(sys.executable)} -u {shlex.quote(str(sprt.BENCH / 'sprt.py'))} race _run {q} >> log 2>&1; "
              f"rc=$?; echo finished=$(date +%s) rc=$rc > finished")
    subprocess.Popen(["setsid", "nohup", "bash", "-c", script], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=True)


def create(name, base, arms, settings, runner, cap, budget, tc, batch_pairs, workers, seed, book, players):
    """Write a race: its directory (race.json, openings.epd) and one match meta and directory per arm.
    `arms` is [(name, commit)], `players` the runner's binaries: {"fastchess", "base", "arms": {name: path}} on
    bawn, {"base", "arms"} remote names on the batch host. Returns the race directory."""
    elo0, elo1, alpha, beta = settings
    d = race_dir(name)
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    # Pair k of every arm is played on line k of this file: cap / 2 openings, enough for every pair of an arm.
    spsa.sample_book(book, cap // 2, random.Random(seed), d / "openings.epd")
    now = int(time.time())
    cfg = {"name": name, "dir": str(d), "work": str(sprt.WORK), "base": base, "runner": runner,
           "elo0": elo0, "elo1": elo1, "alpha": alpha, "beta": beta, "model": sprt.FC["model"], "tc": tc,
           "game_cap": cap, "budget": budget, "batch_pairs": batch_pairs, "workers": workers, "seed": seed,
           "lock": str(sprt.LOCAL_LOCK if runner == "bawn" else BATCH_LOCK), "created": now,
           "arms": [{"name": a, "cand": c} for a, c in arms]}
    if runner == "bawn":
        cfg.update(fastchess=str(players["fastchess"]), base_bin=str(players["base"]), cpus=sprt.FC["cpus"])
        for a in cfg["arms"]:
            a["bin"] = str(players["arms"][a["name"]])
    else:
        cfg["remote"] = {"base": players["base"], "arms": players["arms"]}
    spsa.write_json(d / "race.json", cfg)
    for a, c in arms:
        ad = sprt.WORK / a
        shutil.rmtree(ad, ignore_errors=True)
        ad.mkdir(parents=True)
        sprt.write_meta({"name": a, "base": base, "cand": c, "elo0": elo0, "elo1": elo1, "rounds": cap // 2,
                         "game_cap": cap, "budget": budget, "tc": tc, "runner": runner, "threads": 1,
                         "alpha": alpha, "beta": beta, "tool": "fastchess", "model": sprt.FC["model"],
                         "dir": str(ad), "race": name, "race_dir": str(d), "queued": now})
    return d


def build_players(runner, base, arms):
    if runner == "bawn":
        return {"fastchess": sprt.ensure_fastchess(), "base": sprt.build_native(base),
                "arms": {a: sprt.build_native(c) for a, c in arms}}
    fastchess = batch.ensure_static_fastchess(sprt.BENCH, sprt.RUNNER)
    batch.push(fastchess, "fastchess-static")

    def push(commit):
        b = batch.build_static(commit, sprt.rust_env, sprt.checkout, sprt.WORK, sprt.RUSTFLAGS)
        return batch.push(b, batch.content_name(b, f"lemonate-{commit[:12]}", "-musl"))
    return {"base": push(base), "arms": {a: push(c) for a, c in arms}}


ERROR_NOTE = ("error rates per arm: P(H1 | true Elo <= elo0) about alpha (at most alpha / (1 - beta)); P(no H1 | elo1) "
              "about beta{budget}.\nWith {k} arms that have no real gain, the chance that one of them reads H1 is about "
              "{fam:.0%} (at most {k} x alpha / (1 - beta)): a winner is a screen result; confirm it with a normal SPRT "
              "before merging.")


def start(args):
    name = sprt.check_name(args.name)
    arms = parse_arms(args.arms)
    runner = args.runner
    d = race_dir(name)
    if sprt.match_pids(sprt.dir_pattern(d)):
        sys.exit(f"race '{name}' is running; `sprt.py race cancel {name}` first")
    if (d / "race.json").exists() and not args.force:
        sys.exit(f"race '{name}' exists; pick another name or --force")
    clash = [a for a, _ in arms if (sprt.WORK / f"{a}.json").exists()]
    if clash and not args.force:
        sys.exit(f"match(es) {', '.join(clash)} exist; pick other arm names or --force")
    if runner == "batch" and (live := batch_matches_live()) and not args.force:
        sys.exit(f"batch match(es) {', '.join(live)} still play on {batch.HOST}, which takes one match process at a "
                 f"time; wait for them or --force")
    settings = sprt.sprt_settings(args.elo0, args.elo1, args.alpha, args.beta, args.guard)
    elo0, elo1, alpha, beta = settings
    cap = (args.games or sprt.FC["game_cap"]) // 2 * 2
    budget = args.arm_games // 2 * 2 if args.arm_games else None
    if budget is not None and budget < 2:
        sys.exit("--arm-games must be at least 2")
    if budget is not None and budget >= cap:
        budget = None
    batch_pairs = args.batch_pairs or BATCH_PAIRS[runner]
    if batch_pairs < 1:
        sys.exit("--batch-pairs must be at least 1")
    workers = 1 if runner == "batch" else (args.workers or sprt.FC["concurrency"])
    if not 1 <= workers <= sprt.FC["concurrency"]:
        sys.exit(f"--workers must be between 1 and {sprt.FC['concurrency']}")
    tc = args.tc or sprt.RESEARCH["match"]["tc"]
    seed = args.seed if args.seed is not None else random.randrange(2 ** 31)
    base = sprt.resolve(args.base)
    arms = [(a, sprt.resolve(rev)) for a, rev in arms]
    for a in clash:
        sprt.cancel(argparse.Namespace(name=a))
    print(f"building base {base[:12]} and {len(arms)} candidates ... (runner: {runner})", flush=True)
    players = build_players(runner, base, arms)
    book = sprt.ensure_book()
    d = create(name, base, arms, settings, runner, cap, budget, tc, batch_pairs, workers, seed, book, players)
    launch(d)
    print(f"queued race '{name}' on {runner}: base {base[:7]}, {len(arms)} arms "
          f"({', '.join(f'{a} {c[:7]}' for a, c in arms)})\n  tc {tc}  bounds [{elo0:g}, {elo1:g}]  alpha {alpha:g} "
          f"beta {beta:g}  up to {cap} games per arm" + (f" (arm budget {budget})" if budget else "")
          + f"  batches of {batch_pairs} pairs on {workers} worker(s)  seed {seed}")
    text, warning = sprt.power_card(elo0, elo1, alpha, beta, budget or cap)
    print("each arm's " + text)
    if warning:
        print(f"warning: {warning}", file=sys.stderr)
    print(ERROR_NOTE.format(k=len(arms), fam=1 - (1 - alpha) ** len(arms),
                            budget=f", more with the arm budget (`sprt.py race power --arm-games {budget}`)" if budget else ""))
    print(f"watch: bench/sprt.py race status {name}   (log: {d / 'log'})")


def run_cmd(args):
    """The controller (`race _run DIR`, started by `launch`): take the lock, play, exit 0 when every arm ended."""
    d = Path(args.dir).resolve()
    cfg = json.loads((d / "race.json").read_text())
    Path(cfg["lock"]).parent.mkdir(parents=True, exist_ok=True)
    lock = open(cfg["lock"], "a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"waiting for {cfg['lock']} (another match holds the machine) ...", flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
    own = open(d / "run.lock", "a")
    try:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f"race '{cfg['name']}' is already running")
    (d / "pid").write_text(f"{os.getpid()}\n")
    now = int(time.time())
    for p in [d] + [Path(cfg["work"]) / a["name"] for a in cfg["arms"]]:
        if not (p / "started").exists():
            (p / "started").write_text(f"started={now}\n")
    race = Race.load(d, PLAYERS[cfg["runner"]])

    def on_signal(_signum, _frame):
        race.stop.set()
        race.stop_jobs()

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    live = [a for a in race.order if race.state["arms"][a]["status"] == "live"]
    race.say(f"race {cfg['name']}: {len(live)} of {len(race.order)} arms to play, {cfg['workers']} worker(s)")
    err = race.run()
    with race.lock:
        race.save()
    for arm in race.order:
        st = race.state["arms"][arm]
        race.say(f"  {arm}: {st['status']} at {2 * st['pairs']} games, LLR {st['llr'] if st['llr'] is None else round(st['llr'], 2)}")
    if err:
        sys.exit(f"race stopped: {err}")
    if race.stop.is_set():
        race.say("interrupted; `sprt.py race resume` continues it")
        sys.exit(130)
    race.say("race over")


def load_cfg(name):
    d = race_dir(name)
    if not (d / "race.json").exists():
        sys.exit(f"no such race: {name}")
    return d, json.loads((d / "race.json").read_text())


def controller_state(d):
    if sprt.match_alive(d, d.name):
        return "running" if (d / "started").exists() else "queued"
    if (d / "cancelled").exists():
        return "cancelled"
    fin = d / "finished"
    text = fin.read_text() if fin.exists() else ""
    if re.search(r"rc=0\b", text):
        return "finished"
    if text and not re.search(r"rc=(130|143)\b", text):
        return f"failed (see {d / 'log'})"
    return "stopped (`sprt.py race resume` continues it)"


def status(args):
    names = args.names or sorted(p.name for p in (sprt.WORK / RACES).glob("*") if (p / "race.json").exists())
    if not names:
        print("no races in this worktree")
    for name in names:
        d, cfg = load_cfg(name)
        arms = [a["name"] for a in cfg["arms"]]
        print(f"race {name}: {controller_state(d)}, base {cfg['base'][:7]} on {cfg['runner']}, "
              f"[{cfg['elo0']:g}, {cfg['elo1']:g}] alpha {cfg['alpha']:g} beta {cfg['beta']:g}, "
              f"cap {cfg['game_cap']}" + (f", arm budget {cfg['budget']}" if cfg["budget"] else "") + " games per arm")
        results = sprt.status_many(arms, cancelled=True)
        for res in results:
            print("  " + sprt.fmt(res))
        cand = {a["name"]: a["cand"] for a in cfg["arms"]}
        for res in results:
            if res.get("verdict") == "H1":
                print(f"  winner {res['name']}: confirm with  bench/sprt.py start {res['name']}-confirm "
                      f"{cfg['base'][:12]} {cand[res['name']][:12]}")


def cancel(args):
    d, cfg = load_cfg(args.name)
    pattern = sprt.dir_pattern(d)
    if sprt.match_pids(pattern):
        sprt.kill_all(pattern)  # SIGTERM: the controller stops its batches first (a batch-host job too)
        if not sprt.wait_gone(pattern, args.timeout):
            sprt.kill_all(pattern, signal.SIGKILL)
            if not sprt.wait_gone(pattern, 5):
                sys.exit(f"race '{args.name}' still has processes after the kill; not marked cancelled")
            if cfg["runner"] == "batch":
                print(f"warning: the controller was killed; check `batch-pool status {batch.HOST}` for a job "
                      f"named {batch.job_name('race-' + cfg['name'], cfg['dir'])}-*", file=sys.stderr)
    dropped = []
    for a in cfg["arms"]:
        mp = Path(cfg["work"]) / f"{a['name']}.json"
        if mp.exists() and not (Path(cfg["work"]) / a["name"] / "finished").exists():
            mp.rename(mp.with_suffix(".cancelled"))
            dropped.append(a["name"])
    (d / "cancelled").write_text(f"cancelled={int(time.time())}\n")
    print(f"cancelled race '{args.name}'" + (f"; arms {', '.join(dropped)} cancelled as they stood" if dropped else ""))


def resume(args):
    d, cfg = load_cfg(args.name)
    if sprt.match_pids(sprt.dir_pattern(d)):
        sys.exit(f"race '{args.name}' is running")
    if (d / "cancelled").exists():
        sys.exit(f"race '{args.name}' was cancelled; start a new one")
    state = json.loads((d / "state.json").read_text()) if (d / "state.json").exists() else Race.new_state(cfg)
    live = [a for a, st in state["arms"].items()
            if st["status"] == "live" and (Path(cfg["work"]) / f"{a}.json").exists()]
    if not live:
        sys.exit(f"race '{args.name}' has no arm left to play")
    launch(d)
    print(f"resumed race '{args.name}': {', '.join(live)} play on; it queues on the lock")


# ---------------------------------------------------------------- what a race costs

def simulate(elo, elo0, elo1, alpha, beta, limit_pairs, batch_pairs, runs, rng, pair_var):
    """(P(H1), P(H0), mean games) of one arm at a true `elo`, checked after every batch of `batch_pairs` pairs
    up to `limit_pairs`. The LLR is the random walk of `sprt.power_row` (Brownian per batch), so the numbers
    are of the same model as the power card, and include what checking per batch and truncating change."""
    s0, s1 = sprt.elo_score(elo0), sprt.elo_score(elo1)
    dd = s1 - s0
    mu = dd * (sprt.elo_score(elo) - (s0 + s1) / 2) / pair_var
    sd = math.sqrt(dd * dd / pair_var)
    lo, hi = sprt.exact_bounds(alpha, beta)
    h1 = h0 = pairs_total = 0
    for _ in range(runs):
        llr, n = 0.0, 0
        while n < limit_pairs:
            k = min(batch_pairs, limit_pairs - n)
            llr += rng.gauss(k * mu, sd * math.sqrt(k))
            n += k
            if llr >= hi:
                h1 += 1
                break
            if llr <= lo:
                h0 += 1
                break
        pairs_total += n
    return h1 / runs, h0 / runs, 2 * pairs_total / runs


def power_table(elo0, elo1, alpha, beta, cap, budget, batch_pairs, runs, seed, k_arms, pair_var=None):
    pair_var = pair_var or sprt.FC["pair_var"]
    w = elo1 - elo0
    elos = (elo0 - w / 2, elo0, (elo0 + elo1) / 2, elo1, elo1 + w)
    head = (f"race arm: SPRT [{elo0:g}, {elo1:g}] alpha {alpha:g} beta {beta:g}, checked every {batch_pairs} pairs, "
            f"cap {cap} games" + (f", arm budget {budget} games" if budget else "")
            + f" (simulated, {runs} runs per row; pair score variance {pair_var:g})")
    lines = [head, "  true Elo   P(H1)   P(H0)  undecided   mean games" + ("   | no budget: P(H1)  mean games" if budget else "")]
    rows = {}
    for e in elos:
        p1, p0, g = simulate(e, elo0, elo1, alpha, beta, (budget or cap) // 2, batch_pairs, runs, random.Random(f"{seed}:{e}"), pair_var)
        line = f"  {e:>+8.1f}  {p1:>6.1%}  {p0:>6.1%}  {max(0.0, 1 - p1 - p0):>9.1%}   {g:>10.0f}"
        if budget:
            q1, _, h = simulate(e, elo0, elo1, alpha, beta, cap // 2, batch_pairs, runs, random.Random(f"{seed}:{e}"), pair_var)
            line += f"   |            {q1:>6.1%}  {h:>10.0f}"
        rows[e] = p1
        lines.append(line)
    a = rows[elo0]
    lines.append(f"with {k_arms} arms at elo0: P(some arm reads H1) about {1 - (1 - a) ** k_arms:.1%} "
                 f"(independent arms; at most {k_arms} x alpha / (1 - beta) = {min(1, k_arms * alpha / (1 - beta)):.0%}); "
                 f"a confirm SPRT at alpha {alpha:g} brings a no-gain winner to at most {alpha:g} x that")
    return "\n".join(lines)


def power(args):
    elo0, elo1, alpha, beta = sprt.sprt_settings(args.elo0, args.elo1, args.alpha, args.beta, args.guard)
    cap = (args.games or sprt.FC["game_cap"]) // 2 * 2
    budget = args.arm_games // 2 * 2 if args.arm_games and args.arm_games < cap else None
    print(power_table(elo0, elo1, alpha, beta, cap, budget, args.batch_pairs or BATCH_PAIRS["bawn"], args.runs,
                      args.seed, args.arms))


def add_parser(p):
    sub = p.add_subparsers(dest="race_cmd", required=True, metavar="{start,status,cancel,resume,power}")
    s = sub.add_parser("start", help="build, queue the race, print each arm's power card")
    s.add_argument("name")
    s.add_argument("base")
    s.add_argument("arms", nargs="+", metavar="ARM=CAND", help="2-6 arms: the arm's match name and its candidate revision")
    s.add_argument("--elo0", type=float), s.add_argument("--elo1", type=float)
    s.add_argument("--alpha", type=float, help="per arm; default: [sprt] alpha")
    s.add_argument("--beta", type=float, help="per arm; default: [sprt] beta (gain test), [sprt.guard] beta (elo0 < 0)")
    s.add_argument("--guard", action="store_true", help="non-regression bounds [sprt.guard] (-3, 1), beta 0.05")
    s.add_argument("--games", type=int, help="game cap per arm (default: [fastchess] game_cap)")
    s.add_argument("--arm-games", type=int, help="budget per arm: an arm undecided at N games ends as 'stopped at "
                                                  "budget' (costs power: see `race power --arm-games N`)")
    s.add_argument("--tc", help="time control (default: [match] tc)")
    s.add_argument("--runner", choices=("bawn", "batch"), default="bawn",
                   help="bawn (default; holds the SPRT lock) or batch (the Proxmox slot, one batch at a time)")
    s.add_argument("--batch-pairs", type=int, help=f"pairs per batch (default {BATCH_PAIRS['bawn']} on bawn, "
                                                    f"{BATCH_PAIRS['batch']} on batch)")
    s.add_argument("--workers", type=int, help="bawn: games at once (default [fastchess] concurrency)")
    s.add_argument("--seed", type=int, help="opening sample seed (default: random, saved in race.json)")
    s.add_argument("--force", action="store_true", help="replace a race or arm matches of the same names")
    s.set_defaults(fn=start)
    s = sub.add_parser("status", help="each race's state and its arms' scores")
    s.add_argument("names", nargs="*")
    s.set_defaults(fn=status)
    s = sub.add_parser("cancel", help="stop a whole race (sprt.py cancel ARM drops one arm)")
    s.add_argument("name")
    s.add_argument("--timeout", type=float, default=60, help="seconds to wait for the controller to stop its batches")
    s.set_defaults(fn=cancel)
    s = sub.add_parser("resume", help="continue a stopped race from its saved state")
    s.add_argument("name")
    s.set_defaults(fn=resume)
    s = sub.add_parser("power", help="simulated error rates and games of a race arm, nothing queued")
    s.add_argument("--elo0", type=float), s.add_argument("--elo1", type=float)
    s.add_argument("--alpha", type=float), s.add_argument("--beta", type=float)
    s.add_argument("--guard", action="store_true")
    s.add_argument("--games", type=int, help="game cap per arm (default: [fastchess] game_cap)")
    s.add_argument("--arm-games", type=int, help="budget per arm to compare with none")
    s.add_argument("--batch-pairs", type=int)
    s.add_argument("--arms", type=int, default=MAX_ARMS, help="arms, for the family-wise line (default 6)")
    s.add_argument("--runs", type=int, default=2000)
    s.add_argument("--seed", type=int, default=1)
    s.set_defaults(fn=power)
    s = sub.add_parser("_run")  # the detached controller (`launch`)
    s.add_argument("dir")
    s.set_defaults(fn=run_cmd)


# ---------------------------------------------------------------- records

def record_info(meta):
    """The race part of an arm's sprt.json."""
    d = Path(meta["race_dir"])
    try:
        cfg = json.loads((d / "race.json").read_text())
    except (OSError, ValueError):
        return {"name": meta["race"]}
    return {"name": cfg["name"], "arms": [a["name"] for a in cfg["arms"]], "batch_pairs": cfg["batch_pairs"],
            "seed": cfg["seed"], "runner": cfg["runner"],
            "note": (f"one arm of a {len(cfg['arms'])}-arm race (bench/race.py): its own SPRT with the alpha and beta "
                     f"above; an H1 is a screen result and needs a normal SPRT before merging")}


def record_reason(meta, verdict, res):
    d = Path(meta["race_dir"])
    try:
        k = len(json.loads((d / "race.json").read_text())["arms"])
    except (OSError, ValueError, KeyError):
        k = "?"
    if verdict == "H1":
        return (f"H1 in race '{meta['race']}' of {k} candidates (SPRT [{meta['elo0']}, {meta['elo1']}] per arm); "
                f"confirm with a normal SPRT before merging")
    return f"arm of race '{meta['race']}' ({k} candidates), SPRT [{meta['elo0']}, {meta['elo1']}] per arm"
