#!/usr/bin/env python3
"""Rate versions of the engine on an absolute scale, against Stockfish at fixed strength.

An SPRT says whether one version beats another; it never says how strong either is. This plays
each version against Stockfish 15.1 limited to several UCI_Elo levels (the anchors) and fits the
version's rating from the scores. Matches queue on the same two machines and locks as sprt.py.

    elo.py start [REV ...] [--anchors 2100,2400,2700,2850]
                              build each version, queue a gauntlet (default: the speed record holders)
    elo.py status             games played and a provisional rating per version
    elo.py collect            write finished versions to bench/elo.jsonl, which `bench.py report` plots
    elo.py cancel LABEL

Rating: for a version with scores S_a over n_a games against anchors rated A_a, the rating R solves
sum_a n_a * E(R - A_a) = sum_a S_a with E(d) = 1 / (1 + 10^(-d / 400)). The error is the 95% interval
from the games' own score variance. The scale is Stockfish 15.1's UCI_Elo, not CCRL or FIDE.
"""
import argparse
import json
import math
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sprt  # noqa: E402

BENCH = sprt.BENCH
ROOT = sprt.ROOT
WORK = BENCH / ".work" / "elo"
ELO_FILE = BENCH / "elo.jsonl"
ANCHORS = (1500, 1800, 2100, 2400)  # default; `start --anchors` picks others per version
# Stockfish 15.1 accepts UCI_Elo in this range.
UCI_ELO_RANGE = (1350, 2850)
ROUNDS = 50  # x 2 games = 100 games per anchor
# Overruns forgiven by both runners (fastchess on bawn, cutechess on the other machine), so every row of
# elo.jsonl is one scale; each row records the tool, tc and margin it was played with. The margin is the
# safer setting: a busy machine otherwise turns clock overruns into lost games.
# Overruns forgiven on bawn. The first fastchess gauntlet (83e5267, load ~55) lost no games on time for
# lemonate but 224 of 400 for Stockfish 15.1 (median overrun 37 ms, max 368 ms): with a zero margin the
# rating measured Stockfish's clock handling on a busy machine. Same margin for both sides; it changes
# neither engine's time allocation.
TIME_MARGIN_MS = 500
STOCKFISH = "/usr/games/stockfish"  # on chess-test; copied to the local runner
# Speed record holders plus the engine as it stands, so the Elo chart lines up with the speed one.
DEFAULT_REVS = ["320c2ef", "a2108c3", "22f7923", "0ad4a98", "67dec33", "b8d1daf", "3b9c655", "main", "exp/0015-pvs"]


# ----------------------------------------------------------------------------- rating maths


def expected(d):
    return 1.0 / (1.0 + 10.0 ** (-d / 400.0))


def fit_rating(results):
    """results: {anchor_elo: (wins, losses, draws)}. Returns (rating, error95, games) or None."""
    games = sum(w + l + d for w, l, d in results.values())
    if not games:
        return None
    total = sum(w + d / 2 for w, l, d in results.values())
    lo, hi = 0.0, 4000.0
    for _ in range(80):
        mid = (lo + hi) / 2
        pred = sum((w + l + d) * expected(mid - a) for a, (w, l, d) in results.items())
        lo, hi = (mid, hi) if pred < total else (lo, mid)
    rating = (lo + hi) / 2
    # Variance of the total score from each anchor's own per-game variance.
    var = 0.0
    for w, l, d in results.values():
        n = w + l + d
        if n:
            s = (w + d / 2) / n
            var += n * (w * (1 - s) ** 2 + d * (0.5 - s) ** 2 + l * s ** 2) / n
    slope = sum((w + l + d) * math.log(10) / 400 * expected(rating - a) * (1 - expected(rating - a))
                for a, (w, l, d) in results.items())
    err = 1.96 * math.sqrt(var) / slope if slope else float("inf")
    return rating, err, games


def saturated(rating):
    """A rating pinned to the search bounds means every game was lost or won: the version is
    outside what these anchors can measure, so the number says nothing."""
    return rating < 100 or rating > 3900


def parse_log(log):
    """W-L-D of the version `v` against each anchor, from cutechess's per-game lines
    `Finished game N (white vs black): 1-0 {reason}`. (A tournament with more than two
    engines prints a ranking table instead of `Score of` lines, so count the games.)"""
    out = {}
    for white, black, result in re.findall(r"^Finished game \d+ \((\S+) vs (\S+)\): (1-0|0-1|1/2-1/2)", log, re.M):
        if white == "v":
            anchor, v_score = black, {"1-0": 1, "0-1": 0, "1/2-1/2": 0.5}[result]
        elif black == "v":
            anchor, v_score = white, {"0-1": 1, "1-0": 0, "1/2-1/2": 0.5}[result]
        else:
            continue
        m = re.fullmatch(r"sf(\d+)", anchor)
        if not m:
            continue
        w, l, d = out.get(int(m.group(1)), (0, 0, 0))
        out[int(m.group(1))] = (w + (v_score == 1), l + (v_score == 0), d + (v_score == 0.5))
    return out


# ----------------------------------------------------------------------------- jobs


def parse_anchors(text):
    """`2100,2400,2700,2850` -> (2100, 2400, 2700, 2850); None -> the default anchors."""
    if not text:
        return ANCHORS
    try:
        anchors = tuple(sorted({int(x) for x in text.split(",") if x.strip()}))
    except ValueError:
        sys.exit(f"--anchors: not a list of numbers: {text}")
    lo, hi = UCI_ELO_RANGE
    if not anchors or any(a < lo or a > hi for a in anchors):
        sys.exit(f"--anchors: each must be within Stockfish's UCI_Elo range {lo}-{hi}: {text}")
    return anchors


def anchors_of(meta):
    """The anchors a queued version plays (versions queued before --anchors used the default)."""
    return tuple(meta.get("anchors", ANCHORS))


def load_metas():
    return {p.stem: json.loads(p.read_text()) for p in sorted(WORK.glob("*.json"))}


# The local (bawn) gauntlet uses sprt.py's pieces: the fastchess pinned in bench/fastchess.nix, the native
# build, the research book and the machine-wide lock; the anchor engine is Stockfish 15.1, pinned in
# bench/stockfish.nix. (It used cutechess in a podman container until bawn's agent user lost podman.)


def ensure_stockfish():
    """Build (or reuse) the pinned Stockfish 15.1. The out-link is a GC root."""
    link = sprt.RUNNER / "stockfish"
    sprt.RUNNER.mkdir(parents=True, exist_ok=True)
    r = sprt.sh("nix-build", str(BENCH / "stockfish.nix"), "-o", str(link))
    if r.returncode:
        sys.exit(f"cannot build stockfish: {r.stderr.strip()[-500:]}")
    exe = Path(r.stdout.strip().splitlines()[-1]) / "bin" / "stockfish"
    if not exe.exists():
        sys.exit(f"stockfish build has no {exe}")
    return exe


def fastchess_gauntlet_cmd(fastchess, engine, stockfish, book, pgn, anchors=ANCHORS):
    """The bawn gauntlet: `v` against each anchor, ROUNDS pairs of games on one opening with colours
    swapped, with the SPRT matches' time control, book and adjudication. fastchess prints the same
    `Finished game N (white vs black): result` lines as cutechess, which parse_log reads."""
    cmd = [fastchess, "-tournament", "gauntlet", "-seeds", "1", "-engine", "name=v", f"cmd={engine}"]
    for a in anchors:
        cmd += ["-engine", f"name=sf{a}", f"cmd={stockfish}", "option.UCI_LimitStrength=true",
                f"option.UCI_Elo={a}", "option.Threads=1", "option.Hash=64"]
    return cmd + [
        "-each", "proto=uci", f"tc={sprt.RESEARCH['match']['tc']}", f"timemargin={TIME_MARGIN_MS}",
        "-games", "2", "-repeat", "-rounds", str(ROUNDS), "-concurrency", str(sprt.FC["concurrency"]),
        "-openings", f"file={book}", "format=epd", "order=random",
        "-resign", "movecount=3", "score=400", "-draw", "movenumber=40", "movecount=8", "score=10",
        "-pgnout", f"file={pgn}",
    ]


def gauntlet_cmd(engine, stockfish, book, pgn, concurrency, anchors=ANCHORS):
    tc = sprt.RESEARCH["match"]["tc"]
    parts = ["cutechess-cli", "-tournament", "gauntlet", f"-engine name=v cmd={engine} proto=uci"]
    for a in anchors:
        parts.append(f"-engine name=sf{a} cmd={stockfish} proto=uci option.UCI_LimitStrength=true "
                     f"option.UCI_Elo={a} option.Threads=1 option.Hash=64")
    parts += [
        f"-each tc={tc} timemargin={TIME_MARGIN_MS} -games 2 -repeat -rounds {ROUNDS} -concurrency {concurrency}",
        f"-openings file={book} format=epd order=random",
        "-resign movecount=3 score=400 -draw movenumber=40 movecount=8 score=10",
        f"-pgnout {pgn}",
    ]
    return " ".join(parts)


def settings_of(runner, meta=None):
    """The tool and time settings a gauntlet is played with, for the elo.jsonl row. Metas queued before
    these were recorded get what their runner used then: bawn fastchess with the margin, the other
    runner cutechess without one."""
    meta = meta or {}
    bawn = runner == "bawn"
    return {"tool": meta.get("tool", "fastchess" if bawn else "cutechess"),
            "tc": meta.get("tc", sprt.RESEARCH["match"]["tc"]),
            "timemargin_ms": meta.get("timemargin_ms", TIME_MARGIN_MS if bawn else 0)}


def commit_info(commit):
    at, author, subject = sprt.sh("git", "-C", str(ROOT), "log", "-1", "--format=%at%x1f%an%x1f%s", commit).stdout.strip().split("\x1f")
    return {"ts": int(at), "author": author, "subject": subject}


def launch(label, commit, runner, anchors=ANCHORS):
    if runner == "bawn":
        rdir = WORK / label
        cmd = fastchess_gauntlet_cmd(str(sprt.ensure_fastchess()), str(sprt.build_native(commit)),
                                     str(ensure_stockfish()), str(sprt.ensure_book()), "games.pgn", anchors)
        sprt.launch_local(rdir, cmd)
        return str(rdir)
    binary = sprt.build(commit)
    remote = sprt.ship(binary)
    rdir = f"/root/elo/{label}"
    match = gauntlet_cmd(remote, STOCKFISH, sprt.RESEARCH["match"]["book"], f"{rdir}/games.pgn",
                         sprt.RESEARCH["match"]["concurrency"], anchors)
    script = (f"rm -rf {rdir}; mkdir -p {rdir}; cd {rdir}; "
              f"flock {sprt.LOCK} bash -c {shlex.quote(f'echo started=$(date +%s) > started; {match} > log 2>&1')}; "
              f"echo finished=$(date +%s) > finished")
    subprocess.run(["ssh", sprt.HOST, f"setsid nohup bash -c {shlex.quote(script)} >/dev/null 2>&1 < /dev/null &"], check=True)
    return rdir


def start(args):
    WORK.mkdir(parents=True, exist_ok=True)
    revs = args.revs or DEFAULT_REVS
    anchors = parse_anchors(args.anchors)
    done = {m["commit"] for m in load_metas().values()}
    queued = 0
    for rev in revs:
        commit = sprt.resolve(rev)
        label = commit[:7]
        if commit in done and not args.force:
            print(f"{label} ({rev}) already queued, skipping")
            continue
        # Alternate machines so both play at once.
        runner = args.runner if args.runner != "auto" else sprt.RUNNERS[queued % 2]
        print(f"{label} ({rev}) -> {runner} ...", flush=True)
        rdir = launch(label, commit, runner, anchors)
        meta = {"label": label, "rev": rev, "commit": commit, "runner": runner, "dir": rdir,
                "anchors": list(anchors), "queued": int(time.time()), **settings_of(runner),
                **commit_info(commit)}
        (WORK / f"{label}.json").write_text(json.dumps(meta, indent=2))
        queued += 1
    print(f"queued {queued} version(s): anchors {', '.join(map(str, anchors))}, {ROUNDS * 2} games each")


def read_states(metas):
    """State and log text per label; one ssh round trip for the remote ones."""
    out = {}
    remote_script = ""
    for label, m in metas.items():
        if m["runner"] == "bawn":
            d = Path(m["dir"])
            state = "FINISHED" if (d / "finished").exists() else "RUNNING" if (d / "started").exists() else "QUEUED"
            out[label] = (state, (d / "log").read_text(errors="replace") if (d / "log").exists() else "")
        else:
            d = m["dir"]
            remote_script += (f"echo '@@{label}'; cd {d} 2>/dev/null && (test -f finished && echo FINISHED || "
                              f"(test -f started && echo RUNNING || echo QUEUED)); cat {d}/log 2>/dev/null; ")
    if remote_script:
        text = sprt.sh("ssh", sprt.HOST, remote_script).stdout
        parts = re.split(r"^@@(.+)$", text, flags=re.M)
        for i in range(1, len(parts) - 1, 2):
            head, _, log = parts[i + 1].lstrip("\n").partition("\n")
            out[parts[i]] = (head.strip() or "QUEUED", log)
    return out


def status(args):
    metas = load_metas()
    if not metas:
        print("nothing queued")
        return
    states = read_states(metas)
    for label, m in metas.items():
        state, log = states.get(label, ("QUEUED", ""))
        results = parse_log(log)
        fit = fit_rating(results)
        games = sum(w + l + d for w, l, d in results.values())
        rating = f"~{fit[0]:.0f} +/- {fit[1]:.0f}" if fit and not saturated(fit[0]) else "-"
        print(f"{label}  {m['runner']:<10} {state:<9} {games:>4}/{len(anchors_of(m)) * ROUNDS * 2} games  Elo {rating:<14} {m['subject'][:50]}")


def collect(args):
    metas = load_metas()
    states = read_states(metas)
    rows = {}
    if ELO_FILE.exists():
        for line in ELO_FILE.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["commit"]] = r
    added = 0
    for label, m in metas.items():
        state, log = states.get(label, ("QUEUED", ""))
        if state != "FINISHED":
            continue
        results = parse_log(log)
        fit = fit_rating(results)
        if not fit:
            print(f"{label}: finished but no scores in the log")
            continue
        rating, err, games = fit
        short = [a for a in anchors_of(m) if sum(results.get(a, (0, 0, 0))) < ROUNDS * 2]
        if short:
            print(f"{label}: finished but incomplete (anchors short of {ROUNDS * 2} games: {short}); not recorded.")
            continue
        if saturated(rating):
            print(f"{label}: outside the anchor range (lost or won every game); not recorded. Add anchors.")
            continue
        rows[m["commit"]] = {
            "commit": m["commit"], "short": label, "ts": m["ts"], "author": m["author"], "subject": m["subject"],
            "elo": round(rating, 1), "elo_err": round(err, 1), "games": games,
            "anchors": {str(a): list(r) for a, r in sorted(results.items())},
            "runner": m["runner"], **settings_of(m["runner"], m), "measured": int(time.time()),
        }
        added += 1
        print(f"{label}: {rating:.0f} +/- {err:.0f} over {games} games  {m['subject'][:50]}")
    ELO_FILE.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in sorted(rows.values(), key=lambda r: r["ts"])))
    print(f"wrote {ELO_FILE.relative_to(ROOT)}: {len(rows)} versions ({added} updated)")


def cancel(args):
    metas = load_metas()
    m = metas.get(args.label)
    if not m:
        sys.exit(f"no such version: {args.label}")
    pattern = f"elo/{args.label}[/ ;]"
    if m["runner"] == "bawn":
        # The waiting shell names the folder; fastchess itself does not, so stop it by its pid file.
        pid = Path(m["dir"]) / "pid"
        if pid.exists():
            sprt.sh("kill", pid.read_text().strip())
        sprt.sh("pkill", "-f", pattern)
    else:
        sprt.sh("ssh", sprt.HOST, f"pkill -f '{pattern}'")
    (WORK / f"{args.label}.json").rename(WORK / f"{args.label}.cancelled")
    print(f"cancelled {args.label}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start")
    s.add_argument("revs", nargs="*")
    s.add_argument("--runner", choices=("auto",) + sprt.RUNNERS, default="auto")
    s.add_argument("--force", action="store_true")
    s.add_argument("--anchors", help="comma-separated Stockfish UCI_Elo levels (default: %s)" % ",".join(map(str, ANCHORS)))
    s.set_defaults(fn=start)
    sub.add_parser("status").set_defaults(fn=status)
    sub.add_parser("collect").set_defaults(fn=collect)
    s = sub.add_parser("cancel")
    s.add_argument("label")
    s.set_defaults(fn=cancel)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
