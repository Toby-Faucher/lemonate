# bench/

Track engine speed across the whole git history, like a world-record progression:
every commit that changes the compiled binary is built, timed, and plotted against the
best result so far.

```bash
bench/bench.py doctor             # toolchain, CPU pinning, noise
bench/bench.py history            # build + measure every unmeasured commit on main (resumable)
bench/bench.py run HEAD WORKTREE  # measure specific revisions; WORKTREE = your uncommitted checkout
bench/bench.py compare main WORKTREE   # interleaved A/B with a 95% confidence interval
bench/bench.py list               # record progression in the terminal
bench/bench.py report             # writes bench/report.html (open it, hit Replay)
python3 bench/test_bench.py       # unit tests for the record logic
```

Python 3 stdlib only. Needs `cargo` (with rustup, for the pinned toolchain) and `taskset`; `podman` only
with `--builder podman`.

## Builders: native by default, podman as an option

`history`, `run` and `compare` build with the local cargo, the same way `check` and `sts` do; nothing
needs podman. `builder` in `config.json` picks the default and `--builder native|podman` overrides it
(also on `doctor`).

- **native** (default): `RUSTUP_TOOLCHAIN` is set to `native_toolchain` (1.99.1), which beats each
  commit's own `rust-toolchain.toml`, so every commit in a series is built by the same rustc. One build
  per core in `build_cpus`, pinned with `taskset`, `cargo -j 1`, under `.work/native/` (binaries in one
  folder per toolchain and rustflags, so `check` and `history` never evict each other). A cargo without
  rustup ignores the pin; the version it reports is recorded either way.
- **podman**: the original setup, the pinned image in `image` (`rust:1.98.1-slim`). Kept for a machine
  that has podman; bawn's agent user does not.

The build identity (the image, or `native` plus `rustc --version`) is part of each row's `cfg` hash, so
each builder and each toolchain is its own series: `history` measures every commit again under a new
one, and `list` and `report` show only the series of the newest row, never a mix. The 146 rows in
`history.jsonl` up to now are the podman series (`f685fac04e`); they stay as they are, and the report
keeps showing them until a native `history` run writes its first row. Each series has its own anchor:
`anchor.json` for podman, `anchor-native.json` for native, which names its commit so its binary is
rebuilt when missing (a new toolchain replaces it).

## Before a push: `check`

```bash
bench/bench.py check              # HEAD against the main commit it branches from
bench/bench.py check WORKTREE     # uncommitted changes (not recorded)
bench/bench.py check feat/x --base main~3 --tolerance 2
bench/bench.py checks             # stored results (and STS scores) along HEAD's history, newest first
git config core.hooksPath bench/hooks   # run it on every push (once per clone)
```

`check` answers one question: is this commit slower than its base? It exits 0 for PASS and 3 for
REGRESS, and the pre-push hook (`hooks/pre-push`) blocks a push only on 3. A commit whose engine
source matches the base passes without measuring, and a PASS for the same pair of sources is
reused, so re-pushing a rebased or reworded commit costs nothing. Typical run on bawn: 6 s to
build each side (cached by source hash), 10-40 s to measure.

How it keeps a busy dev box from deciding the verdict:

- **One session.** Both sides are built with the local cargo into `.work/native/` and
  measured together, so only their ratio matters. Absolute numbers are not comparable with
  `history.jsonl`, which times one binary at a time on one idle core.
- **Same core, same moment.** Each of the 8 P-cores in `check_cores` runs base and candidate at
  the same time on its two hyperthreads, position by position; which side gets which hyperthread
  and which starts first are drawn at random. Clock speed and neighbours' load hit both sides.
- **CPU time, not wall time.** Each side is timed by the CPU time its process used (from
  `/proc`), which does not grow while another process has the core.
- **Time per node.** The ratio is CPU time per node. It equals the time-to-depth ratio when the
  node counts match (pure speed change); when a search change alters the tree, it still measures
  only speed. Whether the new tree is better is the SPRT's question.
- **Sequential stop.** Rounds of 8 pairs (one suite pass per side per core) run until the 95%
  confidence interval of the slowdown is entirely below the tolerance (PASS) or entirely above it
  (REGRESS), 2 to 6 rounds. Undecided at 6 rounds, it fails only if the slowdown is significant
  (interval above zero) and its estimate is over the tolerance.

Measured on bawn at load 10-15: an identical binary reads +0.03% (95% CI -0.12 .. +0.18) after
16 pairs, and per-pair noise is about 0.35%. Sharing a core compresses slowdowns: a spin loop that
costs 22% measured one side at a time reads +12% here, and the 1% tolerance is roughly 2% single-threaded. That
is the right scale for SPRT matches, which also run on loaded hyperthreads.

Results are git notes on the candidate commit, under `refs/notes/bench`, one JSON line per run
(verdict, interval, per-pair ratios, CPU ms, nodes, base commit, rustc, load). Notes keep each result
on its exact commit without adding commits or merge conflicts. Every worktree on bawn sees them at
once, and the hook merges and pushes the ref so they reach GitHub. Read one with
`git notes --ref bench show <commit>`, or use `git log --notes=bench`.

## Quick strength signal: STS at fixed nodes

```bash
bench/bench.py sts                     # HEAD: full STS (1500 positions) at the budgets in config.json
bench/bench.py sts origin/main feat/x  # several commits; each is built once and stored
bench/bench.py sts WORKTREE --nodes 30000 --subset ci --moves   # the CI subset, move by move
bench/bench.py sts-log                 # stored scores along HEAD's history, newest first
```

Before spending an SPRT, `sts` scores a build on the Strategic Test Suite (`sts/`, source and
licence in `sts/README.md`): each position is searched with `go nodes N` after `ucinewgame`, with a
16 MB hash, and the move earns its STS points (10 for the best move, partial credit for the
listed alternatives). It prints positions solved and points. Because the budget is in nodes, not
time, the same binary plays the same moves under any load and on any CPU, so the positions run on
all cores at once (at `nice 10`) and two runs never disagree. It says nothing about time
use or speed, and a small point change is not an Elo change: a change that loses points can
still win games. Read it as "did this break or clearly help the engine's judgement", then run the SPRT.

On main at 6d062aa, unchanged at c9e2aeb (bawn, load ~20, 18 engines): 596/1500 solved, 7838/15000 points at 100 000 nodes
in 26 s; 703/1500 solved, 8871 points at 1 000 000 nodes in 259 s. The default in `config.json` is
100 000 only, to keep a per-commit run under a minute; pass `--nodes 1000000` for the finer reading.
`tests/sts.rs` runs every 10th position (150) at 30 000 nodes in CI, 48/150 solved and 686 points on that main, in about 3 s on 4 engines, and fails below
its floor (43 solved, 620 points).

Results are git notes on the commit under `refs/notes/sts`, one JSON line per budget (solved,
points, points per theme, suite hash, source hash, wall time). It is a sibling of `refs/notes/bench`
rather than more lines in it: the two answer different questions on different schedules, and the
hook's reuse lookup reads only check rows. `checks` lists each commit's STS scores under its check
results (`--no-sts` leaves them out); it and the reuse lookup skip any note row without the check
fields, so a stray row in `refs/notes/bench` no longer crashes them. A stored result is reused for any commit with the same source hash, since fixed nodes
make it exact. The pre-push hook merges and pushes `refs/notes/sts` along with the bench notes;
without the hook, `git push origin refs/notes/sts`.

## Strength: SPRT matches on chess-test

`bench/sprt.py` queues cutechess matches with the same settings as the research gate (they are
read from `research/config.toml`), but lets several run back to back and be watched:

```bash
bench/sprt.py start 0015-pvs main exp/0015-pvs   # build both here, ship, queue (bounds from the config)
bench/sprt.py start 0019-x main feat/x --elo0 -4 --elo1 1   # non-regression bounds
bench/sprt.py status                             # one line per match: games, score, Elo, LLR, verdict
bench/sprt.py wait NAME                          # block until it finishes
bench/sprt.py cancel NAME
bench/sprt.py record NAME ID                     # write research/experiments/ID/{result,sprt}.json + patch.diff
```

Two machines can play matches, one match at a time each: `chess-test` (the container the gate uses)
and the local machine, where cutechess runs in a small Debian container on the 16 performance-core threads (16 games at a time) at low
priority. Do not run `bench.py` while a local match plays: it pins to cpu 14, one of those threads. `--runner auto`, the default,
sends a match to whichever has fewer matches waiting or running; `--runner bawn|chess-test` forces
one. The first local match fetches the cutechess binary and the opening book from `chess-test` and
builds the runner image. Each result is fair on its own because both engines play on the same
machine, but the two machines are different CPUs, so compare Elo between matches, not nps.

Engines are built in the pinned container with a portable target (`x86-64-v3`) and, for
`chess-test`, copied over, so nothing compiles on the match machine while a game is running.
Remote matches queue on the same lock the gate uses. `record` leaves `hypothesis.md` and `trace.md` to be written by
hand; then `research/scripts/catalog.sh` regenerates `CATALOG.md`. Unlike `gate.sh`, this does not
check the diff against the protected paths or run the local test stages, so run the tests yourself.

## Absolute strength: Elo against Stockfish

An SPRT says one version beats another; it never says how strong either is. `bench/elo.py` rates
versions on a fixed scale by playing each against Stockfish 15.1 limited to four `UCI_Elo` levels
(1500, 1800, 2100, 2400; 100 games each, 10+0.1, the research book):

```bash
bench/elo.py start            # the speed record holders plus main and the PVS branch (or pass revisions)
bench/elo.py status           # games played and a provisional rating per version
bench/elo.py collect          # write finished versions to bench/elo.jsonl
bench/bench.py report         # the report gets an "Elo vs Stockfish" tab with its own record line
```

A version's rating R solves `sum n * E(R - anchor) = sum score` over its games, and the error shown
is the 95% interval from the games' own variance. A version that loses or wins every game lies
outside the anchors and is not recorded. Jobs alternate between the two machines and queue on the
same locks as the SPRT matches.

The scale is Stockfish 15.1's `UCI_Elo` (range 1350-2850), the same one the earlier calibration on
`chess-test` used. It is not CCRL or FIDE, so read the numbers against each other, not as an official
rating. A new Elo record must beat the standing one by 30 points: one measurement is good to about
+/-50.

## What is measured

| Metric | How | Why |
|---|---|---|
| **Time to depth 12** (headline) | 12 fixed positions searched to depth 12, one thread, min of 5 passes | The "speedrun": total wall time. Combines raw speed and search efficiency. |
| **Time to depth 7** | same, depth 7 | Lets engines that cannot finish depth 12 appear on the chart. |
| **NPS** | `go movetime 400` per position, median of 3 passes | Raw speed independent of what the search prunes. |
| **Nodes to depth 12** | node count from the depth-12 pass | Search efficiency. Deterministic: if it is identical between two commits the search tree is identical and any time change is pure speed. |

`nodes` is the engine's reported node count. Since `fix/uci-info-nodes` (November 2026) it counts
main-search **and quiescence** nodes, as `go nodes` always did; before, it left quiescence out.
Commits on either side of that change are not comparable on nodes or NPS (the count roughly
triples), only on time to depth. Within each side, nodes and NPS are only comparable between
versions with the same quiescence search. A new record has
to beat the standing one by a noise floor (1.5% for depth-12 time, 3% for depth 7, 1.5% for NPS,
0 for nodes) so a 0.1% wobble is not a "record".

A faster time with fewer nodes can just mean "searches less". Strength still needs the SPRT
gate in `research/`; this tool says how fast, not how good.

## How noise is controlled

- Builds use one pinned toolchain (see Builders), one core each, in parallel. Measurements run
  afterwards, never during builds.
- Timing runs are pinned with `taskset` to one P-core (`measure_cpu`); keep its hyper-thread
  sibling idle. The suite is warmed up, each pass uses a fresh `ucinewgame`, and per-position
  results are the best of N passes.
- An *anchor* binary (the first measured HEAD, `anchor.json`) is re-timed every 8 measurements.
  Results are scaled by the anchor drift so a slow hour on the machine does not look like a
  regression. Raw values are stored too (`ttd_ms`), normalised ones are `*_norm_*`.
- Rows whose source tree is identical (docs-only commits) reuse the measurement (`dup_of`).
- With `--builder podman`: rootless podman has no `cpuset` cgroup controller, so builds are pinned
  with `taskset` inside the container instead of `--cpuset-cpus`.

Results are only comparable on the same machine, toolchain and suite: changing `suite.epd`,
the depths, `movetime_ms`, `passes`, `rustflags` or the build (builder, image, toolchain) changes the
suite hash and starts a new series (old rows are ignored, not deleted).

## Files

- `bench.py`: CLI. `report.py`: HTML generator. `suite.epd`, `config.json`: the benchmark definition.
- `history.jsonl`: one row per commit (committed). `anchor.json` (podman series) and
  `anchor-native.json` (native series): drift references (committed).
- `.work/`: binaries, build logs, sources. Git-ignored.
