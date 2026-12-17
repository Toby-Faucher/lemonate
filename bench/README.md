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
bench/smp.py                      # Lazy SMP: HEAD vs its main base at 1/4/8 threads (nps, CPU/node)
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
reused (only the latest comparable run counts: a newer REGRESS, or a noisy run, of the same pair beats an older PASS, and
the suite, flags and cores must match), so re-pushing a rebased or reworded commit costs nothing. Typical run on bawn: 6 s to
build each side (cached by source hash), 10-40 s to measure. The source hash covers everything
compiled into the binary: `src/`, the embedded NNUE net in `nets/`, and the Cargo and toolchain
files (`BINARY_PATHS` in `bench.py`). Until November 2026 it left out `nets/`, so a commit that
changed only the net reused the previous net's binary and results.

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

**E-core gate: `check --cores efficiency`.** An SPRT keeps CPUs 0-15 loaded, so the P-core gate never
sees a quiet machine beside one. This mode measures on the E-cores 16-19 (`check_cores_efficiency`, two
slots of two cores): base and candidate run at the same time, one core each, with the core and the
start order drawn at random per position. Same ratio, stop rule and tolerance; with 2 pairs per round
the default is 8-24 rounds (16-48 pairs, as before). It waits on, and flags NOISY by, only the busy time
of CPUs 16-19 outside its own engines (5 s windows, CPUs-worth, same `quiet_load`/`noisy_load`): a stray
build there blocks it, an SPRT on 0-15 does not. Notes get `"cores": "efficiency"`; `--hook` reuses only
a PASS of the same mode. Pre-push hook: `LEMONATE_BENCH_CORES=efficiency git push`.

**Quiet machine first.** `compare` and `check` wait until the 1-minute load average is below
`quiet_load` (config.json, 1.0), printing the load every 15 s, and give up after `quiet_wait_s`
(1800 s) with exit 4 (the hook then warns and pushes). While measuring they sample the CPUs busy
outside their own engines in 5 s windows; min/median/max go in the git note (`load_outside`, with
`noisy`). A max over `noisy_load` (2.0; an idle bawn spikes to ~1.6) prints a NOISY warning, marks
the verdict `PASS (NOISY)`, and keeps the hook from reusing that PASS. Change the start threshold with
`--max-load`/`LEMONATE_BENCH_MAX_LOAD`, the noisy one with `--noisy-load`/`LEMONATE_BENCH_NOISY_LOAD`, the wait with `--wait-timeout`/`LEMONATE_BENCH_WAIT_TIMEOUT`; skip the
wait (still sampled and warned) with `--no-wait` or `LEMONATE_BENCH_NO_WAIT=1`. A speed-only change
passes the gate only on a run without the warning: a profiling A/B at load 2.4-2.8 read +0.3% (CI
0.960 .. 1.053) for a change that read +7.1% on a quiet bawn.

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

## Strength: SPRT matches

`bench/sprt.py` queues SPRT matches with the research gate's time control, book and bounds (read
from `research/config.toml`), lets several wait their turn, and lets them be watched:

```bash
bench/sprt.py start 0015-pvs origin/main exp/0015-pvs   # build both, queue on bawn (gain bounds [0, 10], beta 0.2, from the config)
bench/sprt.py start 0019-x origin/main feat/x --guard   # non-regression guard [-3, 1], beta 0.05 (or --elo0 -4 --elo1 1)
bench/sprt.py power --elo1 5 --games 8000       # the power card of a test, nothing queued
bench/sprt.py start aa origin/main origin/main --tc 4+0.04         # quick check at a short time control
bench/sprt.py start 0081-smp origin/main feat/smp --threads 4   # both engines at Threads=4, 4 games at once
bench/sprt.py status                             # games, W-L-D, Elo, LLR/bound, pentanomial, wall time, verdict
bench/sprt.py start 0021-y origin/main feat/y --max-games 4000   # a budget: stops as "stopped at budget"
bench/sprt.py wait NAME                          # block until it finishes (keeps waiting through a pause)
bench/sprt.py pause NAME                         # stop it and free the lock, keeping its games
bench/sprt.py resume NAME [--max-games N]        # queue it again, continuing from those games
bench/sprt.py cancel NAME                        # stop it for good
bench/sprt.py queue [--json] [--all]                  # every match on bawn in all worktrees: state, Elo, LLR, games/min, ETA; stalled ones flagged
bench/sprt.py autorecord [--dry-run]             # record this worktree's finished matches with no experiment yet (0085b-x -> 0085-x if free)
bench/sprt.py record NAME ID                     # write research/experiments/ID/{result,sprt}.json + patch.diff
bench/sprt.py race start 0301 origin/main 0301-a=exp/0301-a 0301-b=exp/0301-b   # 2-6 candidates against one base, one SPRT per arm
bench/sprt.py race status [RACE]                  # the race, its arms, and the confirm command for each winner
bench/sprt.py race power --arm-games 4000         # simulated error rates and games per arm, with and without a budget
python3 bench/test_sprt.py                       # unit tests (parsers, command line, lock, pause/resume, queue, autorecord)
```

**bawn (default runner): fastchess, pentanomial.** [fastchess](https://github.com/Disservin/fastchess)
is pinned to a release tag and hash in `bench/fastchess.nix`; the first match builds it with
`nix-build` (about 2 minutes) into `~/.cache/lemonate-sprt/fastchess`, a GC root. The opening book is
fetched once from the Stockfish books repository and checked against `[fastchess] book_sha256`.
Engines are built with the local cargo (`x86-64-v3` flags, cached per commit and toolchain). Games
are played in pairs on one opening with colours swapped, and the SPRT scores the pairs
(pentanomial: LL, LD, WL+DD, WD, WW), which removes the opening's bias from the variance and needs
fewer games than per-game (trinomial) scoring for the same error rates. The model is `logistic`, so
the bounds and the Elo are the same scale as every earlier result in the catalog.

Every match waits on `~/.cache/lemonate-sprt.lock` (`flock`), shared by all worktrees and agents on
the machine: one SPRT plays at a time, 16 games at once on the 16 performance-core threads, at
`nice 10`. `bench.py check` still runs during a match; it measures a ratio of CPU times and was built
for a loaded machine. Do not run `bench.py history` or `run` while a match plays: they time on cpu 14.

**Bounds, beta and the power card.** A gain test (elo0 >= 0) defaults to `[sprt]` in `research/config.toml`: bounds
[0, 10], alpha 0.05, beta 0.2. A backtest on 28 finished [0, 5] tests said the looser beta and wider bounds need about
65% fewer games, at the price of missing a true +10 Elo gain one time in five. A test with elo0 < 0 is a non-regression
guard and takes `[sprt.guard]`: [-3, 1], beta 0.05 (`--guard` is that pair). `--alpha` and `--beta` override either. The
match keeps its own alpha and beta in its meta and in `sprt.json`, so a later edit of the config changes nothing for it.
`start` (and `power`, which queues nothing) prints a power card: the LLR bounds and, at the true Elos elo0, the middle,
elo1 and elo1 + (elo1 - elo0), the chance of H1 and the expected games, from a model of the pair scores (variance
`[fastchess] pair_var`, the median of 73 recorded tests). It warns when the expected games at elo1 exceed the game cap, a
test that will often end at the cap with no verdict. The card is a Brownian-motion approximation: read it to size a test,
not as an exact figure. It is printed for the bawn and batch runners (the chess-test one scores single games).

The cap is `[fastchess] game_cap` (16000 games). The old 4000-game cap left changes worth +9 to +14 Elo
undecided (0001, 0012, 0023, 0025, 0040 stopped at LLR 2.2-2.6): with bounds [0, 5] such a change
needs roughly 4000-6000 games, and a change near +2.5 Elo (halfway between the bounds) is the slowest
to decide. 16000 games at 10+0.1 is about 4-5 hours on bawn. `--games N` overrides it per match.

The verdict is read from the final LLR against its bounds, not from fastchess's closing line: when
the cap is reached undecided, fastchess 1.8.3 still prints "H1 was accepted". `status` reports such a
match as `inconclusive (game cap reached)`.

**Pause, resume and budgets (bawn only).** A long, close match need not block a more valuable one
for hours, nor be thrown away. `pause` interrupts fastchess, which saves its score, settings and opening
order to `config.json` in the match directory, and frees the lock; the next queued match starts. The meta
stays, so `status` shows `PAUSED` with the saved score (Elo and LLR computed from the saved pentanomial
counts the way fastchess does, since it prints no result block when interrupted) and `wait` keeps waiting.
`resume` queues the match on the lock again and runs `fastchess -config file=config.json`, which carries
on with the same score and SPRT; the log is appended, the wall time adds up across the pieces. Games in
progress at the pause are lost and their pairs played again, so `games.pgn` can hold a few more games
than the score.

`--max-games N` on `start` is a budget, separate from the SPRT's game cap: the match stops cleanly at N
games, `status` reads `stopped at budget (N games)`, and `record` writes it as inconclusive with that
reason, no `--stopped` needed. `resume NAME --max-games M` extends it (M above the games played), or
without `--max-games` runs it on to the cap; a paused match keeps its budget unless given a new one.
Raising the budget of a running match is `pause` then `resume --max-games M`.

`record` also finds a cancelled match (`cancel` renames its meta to `.cancelled`) and records it as it
stood, inconclusive, as with `--stopped`. To try the tooling without queueing behind real matches, set
`LEMONATE_SPRT_LOCK` to a private lock file (and use a short `--tc` while nothing else plays).

**batch: a second match on the lab's Proxmox slot.** `sprt.py start NAME BASE CAND --runner batch` plays the
match with fastchess on the batch host of ADR 0028 (8 threads, idle priority, an unprivileged user in a capped
slice; about 15 games/min against bawn's 35) while bawn plays another. The engines are built static (musl, same
x86-64-v3 flags), the pinned fastchess is built static with nix (`--arg static true`), and everything is pushed with
`tools/batch-pool` from the lab repo. Both engines of a match always play on the same host, so its Elo is valid on
its own; speed-sensitive changes still belong on bawn. The book is its first 20000 lines, no PGN is kept on the host
(its disk is shared with VMs), and the local match directory mirrors the remote job, so `status`, `wait`, `queue`,
`cancel` and `record` work as for bawn (`sprt.json` gets `"machine": "proxmox"`). `pause`/`resume` are bawn only.
Check the host first (`batch-pool status proxmox`, `pvesm status`, vesper `/health`) and stop a run with `cancel`.

**Racing candidates: `sprt.py race` (bench/race.py).** `race start RACE BASE ARM=CAND ARM=CAND ...` plays 2-6 candidates
against one base in one job. Each arm is an ordinary SPRT (same bounds, alpha and beta as `start`, default [0, 10], 0.05,
0.2) with its own pentanomial LLR; the race only schedules them together. One controller holds the machine for the whole
race (on bawn the SPRT lock: matches queue behind it, it queues behind them) and runs 16 workers, each a fastchess playing
one game at a time on the P-cores, in batches of 4 pairs (`--batch-pairs`). Each batch goes to the live arm with the fewest
pairs played or in play, so the arms advance in lockstep and their games share the cores at the same time; pair k of every
arm is played on opening k of one seeded sample of the book. After each batch the arm's LLR is checked: H0 ends it and its
share goes to the other arms, H1 ends it as a winner, the cap (or `--arm-games N`, a per-arm budget) ends it undecided.
Batches of an ended arm still in play are stopped and not counted. Every arm is also a normal match
(`bench/.work/sprt/ARM.json`, `ARM/` with `config.json`, `games.pgn`, `started`, `finished`), so `status`, `wait`, `queue`,
`record` (`sprt.json` gets a `race` block; `pairs.txt` as usual) and `autorecord` work on it; name arms NUMBER-slug.
`sprt.py cancel ARM` drops one arm and the rest play on; `race cancel RACE` stops the race; a killed or interrupted race
(state in `bench/.work/sprt/_races/RACE/state.json`, saved after every batch) continues with `race resume RACE`; arms cannot
be paused alone. `--runner batch` plays on the Proxmox slot one batch at a time (32 pairs at the slot's thread count, each
batch its own `batch-pool` job, removed when it ends), takes `~/.cache/lemonate-sprt-batch.lock` and refuses to start while a
plain batch match of this worktree still plays.

What the race promises, per arm: P(H1) at a true Elo <= elo0 is about alpha (Wald's approximation, as for every SPRT here;
at most alpha / (1 - beta) by Ville's inequality for the likelihood ratio; ending an arm without H1, by the budget or by
hand, can only lower it); P(no H1) at elo1 is about beta, more with `--arm-games`. These rest on the usual SPRT model (pairs
independent and alike, the pentanomial GSPRT behaving like the simple test it approximates). Across K arms they add up: with
6 arms that all have no real gain, about 23% of races have at least one H1 (at most 6 x alpha / (1 - beta) = 38%), and a
winner's Elo is biased up (the winner's curse). So a race H1 is a screen result: `race status` prints a normal
`sprt.py start ARM-confirm BASE CAND` for it, and only the confirm SPRT counts for merging (a no-gain arm passes both with at
most about alpha squared). What it does not do: cut the games an arm needs. With the same alpha and beta no test has fewer
expected games than the SPRT at elo0 or at elo1 (Wald-Wolfowitz), and the only early drop is the SPRT's own H0 bound, so
without a budget a race uses the games its arms' SPRTs would use one after another; it gets their verdicts side by side
under the same conditions. Screening more candidates per day takes a budget, which costs power; `race power` simulates it
(Brownian model of the power card, checked every 4 pairs, 2000 runs per row; [0, 10], beta 0.2):

| true Elo | P(H1), no budget | mean games | P(H1), `--arm-games 4000` | mean games | P(H1), `--arm-games 2000` | mean games |
|---|---|---|---|---|---|---|
| -5 | 0.2% | 777 | 0.2% | 776 | 0.1% | 749 |
| 0 | 4.3% | 1355 | 4.0% | 1297 | 2.9% | 1081 |
| +5 | 34.8% | 2283 | 27.9% | 1975 | 14.7% | 1435 |
| +10 | 82.8% | 1958 | 74.4% | 1807 | 48.8% | 1443 |
| +20 | 99.4% | 905 | 99.4% | 905 | 96.7% | 895 |

A 4000-game budget saves 4-13% of the games for 8 points of power at +10; a 2000-game one saves 20-37% for 34 points.

**chess-test: cutechess, trinomial.** `--runner chess-test` sends the match to the container the
research gate uses, with the gate's cutechess settings and its 4000-game cap (`[match]`). Engines
are built in the pinned Rust container (needs `podman`) and copied over. Remote matches queue on the
gate's lock. `--runner auto` picks the machine with fewer matches waiting.

`record` leaves `hypothesis.md` and `trace.md` to be written by hand; then
`research/scripts/catalog.sh` regenerates `CATALOG.md`. A fastchess result also records the
pentanomial counts, tool, model, time control, bounds, alpha, beta, cap and wall time in `sprt.json`, and the match's pair
sequence in `pairs.txt`: one digit per pair in the order the pairs finished (0 = both games lost, 1 = loss and draw, 2 = win
and loss or two draws, 3 = win and draw, 4 = two wins), read from the match's `games.pgn` (the Round tag pairs the games).
It is written only when its digit counts equal the match's pentanomial counts (a resumed match whose `games.pgn` holds
replayed games, or a batch match, which keeps no PGN, gets none and a message). With it a test can be replayed under other
bounds or alpha and beta. Unlike
`gate.sh`, `sprt.py` does not check the diff against the protected paths or run the local test
stages, so run the tests yourself.

## Candidate to SPRT: `candidate.py`

`bench/candidate.py 0086-lmr exp/0086-lmr --max-games 4000 [--base origin/main] [--threads N]` takes a clean branch on top of `origin/main`
through the steps before a queue, and stops at the first failure: the name is NUMBER[letter]-slug with no `research/experiments/ID` yet and the branch
descends from the base; `cargo build --release` (the flags of `docs/development.md`) and `cargo test --release --lib --bins --tests` in a temporary `git worktree`
(removed afterwards, also on failure); `bench 12` on base and branch, printing both node counts and the difference. Equal nodes: a speed-only change, needs `bench.py check`; different nodes: a tree change, needs an SPRT.
It then prints the `sprt.py start` command and runs it only with `--queue`, and not when `uptime` shows a 1-minute load above `--max-load` (20) unless `--force`.
`--dry-run` only checks the branch and prints the plan; `--no-queue` leaves the last step out. `python3 bench/test_candidate.py` runs the tests.

## Tuning: SPSA over the search constants

The search constants with the most likely gain (LMR table, null move, reverse futility, futility,
LMP, SEE pruning, aspiration window, ProbCut, singular margins, history bonus/malus, QS delta) live
in one table, `src/search/params.rs`: one row per constant, `NAME = default, min, max, c_end;`. A
normal build reads each as a plain `const` (the same node count and speed as hard-coded numbers;
check with `bench`). `cargo build --release --features tune` turns every row into a UCI spin option
named `NAME` and adds the command `spsa`, which prints the rows in OpenBench's input format.

`bench/spsa.py` tunes them with SPSA the way OpenBench does, on fastchess:

```bash
bench/spsa.py new t1 --rev origin/main --games 30000 --tc 5+0.05 --workers 16 --cpus 0-15
setsid nohup bench/spsa.py run t1 > bench/.work/spsa/t1/driver.log 2>&1 &
bench/spsa.py status t1          # games, plus-vs-minus Elo, games/h, ETA, theta per parameter
bench/spsa.py stop t1            # SIGTERM: kills its games, saves, exits; `run t1` resumes
bench/spsa.py patch t1           # writes the rounded theta into src/search/params.rs (+ tuned.diff)
python3 bench/test_spsa.py       # schedule, update, PGN scoring, patch, fake-tool runs, kill/resume
```

- **Algorithm.** N = games / 2 iterations, one per game pair, with OpenBench's schedule:
  `c_k = c_end * N^0.101 / (k+1)^0.101`, `a_k = r_end * c_end^2 * (A+N)^0.602 / (A+k+1)^0.602`,
  `A = N / 10`. A batch draws a random sign per parameter, plays `--batch-pairs` pairs (one game at a
  time, colours swapped on one opening) between theta + c_k and theta - c_k rounded to integers, and
  moves theta by `a_k / c_k * (wins - losses) * sign`. `--workers` batches play at once, each a
  separate fastchess, so the cores never wait for a slow game in another batch.
- **c_end** is the step SPSA ends with, in the constant's own units (about the smallest change worth
  measuring); `r_end` is 0.002 for all. Depth-like constants use 0.5-0.6, so theta +- c still
  rounds to neighbouring integers at the end.
- **Resume.** `state.json` (theta, iteration, totals) is rewritten atomically after every batch.
  A kill (`stop`, SIGTERM, SIGKILL, a reboot) loses only the batches in flight; their iterations are
  played again with fresh perturbations. Match processes die with the driver (`PR_SET_PDEATHSIG`).
- **Log.** `log.jsonl` has one line per batch: iteration, W-L-D and Elo of plus against minus, time
  forfeits, both engines' values and theta afterwards. A failed batch (no games, a crashed tool) is
  logged and not applied; five in a row stop the run.
- **Machine.** Each batch samples its openings from the research book (the same one as the SPRTs,
  fetched by `sprt.py`'s code) into a small file, so a fastchess process stays at a few MB. The run
  holds `~/.cache/lemonate-sprt.lock` while it plays, so SPRT matches queue behind it (and it waits
  for a running one); `--no-lock` skips that. A 30000-game run at 5+0.05 is about 14 s a game per
  worker: roughly 7-8 hours on 16 threads.
- **After.** SPSA only moves the constants; whether the result is stronger is the SPRT's question:
  `patch`, commit, then `bench/sprt.py start NAME origin/main BRANCH` as for any change.

## Absolute strength: Elo against Stockfish

An SPRT says one version beats another; it never says how strong either is. `bench/elo.py` rates
versions on a fixed scale by playing each against Stockfish 15.1 limited to `UCI_Elo` levels
(by default 1500, 1800, 2100, 2400; 100 games each, 10+0.1, the research book). A stronger version
needs higher anchors, up to Stockfish's maximum of 2850: `--anchors 2100,2400,2700,2850`. Pick anchors
around the expected rating: main with NNUE net 3 (83e5267) rated 2057 +/- 52 and scored 1 point of 100
against both 2700 and 2850, so those two told little; 1800, 2100, 2400, 2700 would have been better.

```bash
bench/elo.py start            # the speed record holders plus main and the PVS branch (or pass revisions)
bench/elo.py start main --runner bawn --anchors 2100,2400,2700,2850   # one version, higher anchors
bench/elo.py status           # games played and a provisional rating per version
bench/elo.py collect          # write finished versions to bench/elo.jsonl
bench/bench.py report         # the report gets an "Elo vs Stockfish" tab with its own record line
```

A version's rating R solves `sum n * E(R - anchor) = sum score` over its games, and the error shown
is the 95% interval from the games' own variance. A version that loses or wins every game lies
outside the anchors and is not recorded. Jobs alternate between the two machines and queue on the
same locks as the SPRT matches. On bawn the gauntlet is played by the pinned fastchess, against
Stockfish 15.1 built from `bench/stockfish.nix` (tag `sf_15.1` and its default net, both pinned by
hash), with the same CPUs and `nice` as an SPRT; until November 2026 it was cutechess in a podman
container, which bawn's agent user no longer has. fastchess forgives clock overruns up to 500 ms
(`TIME_MARGIN_MS`): on a busy bawn (load ~55) the first run with no margin had Stockfish lose 224 of
400 games on time (lemonate none), which rated main at a meaningless 2680. The other machine's cutechess
gets the same `timemargin=500`, so both runners' rows share one scale, and each `elo.jsonl` row records
`tool`, `tc` and `timemargin_ms` (rows from before that have none: bawn's were fastchess with 500 ms,
the other machine's cutechess with none).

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
