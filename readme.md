# Lemonate

A UCI chess engine written in Rust: bitboard move generation with magic bitboards, an
alpha-beta search with the usual modern pruning, a tapered hand-written evaluation, and Lazy SMP.
It speaks plain UCI, so any UCI GUI or `cutechess-cli` can drive it.

**New to the code?** [`docs/GUIDE.md`](docs/GUIDE.md) is a guided tour in learning order, with
exercises: bitboards, move generation, alpha-beta, the pruning techniques, evaluation, UCI, and
how changes are measured.

## Build and run

```bash
RUSTFLAGS="-C target-cpu=native -C target-feature=+bmi2,+popcnt" cargo build --release
./target/release/lemonate        # then type UCI commands, or point a GUI at the binary
```

The release profile uses fat LTO and `panic = "abort"`. The CPU flags are for speed: with `bmi1` and
`popcnt` enabled the bit scans and piece counts compile to single instructions, and the engine still
builds and runs without them, only slower. Build on the machine that will run it.

**ARM (for example a Raspberry Pi 5):** leave out the x86 flags, which do not exist there:

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

The engine has no architecture-specific code beyond an x86 shortcut that falls back to portable
code. The perft tests were run for `aarch64` under emulation and pass.

```text
uci
position startpos moves e2e4 e7e5
go movetime 1000
```

**UCI options:**

| Option | Type | Default | Meaning |
|---|---|---|---|
| `Hash` | spin, 1-4096 | 64 | Transposition table size in MB |
| `Threads` | spin, 1-256 | 1 | Search threads; more than one uses Lazy SMP with a shared table |
| `Move Overhead` | spin, 0-5000 | 10 | Milliseconds kept back per move for GUI and network latency |
| `Clear Hash` | button | | Empties the transposition table |
| `OwnBook` | check | false | Answer timed `go` commands from the book while it has a legal move; analysis (`infinite`, `depth`, `nodes`, `mate`, `searchmoves`) always searches |
| `BookFile` | string | empty | Path to a Polyglot `.bin` book; loading it reports an error if it is missing or empty |
| `MultiPV` | spin, 1-256 | 1 | Root moves to report per iteration, one `info ... multipv k` line each; 1 searches exactly as before |
| `Ponder` | check | false | Tells the engine the GUI may send `go ponder`; pondering works either way |

`go` understands `depth`, `nodes`, `movetime`, `mate`, `wtime/btime/winc/binc/movestogo`,
`infinite`, `searchmoves` and `ponder`. A ponder search ignores the clock until `ponderhit`, then
plays on the clock from that moment; it answers only after `ponderhit` or `stop`. `bestmove` names
the expected reply as `ponder <move>` when the PV has one. `bench [depth]` searches 14 built-in positions to a fixed depth and
prints the node count and nodes per second; the node count changes only when the search does.

Each finished iteration prints one `info` line. Once a search has run 3 seconds, it also prints
`info depth D currmove M currmovenumber N` for each root move, and a `score ... lowerbound` or
`upperbound` line when a root search fails outside its aspiration window and is searched again.

## Playing a chess.com bot (relay)

`relay` lets Lemonate play a chess.com computer bot (Play → Play Bots) **with moves copied by
hand**. You type the bot's move, Lemonate thinks, and the relay prints the move for you to make
on chess.com.

**Relay by hand only.** chess.com's Fair Play Policy does not cover games against their bots,
but their User Agreement forbids scripts and automation that touch the site. So the relay never
contacts chess.com: no browser control, no screen reading, no network calls. A person reads every
move off one screen and plays it on the other. Do not add anything that changes that.

On bawn, over ssh:

```bash
cd ~/code/lemonate
RUSTFLAGS="-C target-cpu=native -C target-feature=+bmi2,+popcnt" cargo build --release
./target/release/relay                    # 2 s per move; --movetime 5000 for 5 s
```

It asks for Lemonate's colour (`w`/`b`; this is the colour you pick on chess.com) and the bot's
name (e.g. `Martin`), then starts the game:

- At `Bot's move 1.` type the bot's move as chess.com shows it: `Nf3`, `exd5`, `O-O`, `e8=Q+`
  (check signs, a missing `x` and `0-0` are fine), or UCI such as `g1f3`. A typo or illegal move
  is refused and asked again. The game does not change.
- Lemonate's reply appears between `====` lines, e.g. `PLAY:   3... Nf6` followed by
  `knight g8 -> f6`. Make that move on chess.com.
- `undo` takes back the last move pair (the bot's move and Lemonate's reply), for when a move was
  mistyped or misclicked. `board` shows the position from Lemonate's side, `fen` prints the FEN,
  `moves` lists the game so far, and `help` lists the commands.
- `quit` ends the game and saves it. `quit 1-0`, `quit 0-1` or `quit 1/2-1/2` records a result
  decided off the board (resignation, time, a draw by agreement). Checkmate, stalemate,
  threefold repetition, the 50-move rule and insufficient material are detected, announced and
  saved without asking.

The PGN goes to `games/relay/` (gitignored), and its path is printed. Other options:
`--threads N`, `--hash MB`, `--color white|black` and `--bot NAME` to skip the questions,
`--out DIR`, and `--engine PATH`. `./target/release/relay --check FILE.pgn` replays a saved game
and checks that every move is legal.

## What is in it

| Area | Where | Notes |
|---|---|---|
| Board, move generation | `src/board`, `src/magic`, `src/bitboard` | Magic bitboards, Zobrist hashing, FEN, make/unmake |
| Search | `src/search` | Iterative deepening, aspiration windows, principal variation search, transposition table (also in quiescence), null move, ProbCut, reverse futility and futility pruning, late move pruning, late move reductions, the improving heuristic, singular extensions, internal iterative reduction, killers and history, quiescence with SEE, draw detection (repetition, 50-move, dead material), time management that adapts to best-move stability, Lazy SMP |
| Evaluation | `src/nnue`, `nets/` | NNUE: a `(768 -> 256) x 2 -> 1` SCReLU net, i16, embedded from `nets/`, updated incrementally along the search line, AVX2 when the build enables it; drawn material scores 0. Trained by `src/bin/nnue-trainer` on self-play data from `src/bin/datagen`; see `research/nnue/README.md` |
| Hand-crafted evaluation | `src/eval` | Tapered material and piece-square tables, pawn structure, king safety (pawn shield, open files, king attack), mobility, bishop pair, rooks; no longer used by the search, kept for the tuner and as the first data generator's evaluation |
| UCI | `src/uci` | Search runs on a worker thread so `stop` works at any time |
| Opening book | `src/book` | Polyglot reader and hashing, used when `OwnBook` is on and `BookFile` is set |
| Relay | `src/bin/relay` | Copy moves by hand between Lemonate and a chess.com bot (above) |
| Tuner | `src/bin/tuner` | Texel tuning of the hand-crafted evaluation weights from a labelled EPD file |

## Tests

```bash
cargo test --release            # unit tests, perft, end-to-end UCI tests
cargo bench --bench perft       # move generation, evaluation and fixed-depth search timings
```

- `tests/perft.rs` pins node counts for standard perft positions. Deeper counts sit behind the
  `slow-tests` feature so the main test run stays fast (CI runs them in their own job):
  `cargo test --release --features slow-tests --test perft`, about 10 s on bawn.
- `tests/differential/run.sh` compares perft with Stockfish on thousands of book positions.
- `tests/sts.rs` plays 150 positions of the Strategic Test Suite at 30 000 nodes each (about
  3 s) and fails if the score drops below a floor set from main; see `bench/sts/README.md`.
- `tests/uci.rs` starts the real binary and checks protocol behaviour: bad input, tiny clocks,
  negative times, illegal moves in `position`.
- Some book tests look for `bins/Perfect2021.bin`, which is not in the repository; they skip
  when it is missing.

## Measuring changes

The tools beside the engine each answer a different question.

| Question | Tool | How |
|---|---|---|
| Did a change make the engine stronger? | `research/` | An SPRT match against the baseline on a test machine decides; see `research/README.md` |
| How fast is each version? | `bench/` | Replays the git history in containers and plots a record progression; see `bench/README.md` |
| Is a change faster, with the same search? | `bench/bench.py compare A B` | Interleaved runs with a confidence interval; reports whether the node counts match |
| Did a change break the engine's judgement? | `bench/bench.py sts` | Strategic Test Suite at a fixed node budget, seconds; a smoke signal before the SPRT |
| Which values should the search constants have? | `bench/spsa.py` | SPSA over `src/search/params.rs` with a `--features tune` build; see `bench/README.md` |
| Did this commit make the engine slower? | `bench/bench.py check` | Runs before every push on bawn (below); about 20 s, pass or regress |

### Before you push (Toby and agents)

On bawn, enable the pre-push hook once per clone (worktrees share it):

```bash
git config core.hooksPath bench/hooks
```

Every `git push` then runs `bench/bench.py check` on each pushed branch tip. It builds the tip and
the `main` commit it branches from, races them on 8 cores, and blocks the push only when the tip
is measurably slower than the tolerance in `bench/config.json` (1%). A tip with no engine change
passes at once. Results are stored as git notes on the commit (`bench/bench.py checks` lists them).
To push past a known, intended slowdown: `LEMONATE_BENCH=skip git push`. Without the hook, run
`bench/bench.py check` yourself before pushing. GitHub Actions runs only the fast checks (build,
tests, clippy, `cargo fmt --check`, tooling tests, caltrop); benchmarks never run there.

`research/CATALOG.md` lists every experiment that has been tried, including the ones that failed.

## Repository layout

```text
src/            engine library, the `lemonate` binary, and the `tuner`, `datagen` and `nnue-trainer` binaries
nets/           the embedded NNUE net
tests/          perft, end-to-end UCI and relay tests
benches/        criterion benchmarks
bench/          speed history, A/B compare, SPRT queue (Python, stdlib only)
research/       experiment gate, catalog and backlog
docs/           design specs and plans
examples/       small debugging programs
```
