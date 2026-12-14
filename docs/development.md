# Development: code map, tests and measuring changes

New to the code? Start with [`GUIDE.md`](GUIDE.md), a guided tour in learning order with exercises.

## Code map

| Area | Where | Notes |
|---|---|---|
| Board, move generation | `src/board`, `src/magic`, `src/bitboard` | Magic bitboards, Zobrist hashing, FEN, make/unmake |
| Search | `src/search` | Iterative deepening, aspiration windows, principal variation search, transposition table (also in quiescence), null move, ProbCut, reverse futility and futility pruning, late move pruning, late move reductions, the improving heuristic, singular extensions, internal iterative reduction, killers and history, quiescence with SEE, draw detection (repetition, 50-move, dead material), time management that adapts to best-move stability, Lazy SMP |
| Evaluation | `src/nnue`, `nets/` | NNUE: a `(768 -> 256) x 2 -> 1` SCReLU net, i16, embedded from `nets/`, updated incrementally along the search line, AVX2 when the build enables it; drawn material scores 0. Trained by `src/bin/nnue-trainer` on self-play data from `src/bin/datagen`; see [`research/nnue/README.md`](../research/nnue/README.md) |
| Hand-crafted evaluation | `src/eval` | Tapered material and piece-square tables, pawn structure, king safety (pawn shield, open files, king attack), mobility, bishop pair, rooks; no longer used by the search, kept for the tuner and as the first data generator's evaluation |
| UCI | `src/uci` | Search runs on a worker thread so `stop` works at any time; see [`uci.md`](uci.md) |
| Opening book | `src/book` | Polyglot reader and hashing, used when `OwnBook` is on and `BookFile` is set |
| Relay | `src/bin/relay` | Copy moves by hand between Lemonate and a chess.com bot; see [`relay.md`](relay.md) |
| Tuner | `src/bin/tuner` | Texel tuning of the hand-crafted evaluation weights from a labelled EPD file |

## Repository layout

```text
src/            engine library, the `lemonate` binary, and the `relay`, `tuner`, `datagen` and `nnue-trainer` binaries
nets/           the embedded NNUE net
tests/          perft, end-to-end UCI, STS, datagen and relay tests; differential perft against Stockfish
benches/        criterion benchmarks
bench/          speed history, A/B compare, SPRT queue, Elo rating, SPSA (Python, stdlib only)
research/       experiment gate, catalog and backlog
docs/           this documentation, plus design specs and plans in docs/superpowers
examples/       small debugging programs
poster/         a standalone HTML explainer of alpha-beta search
```

## Building

```bash
RUSTFLAGS="-C target-cpu=native -C target-feature=+bmi2,+popcnt" cargo build --release
```

The release profile uses fat LTO and `panic = "abort"`. The CPU flags are for speed: with `bmi2` and
`popcnt` enabled the bit scans and piece counts compile to single instructions, and with AVX2
(implied by `target-cpu=native` on a modern x86 CPU) the NNUE runs vectorised. The engine still
builds and runs without them, only slower. Build on the machine that will run it.

On ARM (for example a Raspberry Pi 5) leave out the x86 flags, which do not exist there:
`RUSTFLAGS="-C target-cpu=native" cargo build --release`. The engine has no architecture-specific
code beyond x86 shortcuts that fall back to portable code. The perft tests were run for `aarch64`
under emulation and pass.

### Profile-guided build (PGO)

```bash
nix build --no-link --print-out-paths nixpkgs#llvmPackages_21.llvm   # once: llvm-profdata of rustc 1.95's LLVM
LLVM_PROFDATA=<that path>/bin/llvm-profdata \
RUSTFLAGS="-C target-cpu=native -C target-feature=+bmi2,+popcnt" scripts/pgo-build.sh
# -> target/release/lemonate-pgo   (--out FILE, --target x86_64-unknown-linux-musl, --help for the rest)
```

`scripts/pgo-build.sh` builds an instrumented engine, runs a fixed single-threaded workload on it (`bench 12` and
four 100-ply self-play games with every move searched to depth 11), merges the profile and builds the final binary
with it, like Stockfish's `make profile-build`. It needs no network: only cargo, rustc and an `llvm-profdata` whose
LLVM major version equals rustc's (`rustc -vV`; with rustup, `rustup component add llvm-tools` provides it and the
script finds it). A mismatched tool is refused. Fixed depths and one thread make the profile, and so the binary,
reproducible. It takes under a minute here.

PGO changes only how the compiler lays out and inlines the code: `bench` must print the same node count as a plain
release build (the script checks the PGO binary against the instrumented one and fails on a difference; compare with
a plain build too before relying on it). Whether it is faster on a given CPU is a speed question for `bench/bench.py`
on bawn (PGO binary against plain, same rustflags); until that gate passes, the default builds stay plain.
CI keeps plain builds and only parses the script and runs `bench/test_pgo.py`, which runs it against fake tools.

`LEMONATE_PGO=1` makes `bench/sprt.py` (bawn builds, and the musl builds of `--runner batch`) build both engines of
a match with the script instead of `cargo build --release`; unset or `0` is the plain build and leaves every cache key
as it was. Set `LLVM_PROFDATA` too when rustup's `llvm-tools` is not installed.
compiler the engine is checked on.

## Tests

```bash
cargo test --release            # unit tests, perft, end-to-end UCI tests
cargo bench --bench perft       # move generation, evaluation and fixed-depth search timings
```

- `tests/perft.rs` pins node counts for standard perft positions. Deeper counts sit behind the
  `slow-tests` feature so the main test run stays fast (CI runs them in their own job):
  `cargo test --release --features slow-tests --test perft`, about 10 s on the benchmark machine.
- `tests/differential/run.sh` compares perft with Stockfish on thousands of book positions.
- `tests/sts.rs` plays 150 positions of the Strategic Test Suite at 30 000 nodes each (about
  3 s) and fails if the score drops below a floor set from main; see
  [`bench/sts/README.md`](../bench/sts/README.md).
- `tests/uci.rs` starts the real binary and checks protocol behaviour: bad input, tiny clocks,
  negative times, illegal moves in `position`.
- Some book tests look for `bins/Perfect2021.bin`, which is not in the repository; they skip
  when it is missing.

GitHub Actions (`.github/workflows/ci.yml`) runs only the fast checks: build, tests, deep perft,
unit tests with overflow checks, clippy, `cargo fmt --check`, the Python tooling tests, and
[caltrop](https://github.com/Toby-Faucher/caltrop) lint rules (`caltrop.toml`). Benchmarks and
matches never run there.

## Measuring changes

The tools beside the engine each answer a different question.

| Question | Tool | How |
|---|---|---|
| Did a change make the engine stronger? | `research/` | An SPRT match against the baseline on a test machine decides; see [`research/README.md`](../research/README.md) |
| How strong is a version on an absolute scale? | `bench/elo.py` | Games against Stockfish 15.1 at fixed `UCI_Elo` levels; results in `bench/elo.jsonl`; see [`bench/README.md`](../bench/README.md) |
| How fast is each version? | `bench/` | Replays the git history and plots a record progression; see [`bench/README.md`](../bench/README.md) |
| Is a change faster, with the same search? | `bench/bench.py compare A B` | Interleaved runs with a confidence interval; reports whether the node counts match |
| Did a change break the engine's judgement? | `bench/bench.py sts` | Strategic Test Suite at a fixed node budget, seconds; a smoke signal before the SPRT |
| Which values should the search constants have? | `bench/spsa.py` | SPSA over `src/search/params.rs` with a `--features tune` build; see [`bench/README.md`](../bench/README.md) |
| Did this commit make the engine slower? | `bench/bench.py check` | Runs before every push on the benchmark machine (below); about 20 s, pass or regress |

[`research/CATALOG.md`](../research/CATALOG.md) lists every experiment that has been tried,
including the ones that failed, with its SPRT result.

### Before you push

On the benchmark machine, enable the pre-push hook once per clone (worktrees share it):

```bash
git config core.hooksPath bench/hooks
```

Every `git push` then runs `bench/bench.py check` on each pushed branch tip. It builds the tip and
the `main` commit it branches from, races them on 8 cores, and blocks the push only when the tip
is measurably slower than the tolerance in `bench/config.json` (1%). A tip with no engine change
passes at once. Results are stored as git notes on the commit (`bench/bench.py checks` lists them).
To push past a known, intended slowdown: `LEMONATE_BENCH=skip git push`. Without the hook, run
`bench/bench.py check` yourself before pushing.
