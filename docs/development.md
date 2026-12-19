# Development: code map, tests and measuring changes

New to the code? Start with [`GUIDE.md`](GUIDE.md), a guided tour in learning order with exercises.

## Code map

| Area | Where | Notes |
|---|---|---|
| Board, move generation | `src/board`, `src/magic`, `src/bitboard` | Magic bitboards, Zobrist hashing, FEN, make/unmake |
| Search | `src/search` | Iterative deepening, aspiration windows, principal variation search, transposition table (also in quiescence), null move, ProbCut, reverse futility and futility pruning, late move pruning, late move reductions, the improving heuristic, singular extensions, internal iterative reduction, killers and history, quiescence with SEE, draw detection (repetition, 50-move, dead material), time management that adapts to best-move stability, Lazy SMP |
| Evaluation | `src/nnue`, `nets/` | NNUE: a `(768 -> 256) x 2 -> 1` SCReLU net with 8 output buckets by piece count, i16, embedded from `nets/`, updated incrementally along the search line, SSE4.1 / AVX2 / AVX-VNNI kernels picked at run time (`src/nnue/simd.rs`); v4 nets (`--arch v4`, not shipped) replace the output layer with a dense head (pairwise products -> 16 -> 32 -> 1, int8); drawn material scores 0. Trained by `src/bin/nnue-trainer` on self-play data from `src/bin/datagen`; see [`research/nnue/README.md`](../research/nnue/README.md) |
| Hand-crafted evaluation | `src/eval` | Tapered material and piece-square tables, pawn structure, king safety (pawn shield, open files, king attack), mobility, bishop pair, rooks; no longer used by the search, kept for the tuner and as the first data generator's evaluation |
| UCI | `src/uci` | Search runs on a worker thread so `stop` works at any time; see [`uci.md`](uci.md) |
| Opening book | `src/book` | Polyglot reader and hashing, used when `OwnBook` is on and `BookFile` is set |
| Relay | `src/bin/relay` | Copy moves by hand between Lemonate and a chess.com bot; see [`relay.md`](relay.md) |
| Tuner | `src/bin/tuner` | Texel tuning of the hand-crafted evaluation weights from a labelled EPD file |

## Repository layout

```text
src/            engine library, the `lemonate` binary, and the `relay`, `tuner`, `datagen`, `nnue-trainer`, `import-lichess-evals` and `import-binpack` binaries
nets/           the embedded NNUE net
tests/          perft, end-to-end UCI, STS, datagen and relay tests; differential perft against Stockfish
benches/        criterion benchmarks
bench/          speed history, A/B compare, SPRT queue, Elo rating, SPSA (Python, stdlib only)
scripts/        PGO build and its A/B (see Building)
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
(implied by `target-cpu=native` on a modern x86 CPU) the NNUE kernels inline into the search. The
engine still builds and runs without them, only slower; the NNUE then picks its AVX2 kernels at run
time (AVX2, or 128-bit SSE4.1 kernels on a CPU without it); `LEMONATE_SIMD=scalar|sse41|avx2` caps the choice, to measure a lower level. Build on the machine that will run it.

On ARM (for example a Raspberry Pi 5) leave out the x86 flags, which do not exist there:
`RUSTFLAGS="-C target-cpu=native" cargo build --release`. The engine has no architecture-specific
code beyond x86 shortcuts that fall back to portable code. The perft tests were run for `aarch64`
under emulation and pass.

The toolchain is pinned in `rust-toolchain.toml`; `rust-version` in `Cargo.toml` is the oldest
compiler the engine is checked on.

### Profile-guided build (PGO)

```bash
scripts/pgo-build.sh                      # native CPU, result in target/pgo-native/release/lemonate
scripts/pgo-build.sh --cpu x86-64-v2 --out ./lemonate-v2   # for a CPU without AVX2 (the lichess bot's node1)
```

Three steps: build with `-C profile-generate`, run `bench` and a short fixed-node self-play
(`scripts/pgo-selfplay.py`, one game from each position of `bench/suite.epd`, 20000 nodes a move) to write the
profile, merge it with `llvm-profdata`, then build again with `-C profile-use`. `--cpu` is a `-C target-cpu`
value (`native` also sets `+bmi2,+popcnt`, as above). **The profile must come from a binary built for the
same CPU level it is used on**, so each level has its own profile and target dir (`target/pgo-LEVEL`); a
native profile is not applied to a v2 build. It needs the `llvm-tools` rustup component
(`rustup component add llvm-tools`) or `LLVM_PROFDATA=/path/to/llvm-profdata`. `--nodes` and `--plies` change
the self-play length; `RUSTFLAGS_EXTRA` adds flags to all three builds.

PGO changes only code layout and inlining, not the search: the script runs `bench` on the instrumented and the
PGO binary and fails when the node counts differ. Measure a speedup with
`scripts/pgo-ab.py NORMAL PGO --pairs 20`: it runs `bench` on the two binaries interleaved in pairs (the order
flips every pair), each pair pinned to one CPU (`--cpus`, default the E-cores 16-19 of bawn), and prints the mean
ratio of nodes per CPU second with a 95% interval (CPU time, because other jobs share the E-cores and their
share of the wall time would be noise).

**Result (2026-12-18, net 14v768, bawn E-cores, 30 pairs each): PGO is not faster.** Native: -1.0% (95% CI
-3.5% to +1.5%). x86-64-v2 with the SSE4.1 kernels: -1.9% (-4.2% to +0.6%). Same `bench` nodes in every run.
The engine's hot code is hand-written NNUE kernels and a tight search loop that fat LTO already lays out well,
so the profile has little left to improve. The script stays for a different net, toolchain or CPU.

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
