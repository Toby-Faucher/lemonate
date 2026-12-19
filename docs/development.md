# Development: code map, tests and measuring changes

New to the code? Start with [`GUIDE.md`](GUIDE.md), a guided tour in learning order with exercises.

## Code map

| Area | Where | Notes |
|---|---|---|
| Board, move generation | `src/board`, `src/magic`, `src/bitboard` | Magic bitboards, Zobrist hashing, FEN, make/unmake |
| Search | `src/search` | Iterative deepening, aspiration windows, principal variation search, transposition table (also in quiescence), null move, ProbCut, reverse futility and futility pruning, late move pruning, late move reductions, the improving heuristic, singular extensions, internal iterative reduction, killers and history, quiescence with SEE, draw detection (repetition, 50-move, dead material), time management that adapts to best-move stability, Lazy SMP |
| Evaluation | `src/nnue`, `nets/` | NNUE: a `(768 -> 256) x 2 -> 1` SCReLU net with 8 output buckets by piece count, i16, embedded from `nets/`, updated incrementally along the search line, SSE4.1 / AVX2 / AVX-VNNI kernels picked at run time (`src/nnue/simd.rs`); v4 nets (`--arch v4`, not shipped) replace the output layer with a dense head (pairwise products -> 16 -> 32 -> 1, int8); drawn material scores 0. Trained by `src/bin/nnue-trainer` on self-play data from `src/bin/datagen`; see [`research/nnue/README.md`](../research/nnue/README.md) |
| Hand-crafted evaluation | `src/eval` | Tapered material and piece-square tables, pawn structure, king safety (pawn shield, open files, king attack), mobility, bishop pair, rooks; no longer used by the search, kept for the tuner and as the first data generator's evaluation |
| Tablebases | `src/syzygy` | Syzygy WDL/DTZ prober, std only, a port of Fathom's `tbprobe.c` (MIT); files mapped with an `extern "C"` `mmap` shim |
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
- `tests/syzygy.rs` probes the five 3-piece tables in `tests/data/syzygy`;
  `python3 tests/syzygy_check.py` (needs `pip install chess` and the 3-4-5 set, on bawn in
  `~/data/syzygy`) compares WDL and DTZ with python-chess on 10 000 random 3-5 piece positions,
  about a fifth with en passant, and skips when either is missing.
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
