# Lemonate

[![CI](https://github.com/Toby-Faucher/lemonate/actions/workflows/ci.yml/badge.svg)](https://github.com/Toby-Faucher/lemonate/actions/workflows/ci.yml)

Lemonate is a UCI chess engine written in Rust, with an NNUE evaluation and a multithreaded
alpha-beta search. It has no dependencies outside the standard library, the net is built into the
binary, and it runs in any UCI chess GUI.

## Strength

<!-- RATING: update this block after each bench/elo.py run; bench/elo.jsonl is the source. -->
**About 2700 Elo** on the Stockfish 15.1 `UCI_Elo` scale: the last two 400-game gauntlets give
2690 ± 39 (main `6f28047`, net 14h, 2026-12-18) and 2703 ± 42 (main `82383cc`, net 13, 2026-12-17),
the same within the error. Each is 100 games against Stockfish 15.1 limited to `UCI_Elo` 2100,
2400, 2700 and 2850, at 10+0.1 s, one thread each.
*The shipped net is three nets newer than that and has no gauntlet of its own.* Each was measured by
an external A/B against Stockfish at `UCI_Elo` 2700 (4000 games per side): net 14v768 +11.7 ± 12.6,
net 14v768sf +21.5 ± 12.6, net 14v768sf2 +9.1 ± 12.5 over the net before it. These are not added
into a new rating here.
<!-- /RATING -->

This is not a CCRL or CEGT rating; those lists use their own pools and time controls. How the
rating is measured: [`bench/README.md`](bench/README.md); every row: [`research/ratings.md`](research/ratings.md).

## Features

- **Search:** iterative deepening with aspiration windows, principal variation search,
  transposition table, null-move pruning, ProbCut, (reverse) futility pruning, late move pruning
  and reductions, singular extensions, internal iterative reduction, killer, history, pawn history
  and correction history move ordering and scoring, quiescence search with SEE, and time
  management that adapts to best-move stability.
- **Evaluation:** NNUE, a v4 net: 768 inputs per perspective into a 768-wide first layer, the two
  perspectives clamped and multiplied pairwise, then a dense head (16 -> 32 -> 1, int8) chosen by
  piece count. It is updated incrementally and vectorised with AVX2, AVX-VNNI or SSE4.1 kernels,
  picked at run time. The net is built into the binary (`nets/lemonate-1.nnue`, 1.3 MB) and is
  trained by the project's own tools on self-play data, positions re-scored by Stockfish, and
  Stockfish's public training data (see [License](#license)). `EvalFile` loads another net from disk.
- **Lazy SMP:** any number of threads sharing one lockless transposition table.
- **Endgame tablebases:** Syzygy WDL probing in the search and DTZ at the root (`SyzygyPath`),
  with its own std-only prober, a port of Fathom; checked against python-chess on 60 000 random
  3-5 piece positions.
- **Chess960:** `UCI_Chess960`, castling with any king and rook files; X-FEN and Shredder-FEN.
- **UCI:** `Hash`, `Threads`, `MultiPV`, pondering, `Move Overhead`, `UCI_ShowWDL` (a win/draw/loss
  estimate), `UCI_Chess960`, `EvalFile`, Polyglot opening books, `go` with clocks, depth, nodes,
  mate and `searchmoves`, and a `bench` command.
- **Move generation:** bitboards with magic sliding attacks; perft-tested, and checked against
  Stockfish on thousands of positions. The parsers (FEN, UCI, Polyglot, net files, binpack) have
  `cargo-fuzz` targets in `fuzz/`.
- **Training tools** (`src/bin`): self-play data generation, a CPU trainer (cosine or linear
  learning-rate schedule, an input factoriser, AVX2 gradient kernels), an importer for Stockfish
  binpack data, and a relabeller that re-scores positions with Stockfish. See
  [`research/nnue/README.md`](research/nnue/README.md).
- **Where it plays:** a Lichess bot runs Lemonate, and the
  [`relay`](#relay-play-a-chesscom-bot-by-hand) tool plays chess.com bots by hand.

## Build and run

You need a Rust toolchain ([rustup](https://rustup.rs) installs the one pinned in
`rust-toolchain.toml`).

```bash
git clone https://github.com/Toby-Faucher/lemonate
cd lemonate
RUSTFLAGS="-C target-cpu=native" cargo build --release
./target/release/lemonate
```

`target-cpu=native` makes a binary tuned for your CPU (popcount, BMI2, AVX2 on modern x86); leave
it out for a portable, slower build, which still picks the AVX2 or SSE4.1 NNUE kernels at run time.
It builds on x86-64 and ARM (for example a Raspberry Pi); on ARM leave out any x86 flags. The
build commands for each case, and a profile-guided build, are in
[`docs/development.md`](docs/development.md).

**In a GUI:** add `target/release/lemonate` as a UCI engine in Cute Chess, Arena, BanksiaGUI,
En Croissant or any other UCI GUI. **By hand:** type UCI commands:

```text
uci
setoption name Threads value 4
position startpos moves e2e4 e7e5
go movetime 1000
```

Every option and command: [`docs/uci.md`](docs/uci.md).

## Relay: play a chess.com bot by hand

`relay` lets Lemonate play a chess.com computer bot (Play → Play Bots) **with moves copied by
hand**. You type the bot's move, Lemonate thinks, and the relay prints the move for you to make
on chess.com.

**Relay by hand only.** chess.com's Fair Play Policy does not cover games against their bots,
but their User Agreement forbids scripts and automation that touch the site. So the relay never
contacts chess.com: no browser control, no screen reading, no network calls. A person reads every
move off one screen and plays it on the other. Do not add anything that changes that.

```bash
./target/release/relay                    # 2 s per move; --movetime 5000 for 5 s
```

Commands, options and saved games: [`docs/relay.md`](docs/relay.md).

## Testing and development

```bash
cargo test --release
```

Changes to the search and evaluation are tested by an SPRT match against the current version
before it is merged; [`research/CATALOG.md`](research/CATALOG.md) records every experiment,
including the ones that failed. Start with:

- [`docs/development.md`](docs/development.md): code map, tests, CI, speed checks
- [`docs/GUIDE.md`](docs/GUIDE.md): a guided tour of the code with exercises
- [`research/README.md`](research/README.md): the SPRT experiment workflow
- [`bench/README.md`](bench/README.md): speed history, Elo rating, SPSA tuning
- [`docs/README.md`](docs/README.md): all documentation

## License

Lemonate is released under the [MIT License](LICENSE).

The Syzygy prober in `src/syzygy` is a port of [Fathom](https://github.com/jdart1/Fathom)'s
`tbprobe.c` (MIT; copyright 2013-2018 Ronald de Man, 2015 basil00, 2016-2025 Jon Dart); its
licence text is in [`src/syzygy/LICENSE-Fathom`](src/syzygy/LICENSE-Fathom). The test tables in
`tests/data/syzygy` are unchanged Syzygy files from the public Lichess mirror.

The embedded net (`nets/lemonate-1.nnue`) was trained in part on positions from the Stockfish
project's training data, which is available under the
[Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/). The net is a Produced
Work under that licence and is offered under this repository's licence; the notice, with the
converter and recipe, is in [`nets/NOTICE.md`](nets/NOTICE.md).
