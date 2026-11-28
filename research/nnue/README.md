# NNUE for Lemonate

Goal: replace the hand-crafted evaluation (`src/eval`) with an efficiently updatable neural
network, the largest strength lever left. Main today rates about 1820 on the Stockfish `UCI_Elo`
scale (`bench/elo.jsonl`). This file is the plan (phase 1); each later phase adds its write-up
below and lands in its own pull request.

## Hardware

Everything runs on bawn: i7-12700 (8 P-cores with hyperthreads + 4 E-cores = 20 threads, AVX2,
no AVX-512), 46 GB RAM (about 26 GB free), no NVIDIA or AMD GPU. The SPRT runner takes the 16
P-core threads while a match plays, so long jobs get about 4 threads during a match and about 16
between matches, at `nice 19` / `ionice -c3`.

## Decisions

| Question | Choice | Why |
|---|---|---|
| Architecture | `(768 -> 256) x 2 -> 1`, perspective, SCReLU, one output, no buckets | The standard first net. 768 = 2 colours x 6 pieces x 64 squares. 256 hidden keeps an accumulator row at 16 AVX2 registers, so an update costs a few dozen instructions. |
| Quantisation | feature weights and accumulator i16 (QA = 255), output weights i16 (QB = 64), output i32, scale 400 | Fits the SCReLU trick (`clamp(x)^2` in i32 via `madd`), the usual bullet layout, so a future bullet-trained net loads unchanged. |
| Net file | about 394 KB (`768*256*2 + 512*2 + 2` bytes), embedded with `include_bytes!` from `nets/` | Builds and CI need no download. One net in the tree at a time; each retrain adds about 400 KB to git history, acceptable for the handful of nets planned. A larger net later moves to a release asset. |
| Trainer | small std-only CPU trainer in the repo (`src/bin/nnue-trainer`) | bullet (checked at `d8a6bee`, 2026-11-27) supports only CUDA, ROCm and Metal; it has no CPU backend, and bawn has none of those GPUs. A sparse 768x256 net is cheap on CPU: about 35k multiply-adds per position forward and backward, so a few threads do roughly 10^5-10^6 positions per second (measured in phase 3). |
| Loss | sigmoid(eval / 400) against a blend `0.75 * sigmoid(score / 400) + 0.25 * result`, mean squared error, Adam, batch 16384, step learning-rate decay | Common recipe; the WDL share corrects the search scores of the engine that made the data. |
| Data format | bulletformat `ChessBoard` (32 bytes: occupancy, 4-bit pieces, side-to-move-relative score i16, result, king squares) | An existing open format: bullet-utils can shuffle, interleave and convert it, and a GPU trainer could read it later. 100M positions = 3.2 GB. |
| Data source | self-play with the current engine at 5000 nodes per move, 8 random opening plies, one thread per game, fresh tables per game | Fixed nodes makes it deterministic and load-independent. Positions kept: not in check, best move quiet (no capture or promotion), no mate score, ply >= 8. Games end on mate, draw rules, or adjudication (resign at |score| >= 2000 for 4 plies; draw after ply 80 at |score| <= 10 for 10 plies). |

## Throughput and schedule (estimates, measured in each phase)

- Engine speed on a loaded bawn hyperthread: 650-830k nodes/s (`bench`, `go nodes 5000` at the
  start position: 6 ms). At 5000 nodes and about 70% of positions kept: about 400k positions per
  hour per thread, so about 1.6M/hour on 4 threads and about 6M/hour on 16.
- First batch: 20M positions, about 12 hours if a match runs the whole time, about 4 hours if
  not. Enough for a first 256-wide net to beat the hand-crafted eval clearly; more data is the
  first lever after that (50-100M).
- Training: 20M positions x 40 passes = 800M samples. At a conservative 300k samples/s on 4
  threads that is 45 minutes; even 5x slower it is an afternoon.
- Inference: an accumulator update per move is 2-4 feature rows x 2 perspectives x 256 i16; the
  output is 512 SCReLU products. That is likely no slower than the current evaluation (mobility,
  pawn structure, king safety on every leaf), so nps may hold; time to depth and the SPRT decide.

| Phase | What | Wall time |
|---|---|---|
| 1 | this plan | done |
| 2 | `src/bin/datagen` (deterministic, resumable, nice'd) + the 20M batch | half a day of code, then the batch runs in the background |
| 3 | trainer, net #1, inference with incremental accumulators in make/unmake, AVX2 + scalar fallback | one day, overlapping the batch |
| 4 | tests, STS, speed, SPRT vs main (bounds [0, 5]); retrain on more data while it gains | hours per SPRT, depending on the queue |

Is it worth it on this hardware? Yes: data generation is the only slow part and it is bounded by
CPU hours we have (the 20M batch is under a day even with a match running all the time), and
training a net this size on CPU takes under an hour. A GPU would only matter for much larger
nets or billions of positions, which is not where a first NNUE gains its Elo.

## Phase 2: data generation

`src/bin/datagen` plays the engine against itself and writes bulletformat `ChessBoard` records
(`src/nnue/data.rs`; a unit test checks the packing against bulletformat 1.8.0's own parser).

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release --bin datagen
nice -n 19 ionice -c3 target/release/datagen --out DIR --games 140000 --threads 4 --seed 1
```

- **Deterministic:** game `g` depends only on `--seed`, `g` and the binary. Chunks of `--chunk`
  games go to `chunk-<k>.bin` through a temporary file and a rename. `tests/datagen.rs` checks
  that 1 and 3 threads write the same bytes, and that a deleted chunk comes back byte for byte.
- **Resumable:** run the same command again; finished chunks are skipped. The thread count can
  change between runs (more threads while no SPRT plays).
- **Kept positions:** not in check, best move quiet, no mate score. Score = the search score,
  side-to-move relative; result = the game result.
- **Game ends:** mate, stalemate, fifty moves, dead material, threefold repetition, a 400-ply
  cap, resign (|score| >= 2000 for 4 plies), draw adjudication (from ply 80, |score| <= 10 for
  10 plies). Openings whose first search is beyond +/-1000 are redrawn.

**A trap found on the way:** the first version ended a game on the first repeated position.
68% of games then ended as "draws" by repetition (136 of 200), with only 17% of positions
labelled decisive. The engine repeats once and then deviates, because its search scores a
repetition inside the tree as a draw. With threefold, 132 of 200 games end by resign, 33 on a
draw rule, 18 adjudicated drawn, 14 by repetition and 3 by mate, at 186 plies per game.

**Throughput on bawn** (4 threads, `nice 19`, an SPRT on the 16 P-core threads, load about 17):
2.1M positions/hour, 146 kept positions per game. The first batch is 140,000 games (seed 1,
binary `4fc8cd161a`), about 20M positions (640 MB). It is stored on bawn in
`~/data/lemonate-nnue/batch1` and is not in the repository.

### More machines: the CPU pool

`--chunks FIRST..END` limits a run to a range of chunk indices. A chunk's games depend only on the
seed and the game number, so machines share one seed's game space without overlap, and merging
is copying their `chunk-*.bin` files into one directory. For the pool, datagen is built as a static
musl binary for x86-64-v2 (no AVX2 needed):

```bash
rustup target add x86_64-unknown-linux-musl
RUSTFLAGS="-C target-cpu=x86-64-v2 -C target-feature=+crt-static" \
  cargo build --release --bin datagen --target x86_64-unknown-linux-musl
```

The evaluation is integer arithmetic and the search stops on a node count, so the build target does
not change the games: games 0-1 from the musl binary are byte-identical to the start of batch 1's
chunk 0, written by bawn's native build.

Seed 1 is split by chunk range (500 games per chunk, `--games 1000000`): bawn's batch 1 is chunks
0..280, and the pool hosts take ranges above 280.
