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
- **Settings fingerprint:** `DIR/datagen.fingerprint` records the settings that decide a chunk's
  contents (nodes, soft nodes, seed, chunk size, random plies, resign flags, hash, the embedded
  net's hash and a probe of what this build's search does). Starting again in a directory whose
  record differs is refused with the list of differences, so a resume never appends chunks from
  another recipe. `--threads` and `--chunks` may differ; `--games` may change when the smaller
  count ends on a chunk boundary. A directory of chunks from before fingerprints needs
  `--adopt-existing` once, which trusts that they came from the current settings. Truncated
  chunk files are refused too.
- **Distinct openings:** no two games of a run start from the same position after the random
  plies. The openings are planned up front from the seed alone, so the run stays deterministic
  for any thread count, resume or chunk range, and a game whose first draw was new (nearly all)
  plays the same opening as before. With too few possible openings for the games asked for
  (a tiny `--random-plies`), the surplus games repeat and the run says how many.
- **Game ids:** every record stores its game number (low 24 bits) in the `extra` bytes, which
  bulletformat leaves unused. The trainer holds out whole games for validation with it (a file
  without ids counts as one game), so positions of one game are never in both sets.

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

In the end each pool host ran with its own seed instead (the lab's batch pool, ADR 0028: seeds
1001-1004 for the first job, 2001-2004 for the second), which avoids overlap just as well and keeps
each host's files in its own folder.

## Phase 3: trainer, inference, net #1

**Trainer** (`src/bin/nnue-trainer`, std only): f32 weights, Adam, batch 16384, mean squared error
between `sigmoid(out)` and `0.75 * sigmoid(score / 400) + 0.25 * result`; the learning rate drops
x0.3 at 50%, 75% and 90% of the epochs; weights are clipped to +-1.98 so the i16 quantisation
cannot overflow. Records are decoded on the fly from the 32-byte format, so 20M positions take
640 MB of memory. A unit test compares the gradient with a central finite difference in every
parameter block.

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release --bin nnue-trainer
nice -n 19 target/release/nnue-trainer --data DIR [--data DIR ...] --out net.nnue --epochs 20 --threads 4
```

Measured on bawn: **1.1M positions per second** on 4 threads at `nice 19` while an SPRT used the
P-cores, four times the plan's estimate. 8.5M positions x 20 epochs took 158 s.

**Net file format and output buckets (2026-12-14).** The trainer writes v2 files: a 32-byte header
(`LMNN`, version 2, inputs 768, hidden, buckets, qa 255, qb 64, scale 400, bucket scheme, zero
padding; `NetHeader` in `src/nnue/mod.rs`), then i16 feature weights `[768][H]`, feature bias
`[H]`, output weights `[8][2H]`, output bias `[8]`. The output layer used for a position is
`(pieces - 2) / 4`, at most 7, where `pieces` counts both kings (`lemonate::nnue::bucket`, shared
by engine and trainer). A file without the magic is the old headerless format (394,754 bytes at
H = 256, nets 1-8): it loads with its output layer copied into all buckets, so it evaluates
exactly as before (`tests/nnue_legacy.rs`, `bench 12` nodes unchanged). Smaller hidden sizes load
zero-padded; bigger ones, other quantisation and unknown versions are rejected.
`nnue-trainer --stats` prints the positions per bucket; `--init FILE.f32 [--replicate-output]`
starts from saved float weights (an old one-bucket `.f32` needs `--replicate-output`).

**Recipe flags (untested for strength).** Four options, all off by default; a default run is
bit-identical to the trainer without them (`tests/nnue_trainer.rs` pins the output hashes of the
trainer before they existed). Each needs a training run on net 8's data and an SPRT against the
same recipe without the flag before it is used for a net.

- `--avg-last N`: after each of the last N epochs the trainer adds the float weights to a
  running mean and exports the mean (the `.nnue` and the `.f32`). Training itself is unchanged.
  Averaging happens before quantisation. `N <= --epochs`; `--avg-last 1` is the default run.
- `--init-sparse`: first-layer init for sparse inputs. At most 32 of the 768 inputs are 1, so a
  hidden pre-activation sums at most 32 weights. The dense init, uniform in `+-1/sqrt(768)`,
  assumes 768 unit-variance inputs and gives `Var(pre) = 768 * a^2 / 3 = 1/3`; with 32 active
  inputs it gives `32/768 * 1/3`, 24 times less. The flag uses `a = 1/sqrt(32)`, so
  `Var(pre) = 32 * a^2 / 3 = 1/3` for a full board (fewer pieces give proportionally less).
  Not allowed with `--init`.
- `--loss-power P`: the loss is `|sigmoid(out) - target|^P` instead of the squared error (`P = 2`,
  the default), with gradient `P * |err|^(P-1) * sign(err)`; `P >= 1`. `P = 2.4` weighs large
  misses more. The train and val columns of the log are this loss, so they are not comparable
  across different `P`. Adam's step size does not depend on the gradient's scale, so the learning
  rate needs no rescaling.
- `--sam-rho F`: sharpness-aware minimisation (Foret et al. 2021, "Sharpness-Aware Minimization
  for Efficiently Improving Generalization"). Per batch: compute the gradient `g`; save the
  weights; move them by `F * g / ||g||` (`||g||` is the L2 norm over all parameters, summed in
  f64); compute the gradient again at the moved weights; restore the weights; take the Adam step
  with the second gradient. It aims for flatter minima that generalise better, at twice the
  gradient cost per batch (training takes about twice as long). `F = 0`, the default, is off and
  gives the same bytes as a run without the flag; `F` is a length in weight space, the paper uses
  0.05 for networks trained with SGD. The train column of the log is the loss at the unmoved
  weights. A batch whose gradient is zero or not finite takes the plain step. The two gradients
  use the same thread reduction as a normal run, so a run repeats bit for bit for a given
  `--threads`, and other thread counts differ only by float rounding of the batch sums.

**Comparable validation and duplicate boards (2026-12-14).** Without `--val` the trainer holds out
whole games of its own data (`--validation`), so the val loss of two nets trained on different
data is not comparable. Both options below are off by default; a default run is bit-identical to
the trainer without them (the `tests/nnue_trainer.rs` hashes pin it).

- `--val FILE`: validate on one fixed `.bin` file instead of a split. Nothing is held out of the
  training data, and the file must not be one of the `--data` files. The log gives the file's
  SHA-256 and says how many training positions are also a board of the file (a handful at most;
  `--dedupe` removes them). It cannot be combined with `--validation`. Every epoch line reports
  two losses on the validation set: `val`, against the blended target the net is trained on
  (so it moves with `--wdl`), and `val_result`, against the game result alone, which is the same
  quantity for every net. The sums run over fixed blocks, so the same weights print the same
  figures for any `--threads`.
- `--dedupe`: about 4% of positions repeat an earlier board exactly. The trainer hashes the 24
  board bytes (occupancy and piece nibbles, not score, result or game id; pieces are side-to-move
  relative, so a board and its colour mirror with the other side to move count as one), keeps the
  first copy, and prints how many it dropped and their share. The hash is 64-bit: about 3 false
  matches in 10,000 runs at 100M positions. With `--val`, boards of the val file are dropped from
  the training data too. `--stats --dedupe` shows the bucket counts after the drop.

Make a val file from a seed that no training batch used (batch 1 is seed 1, the pool 1001-1004 and
2001-2004) with the helper, or by hand:

```bash
cargo build --release --bin datagen
research/nnue/make-val.sh ~/data/lemonate-nnue/val-9999.bin           # 7000 games, about 1M positions, seed 9999
# by hand: datagen --out DIR --games 7000 --seed 9999 ; cat DIR/chunk-*.bin > val-9999.bin
nnue-trainer --data DIR --out net.nnue --val ~/data/lemonate-nnue/val-9999.bin
```

Use the same file, and the same search nodes as the training data, for every net being compared,
and compare `val_result`.

**Streaming from disk, `--stream` (2026-12-15).** The in-memory trainer holds every 32-byte record:
120M positions are 3.9 GB, 1B are 32 GB, and bawn has 46 GB. `--stream` keeps memory bounded by a
shuffle buffer and reads the files again every epoch, so the data can be many times the RAM. It is
opt-in; without it the trainer is unchanged (`tests/nnue_trainer.rs` still pins the default run's
hashes).

```bash
nnue-trainer --data DIR [--data DIR ...] --out net.nnue --stream --shuffle-buffer 50000000
```

- `--shuffle-buffer N` (default 50,000,000 positions, 1.6 GB): the most positions held at once.
  `--stream-chunk N` (default 65,536 records, 2 MiB): the unit that is read and ordered; the buffer
  must hold at least one. Both need `--stream`.
- **Start-up scan:** one pass reads and validates every record exactly as the in-memory loader does
  (the same errors naming the file and record) and keeps only counts: positions, the bucket table
  (so `--stream --stats` works without loading anything), the games, and the chunks. Memory for
  the games is about 50 bytes per game (about 150 positions each): 7M games for 1B positions,
  350 MB, freed before training starts. `--limit N` keeps the first N positions in file-name order,
  as before.
- **Validation:** the held-out games come from the same function as the in-memory split, fed
  the same game table and the same seeded RNG, so for a seed the validation set is the in-memory
  mode's, position for position and in the same order (a test checks it, with and without game ids
  and with `--limit`), and the RNG is in the same state afterwards, so the initial weights match
  too. One more pass reads those games into memory (at most 400,000 positions). `--val FILE` works
  as before: fixed file, its sha256 logged, `val` and `val_result` reported.
- **Epochs:** the chunk order is shuffled with a seeded RNG every epoch (files and chunks both: a
  chunk of any file can come next). The next chunks that fit are read, in file order so the disk is
  read sequentially; the held-out games are skipped; the buffer is shuffled in place and trained
  on in batches; then it is refilled. A chunk is never split, so every training position is in
  exactly one buffer per epoch (a test checks it over several epochs, and an epoch that reads
  another count than the scan found stops with "the data changed since the scan"). The buffer
  holds at most `--shuffle-buffer` positions; the last batch of a buffer can be short.
- **Shuffle quality:** positions mix inside a buffer of about N positions drawn from random chunks
  of all files, not across buffers. At 50M of 1B that is a random 5% of the data, thousands of
  chunks from every file. Datagen's output is in game order, so a small buffer or a huge chunk
  shuffles less; do not use a buffer smaller than a few hundred games' worth of chunks. A buffer at
  least as big as the data is one buffer per epoch: a full shuffle.
- **Deterministic:** the order is a function of the data, `--seed`, `--stream-chunk` and
  `--shuffle-buffer`; the threads only split each batch, as in memory. A run repeats bit for bit
  for a seed and a thread count (tested at 2 and 3 threads), and the final lines of the log say
  how many buffers an epoch took and the most positions the buffer held. The streamed net is not
  the in-memory net for the same seed, since the order of the positions differs.
- **`--dedupe` is not available** with `--stream` and is refused with the reason: finding
  repeated boards needs a hash of every board (8 bytes each, 8 GB at 1B) or a pass that sorts
  them. `--dedupe` did not help net 9 on validation (above), so streaming leaves it out rather than
  approximate it. `--val` still counts the training boards that are also in the file (the line
  "N of M training positions are also a board of the --val file"), which is a pass-time hash lookup,
  but cannot remove them.
- **Cost:** every epoch reads the whole data once, plus the scan and the validation pass at the
  start. Reading is sequential inside each buffer, but it is not overlapped with training and the
  in-place shuffle of the buffer takes a few seconds per 50M positions; both are small next to
  the 45 s that 50M positions take to train at 1.1M positions/s. Not measured on 1B positions
  yet. Overlapping the read with training (a second buffer) is the obvious next step if the disk
  is slow.

**Inference** (`src/nnue/mod.rs`): the net is embedded with `include_bytes!` from
`nets/lemonate-1.nnue` (394,754 bytes while it is a headerless v1 net; a unit test checks that it loads). The search keeps a
stack of accumulators (`NnueStack`): making a move only records it, and evaluating brings the
stack up to date from the last fresh entry, so the moves that futility pruning and late move
pruning make and take back at once cost nothing. The kernels (`src/nnue/simd.rs`: accumulator
updates with both perspectives in one pass, refreshes with the sums kept in registers, and the
output layer's SCReLU dot product on `clamp(x) * w` and `clamp(x)`) have a portable version and
explicit AVX2 and AVX-VNNI (`vpdpwssd`) versions, chosen at run time (`Simd::detect`). A build with
`target-cpu=native` inlines them; a generic build (CI, the x86-64-v2 datagen binary) still runs
AVX2 where the CPU has it. All of them are bit-identical, and the tests run every kernel the
machine has against the portable one, on random rows and in random games. Dead-drawn material
still scores 0 before the net is asked.

Correctness checks:

- `incremental_matches_refresh`: random games from four positions with captures, castling, en
  passant and promotions, moves taken back, evaluations at random plies: the stack always equals a
  refresh.
- In debug builds every evaluation in the search compares the stack with a refresh; the whole
  debug test suite (257 tests) ran without a mismatch.
- `evaluation_is_colour_symmetric`: a position and its colour mirror evaluate the same.

One search test assumed the hand-crafted queen value (`test_quiescence_finds_quiet_promotion`
wanted more than 800). The net scores king and queen against king at +823 but already likes a
pawn on the 7th at +549, so the test now asks for more than the midpoint of the net's own stand pat
and queen scores, which is what it meant.

### Pilot net

Trained on 8.5M positions (bawn batch 1 so far, 3.0M, and the pool's first hour, 5.5M), 20
epochs, validation loss 0.00459.

| Check | main | pilot net |
|---|---|---|
| STS, 100 000 nodes | 600/1500 solved, 7895 points (c0115c6) | 666/1500, 8494 points |
| CPU time per node (`bench.py check`) | | -5.1% (95% CI -6.5 .. -3.7) |
| time to depth (`bench.py check`) | | -13.2% |
| SPRT vs main d212a22 (with the king attack term, +94) | | **+234.2 ± 38.1 Elo, H1 in 468 games** (0050) |

The resign adjudication in these matches is one-sided, so a scale difference between the two
evaluations could decide games. The trace checks it: in 443 of 448 adjudicated games the winner's
own score was also +4.00 or more.

### Next

Net #2 on more data: bawn batch 2 and batch-pool job nnue2 are generating with main's datagen,
which now includes the king attack term. Then: more epochs, and a check of the WDL share (0.25).
After that, the net scores its own self-play data.

## Net 2a and net 3: what made the difference

| | data | epochs | STS 100k (solved / points) | SPRT vs the net on main |
|---|---|---|---|---|
| pilot (0050) | 8.5M, hand-crafted scores | 20 | 666 / 8494 | +234.2 ± 38.1 vs the hand-crafted eval |
| net 2a (0051) | 14.9M, hand-crafted scores | 40 | 642 / 8348 | +2.8 ± 9.3, stopped at 4000 games |
| net 3 (0052) | 55.3M, 25.4M of them scored by the pilot net | 25 | 812 / 9938 | **+353.5 ± 46.7, H1 in 424 games** |
| net 4 (0053) | 50.2M, all net-scored: 24.8M by net 3, 25.4M by the pilot | 25 | 820 / 10042 | **+154.6 ± 26.8, H1 in 450 games** |
| 512 wide (0056) | net 4's data + 4M later positions | 25 | 800 / 9981 | -3.5 ± 8.9, stopped at 4000 games |
| net 5 (0058) | 54.2M: 30.0M by net 4, 24.2M by net 3 | 25 | 880 / 10589 | **+105.1 ± 24.2, H1 in 538 games** |
| net 6 (0061) | 69.9M: 30.3M by net 5, 39.6M by net 4 | 25 | 895 / 10682 | **+42.6 ± 16.0, H1 in 976 games** |
| net 7 (0068) | 97.6M: 60.9M by net 6, 36.8M by net 5 | 25 | 886 / 10705 | **+37.8 ± 15.1, H1 in 1108 games** |
| net 8 (0099) | 120.9M: 60.8M by net 6 (net 7's set), 60.1M by main with net 7 (5800e2e) | 25 | not run | **+13.6 ± 8.5, H1 in 3114 games** |
| net 9 (0112), 8 output buckets | 120.9M: the same positions as net 8 | 25 | not run | **+19.3 ± 13.4, H1 in 1100 games** at [0, 10] vs main with net 8 and material scaling |

More data from the same teacher did nothing (net 2a); data scored by the first net did a lot
(net 3). The net learns its teacher's judgement, so each net should score the data for the next.
0052's match ran on a heavily loaded bawn (load 58-80; see its trace), so the size of the gain is
less certain than the error bar says; the verdict is not in doubt.

Net 4 followed the same recipe one step on: data scored by net 3, and the hand-crafted scores
left out. Main with net 3 rated 2057 ± 52 against Stockfish 15.1 (`bench/elo.jsonl`), up from 1819
before NNUE.

A wider hidden layer (512, 0056) on net 4's data did not gain: at about 50M positions the extra
capacity does not pay for its cost. The generations stay at 256. Each generation still gains, by less each time: +353, +155, +105, +43
(net 6). Main with net 5 rated 2328 ± 40 against Stockfish 15.1.

Net 6 also made the search grow a much larger tree to the same depth (+23% nodes, see 0061). The
pruning margins were set with the hand-crafted evaluation's scale, so retuning them for the net is
the next candidate, along with more data per generation.

Ratings against Stockfish 15.1 (`bench/elo.jsonl`): 1819 ± 38 before NNUE, 2057 ± 52 with net 3,
2328 ± 40 with net 5, 2323 ± 43 with net 6 (plus double singular extensions). Net 6's +43 and the
search change's +17 in self-play do not show against Stockfish at this resolution (±40): self-play
gains between close versions shrink against a different opponent, and these gauntlets cannot see
less than about 50 points.

Net 7 doubled the new data per generation (60.9M instead of about 30M) and gained +37.8, close to
net 6's +42.6 rather than continuing the drop, and it shrank the tree again (-12% nodes to depth).
Its STS score was lower than main's, which had gained from search changes, yet it won in games.
Main with net 7 (c619c4c) rated 2338 ± 43 against Stockfish 15.1, within error of net 6's 2323 ± 43.

Net 8 reused net 7's net-6-scored 60.9M and added 60.1M new positions made by main with net 7 at 5000
nodes (a stronger engine than the one that scored net 7's data), 120.9M in all, same architecture and
recipe. It was trained on 16 P-core threads in 2600 s (about 1.1-1.6M positions/s) and gained +13.6 ± 8.5
in 3114 games: smaller again (+43, +38, +14), as the trend predicted. Data generation ran at 8.3M
positions/hour on bawn's 16 P-core threads, 2.4M/hour on its 4 E-cores and 4.8M/hour on the Proxmox batch slot's 8 threads
(static musl build, chunks pulled to bawn with sha256 checks and deleted from the host as they finished).

## Net 9 variants and the fixed validation file

`val-seed9999-1M.bin` (`research/nnue/make-val.sh`, seed 9999, 10,600 games): 1,018,621 positions, sha256
`be6131a7397997d548bb9e130368625e9c8e680b57d0b4961afb8a67ab95f67e`. Scores of each net (trainer run from its `.f32` at a
negligible learning rate; default loss, `--wdl 0.25`), `val` / `val_result`:

| net | val | val_result | SPRT [0, 10] vs main |
|---|---|---|---|
| net 8 | 0.008493 | 0.074509 | - |
| net 9 (8 output buckets) | 0.008220 | 0.074301 | +19.3 ± 13.4, H1 (0112) |
| net 9 `--avg-last 5` | 0.008220 | 0.074314 | -16.5 ± 16.7, H0 (0117) |
| net 9 `--init-sparse` | 0.008328 | 0.074207 | -10.6 ± 14.0, H0 (0118) |
| net 9 `--loss-power 2.4` | 0.008340 | 0.074793 | -7.3 ± 12.6, H0 (0119) |
| net 9 `--dedupe` | 0.008385 | 0.074271 | -8.0 ± 12.8, H0 (0120) |
| net 9 `--sam-rho 0.05` (#247) | 0.008344 | 0.074243 | not run: val 1.5% worse than net 9 |

`--dedupe` on net 8's 120,944,067 positions removes 10,704,612 (8.85%) that repeat an earlier board; the 2-5 piece
bucket loses 57%. None of the three trainer flags, the dedupe or SAM helped on validation (SAM was not played); the output buckets (net 9) did.

## Net recipes (2026-12-14)

Each net's training recipe is a file in [`nets/`](nets/): `net3.json` to `net9.json` (and `net2a.json`).
The next generation starts from the newest one instead of from the ledger and the shell history.

```bash
research/nnue/train.sh research/nnue/nets/net9.json                  # print the command: taskset, nice, trainer, arguments
research/nnue/train.sh research/nnue/nets/net9.json --args           # the trainer's arguments, one per line (for diffs)
research/nnue/train.sh research/nnue/nets/net9.json --run --out ~/data/lemonate-nnue/nets/net9b.nnue
research/nnue/train.sh research/nnue/nets/net9.json --threads 4 --cpus 16-19 -- --dedupe   # after `--`: extra trainer flags
```

`train.sh` reads the data dirs from the recipe (paths relative to `$LEMONATE_DATA`, default
`~/data/lemonate-nnue`), `--epochs` from `trainer.args`, and the threads, CPUs and `nice` from `run`.
The trainer is `$LEMONATE_TRAINER` or `target/release/nnue-trainer`. A recipe is a recipe, not a
guarantee: the trainer at that commit may take other defaults than today's, so a bit-identical rerun
needs the commit named in `trainer.commit` (when it is known). `python3 research/nnue/test_recipes.py`
checks the files and pins that `train.sh` gives net 8 and net 9 the argument lists of the scripts that
trained them (`bin/train-net8.sh` and `bin/train-net9.sh` on bawn, compared in a dry run on 2026-12-14).

What a recipe holds (schema 1):

| Field | Meaning |
|---|---|
| `sprt` | the experiment id in `research/experiments/` and the verdict |
| `data.dirs` | every `--data` dir: chunk files, records, and how it was generated (`datagen`: commit, binary, flags, the net that scored it) |
| `data.manifests` | the manifest files kept on bawn next to the data, with their sha256 (`net7-data.sha256` has a sha256 per chunk; `net8-new-data.manifest` has size only) |
| `trainer` | commit and binary, `args` (what goes after `--out`), the defaults the run relied on |
| `run` | threads, `taskset` CPUs and `nice` of the run |
| `result` | wall time, epochs, final losses of the run's own split, and the score on the fixed val file |

The value `"unknown"` means it was not recorded and could not be recovered; nothing in a recipe is
guessed. What is not known:

- Trainer commits. `bin/nnue-trainer-net8` and `bin/nnue-trainer-net9` are binaries without a recorded
  commit; the files give the branch and date they were built from. Datagen's commit is known for net 8's new data
  (main `bb2fd09`) and for nothing older except a note that net 3's datagen was from `14f5928`.
- Nets 2a to 6: the `.args` files and logs on bawn survive, but the chunk dirs have grown since, so the records of the
  listed dirs do not add up to what the log loaded; those recipes say so in `data.warning`. Net 7's, net 8's and net 9's
  dirs add up to the log exactly (97,634,248 and 120,944,067 positions).
- Net 9's data is net 8's. `net8-set/{e,p,x}` on bawn are directories of symlinks to the chunks in
  `net8-new-data.manifest` (`e`: the first 1055 chunks of `batch8`, which kept growing after net 8 started;
  `p`: all of `batch8p`; `x`: `pool8/proxmox/data`). They pin net 8's exact set; recreate them from the manifest.

Nets and the fixed validation file stay outside the repo, on bawn: nets in `~/data/lemonate-nnue/nets`
(`NAME.nnue`, the float weights `NAME.f32` and the training log `NAME.log`), the val file in
`~/data/lemonate-nnue/val/val-seed9999-1M.bin` (1,018,621 positions from datagen seed 9999,
sha256 `be6131a7397997d548bb9e130368625e9c8e680b57d0b4961afb8a67ab95f67e`). Compare nets only on its
`val_result` and `val` (`nnue-trainer --val`): net 8 scores 0.008493 | 0.074509 and net 9 0.008220 | 0.074301.
The trainer's own `val` column of a run is not comparable between nets.

When you train a new net, copy the nearest recipe, fill every field from the run (the datagen commit and flags
when the data is made, the trainer commit with `git rev-parse HEAD` before building it, the log's last lines, the
score on the fixed val file) and commit it with the net. Datagen runs next to a match are pinned with `taskset -c 16-19`
(the E-cores) while an SPRT uses CPUs 0-15.

## v3 inputs: king mirroring and king buckets (i-p16, 2026-12-15)

The next input-architecture step after net 9's output buckets. The net file selects it, so net 9 (v2) loads and
plays bit-identically (`bench 12` 1,192,499 nodes before and after).

**Feature set** (`lemonate::nnue::InputArch`, shared by the engine and the trainer):

- *Mirroring.* Each perspective sees the board from its own side (ranks flipped for Black, as before) and also
  flips files (`square ^ 7`) while its own king is on files e-h, so its king is always on files a-d. The net
  learns one king side instead of two.
- *King buckets.* `K` input blocks of 768, chosen by the perspective's own king rank (from its side): `K = 1`
  no buckets; `K = 2` back rank / the rest; `K = 4` rank 1 / rank 2 / ranks 3-4 / ranks 5-8. Feature index:
  `bucket * 768 + theirs * 384 + piece * 64 + (square ^ flip)`.
- *File format v3.* The v2 header with `version = 3`, `inputs = 768 * K` and byte 19 = `K` (1, 2 or 4); the
  payload is the same with `K` feature-weight blocks. `K = 1` is 401,968 bytes like net 9; `K = 4` is
  1,581,616 bytes. v1 and v2 files load as before (byte 19 must be 0 in v2).

**Engine.** The accumulator stack brings each perspective up to date on its own. A king move that changes its
own side's transform (crossing the d/e line or changing king bucket) cannot be applied as an update; that
perspective is rebuilt at the evaluated position from a refresh cache ("Finny table": one accumulator per
perspective and transform, 16 entries, with the pieces it holds), so a rebuild adds and removes only the pieces
that changed since that transform was last used, usually a few rows instead of 30. The other perspective updates
as usual. Plain v2 nets never rebuild; their only extra work is the per-perspective bookkeeping. Cost: the network
struct reserves room for 4 blocks (1.5 MB instead of 0.4 MB, untouched by v2 nets), and the stack holds the
cache (about 10 KB).

**Trainer.** `nnue-trainer --arch v3 [--king-buckets N]` (N = 1, 2 or 4; default 1) builds the matching features
from the records' king squares (no data change) and writes a v3 file. `--arch v2` is the default and the default
run is bit-identical (the reference hashes in `tests/nnue_trainer.rs`). A v2 `.f32` has the same size as a `K = 1`
v3 one and loads as `--init`, but its e-h king side features then start from the mirrored squares' weights.

**Tests.** `v3_incremental_matches_refresh_across_king_moves` (random games with king walks and castling, 1, 2
and 4 buckets, accumulators compared with a refresh at random plies and after take-backs; fails if the rebuild is
disabled), `v3_refresh_cache_follows_the_board`, colour symmetry and file-mirror symmetry of v3 nets (net 9 is
not mirror symmetric, so the check is not empty), the feature mapping, v3 header round trip and rejects, the
range check skipping unreachable king squares, trainer gradient check and engine-vs-trainer agreement for v3,
and `v3_net_trains_and_the_engine_evaluates_it_like_the_trainer` (a tiny 4-bucket net trains, saves, loads, and
the engine's incremental and full evaluations match the trainer's float weights along a game). Perft unchanged.

**Speed (4-CPU VM, rough).** `bench 12`, 30 interleaved runs pinned to one CPU, mean nps with 95% interval:

| binary | nodes | nps |
|---|---|---|
| main, net 9 | 1,192,499 | 1,160,085 ± 38,885 |
| this branch, net 9 | 1,192,499 | 1,156,605 ± 29,450 (paired ratio 1.004 ± 0.037) |
| this branch, net 9's weights as v3 `K = 1` | 958,778 | 1,149,073 ± 29,064 |
| this branch, net 9's weights as v3 `K = 4` (block copied 4x) | 958,778 | 1,084,496 ± 37,448 |

The two dummy v3 nets search the same tree (958,778 nodes), as they must: their 4 blocks are equal. So `K = 1`
costs about 1% and `K = 4` about 6% in nps here, within this VM's noise for `K = 1`; the real speed gate is
`bench/bench.py compare` on bawn.

**Plan.** `nets/net10-plan.json` (draft): net 9's exact data and recipe with `--arch v3` (net10a), then the
same with `--king-buckets 4` (net10b); score both on the fixed val file, SPRT the better against main.

**net10a (2026-12-14).** `nets/net10a.json`: net 9's data and recipe with `--arch v3` (king mirroring, one king
bucket), 25 epochs, 2105 s on 16 threads. On the fixed val file it scores val 0.008227 | val_result 0.073931 (net 9:
0.008220 | 0.074301: level on val, 0.5% better on val_result). SPRT 0125 [0, 10] at 10+0.1 against main with net 9:
**+10.0 ± 8.0 Elo, H1 in 2942 games** (LLR 2.99); the candidate ran v3's ~1% higher CPU per node, so that is net of
the speed cost. It ships as `nets/lemonate-1.nnue` (v3 header, 401,968 bytes). net10b (`--king-buckets 4`) follows.

**net10b, net10c, net10d (2026-12-15).** With K = 4 and K = 2 king buckets (`--king-buckets`) on the same data the
fixed val file is worse than net10a's (0.008461 and 0.008346 against 0.008227) while the trainer's own train loss is
lower: they overfit 120.9M positions, so neither was played. The first-layer width is the other axis:
`nets/net10d.json` is net 10a's recipe with `HIDDEN = 384` (a constant in `src/nnue/mod.rs`; the trainer follows it),
25 epochs, 2934 s on 16 threads. Fixed val: **0.008153 | 0.073733** (net10a 0.008227 | 0.073931), better on both.
SPRT 0132 [0, 10] against main with net10a: **+36.1 ± 19.3 Elo, H1 in 434 games**. E-core speed gate: bench nodes
-10.1%, CPU per node +3.2%, time to depth -7.0%. It ships as `nets/lemonate-1.nnue` (v3 header, hidden 384, 602,928
bytes). The width is a constant, so a build trains and ships one width; the v1 test fixtures keep their 256 width and the
loader pads narrower nets.

**net10e (2026-12-15).** `nets/net10e.json`: the same recipe with `HIDDEN = 512`, 25 epochs, 3953 s on 16 threads.
Fixed val: **0.008111 | 0.073555** (net10d 0.008153 | 0.073733). SPRT 0133 [0, 10] against main with net10d:
**+10.4 ± 8.4 Elo, H1 in 2740 games** (LLR 2.953, a marginal pass). It ships as `nets/lemonate-1.nnue` (v3 header,
hidden 512, 803,888 bytes); the loader's output-row bound has room (worst half-row dot product 4.4e8 of 2.1e9).

**net11a2 (2026-12-15).** `nets/net11a2.json`: net 10e's architecture and recipe trained on more data: net 9's 120.94M
older positions plus 70.07M "v2" positions (`--nodes 20000 --soft-nodes 1700 --resign-score 1000`, from the E-core,
P-core and node1/node3 runs), 191.02M in all, 16 epochs (the same number of training samples as net 10e's 25 epochs).
Fixed val: **0.007696 | 0.073000** (net 10e 0.008111 | 0.073555). SPRT 0137 [0, 10] against main with net 10e:
**+57.7 ± 24.8 Elo, H1 in 328 games**. The data experiments behind it: 0135 (40M v2 against 40M older positions,
same net: +54.4) and 0136 (49.7M v2 alone against the 121M older: -65.5). It ships as `nets/lemonate-1.nnue`
(v3 header, hidden 512, 803,888 bytes); no code changes.

**net11b (2026-12-15).** `nets/net11b.json`: the same architecture and recipe on all the data banked that day: net 9's
120.94M older positions plus 177.57M v2 positions (the E-core, P-core and node1/node3 runs, labelled by net 9 or net
10e), 298.52M in all, 12 epochs (3.58B samples). Fixed val: **0.007557 | 0.072800** (net 11a2 0.007696 | 0.073000).
SPRT 0139 [0, 10] against main with net 11a2: **+30.1 ± 17.8 Elo, H1 in 590 games**. It ships as `nets/lemonate-1.nnue`
(v3 header, hidden 512, 803,888 bytes); no code changes. The Lichess evaluation database is not in this net; net 11c
adds a 10% share of it as the next A/B.

**net11c (2026-12-15).** `nets/net11c.json`: net 11b's data plus eight shards of the Lichess evaluation database
(`import-lichess-evals`, #272: 32.08M positions, Stockfish scores only, result byte 3), 330.6M positions, 12 epochs.
Fixed val: 0.007587 | 0.073247 (net 11b 0.007557 | 0.072800; the self-play labelled val file cannot reward score-only
data). SPRT 0141 [0, 5] against main with net 11b: **+29.0 ± 12.9 Elo, H1 in 1068 games**. It ships as
`nets/lemonate-1.nnue` (v3 header, hidden 512, 803,888 bytes); no code changes. The external A/B of 0143 (second acceptance criterion):
net 11c is **+13.7 ± 25.5 Elo** above net 11b against Stockfish 2700, 1000 games each: positive, interval including zero.

**net11d (2026-12-16).** `nets/net11d.json`: net 11c's recipe on 413.1M positions: the older 120.9M, 177.6M v2 positions of
net 11b's sets, 46.5M newer v2 positions labelled by net 11b, and 17 Lichess shards (68.2M, 16.5%), 10 epochs. Fixed val:
0.007652 | 0.073524 (net 11c 0.007587 | 0.073247). SPRT 0144 [0, 5] against main with net 11c: **+13.9 ± 8.6 Elo, H1 in 2180
games**. It ships as `nets/lemonate-1.nnue` (v3 header, hidden 512, 803,888 bytes); no code changes.
The external A/B of 0145 (2000 games each against Stockfish 2700, two runs): net 11d is **+12.1 ± 17.9 Elo** above net 11c, positive,
interval including zero.

## Lichess evaluation data (2026-12-15)

Toby approved (2026-12-15) training partly on Stockfish-scored positions from the Lichess evaluation database
(<https://database.lichess.org/#evals>, CC0, `lichess_db_eval.jsonl.zst`). The plan: mix about 10% into the next net
(net11b) and keep it only if it wins an SPRT. `src/bin/import-lichess-evals.rs` converts the database to the 32-byte
records:

```bash
cargo build --release --bin import-lichess-evals
zstdcat lichess_db_eval.jsonl.zst | nice -n 19 target/release/import-lichess-evals --out DIR [--shards 64] \
    [--cp-scale 0.94] [--max-score 4000] [--mate-score N] [--limit N]
```

- **Which evaluation:** per position the deepest one (most `depth`, then most `knodes`) and its first line.
- **Filters, as datagen's:** the side to move in check, a best move that captures or promotes, and a mate score are
  dropped (`--mate-score N` keeps mates at +-N instead), and so are dead drawn material (the engine scores it 0
  without asking the net), a FEN the engine refuses and hand-made positions with more than 32 pieces.
- **Score scale:** the database's centipawns are White-relative Stockfish units; the record's score is side-to-move
  relative `round(cp * 0.94)`, clamped to +-4000. Lichess's own win model is `sigmoid(cp / 271.6)` (its "winning
  chances"); a least-squares fit of `result ~ sigmoid(score / K)` on 268k positions of net 11a2's data
  (`mix-v2p`, `mix-v2e`) gives K = 255 (K from 220 to 310 in steps of 10: the loss is flat between 250 and 260), and
  255 / 271.6 = 0.94 puts both on the same expected score.
- **Dedupe:** a board already written is dropped (`ChessBoard::board_key`, the trainer's `--dedupe` key: castling
  rights, en passant and a colour mirror do not make a board different).
- **No game result:** the record's `result` byte is 3, `RESULT_NONE` (bulletformat only uses 0-2). The trainer's
  target for such a record is the score alone, `sigmoid(score / 400)`, whatever `--wdl` is, and `val_result` (the
  result-only validation loss) averages over the positions that have a result. Records with a result are unchanged,
  so a default run on datagen data is bit-identical (`tests/nnue_trainer.rs` hashes). The other option, a
  pseudo-result drawn from the eval through the trainer's sigmoid, would only add noise to the same target.
- **Shards:** the record goes to `shard-NNNN.bin` by `board_key % shards`, so every shard is a uniform random subset
  whatever order the database is in, and a share of the data is a number of shards. Within a shard records are
  grouped into pseudo-games of 128 (the `extra` bytes), which keeps the trainer's validation split cheap; the
  positions are unrelated, so any grouping keeps training and validation apart. `manifest.txt` lists the settings,
  the drops per reason and the positions per shard.
- **Tests:** unit tests in the binary (JSON, deepest eval, FEN round trip, score mapping, mates, filters, dedupe,
  shards); `tests/import_lichess_evals.rs` converts lines end to end and trains on them mixed with
  `tests/data/trainer-tiny`, in memory and with `--stream`; the trainer's
  `records_without_a_result_use_the_score_alone` checks the target and the validation losses.

**The full database (2026-12-15).** `lichess_db_eval.jsonl.zst` as downloaded on 2026-12-15 (22,553,228,074 bytes,
sha256 `55d6c50ce86a6a45bb65e1938763fbb0270bd9b099c46872f6522a521078233a`): 418,731,891 positions in, **256,612,072
written** (61.3%), 64 shards of 4.01M each (8.2 GB). Dropped: 91.66M best move a capture or promotion, 35.64M in
check, 32.78M mate scores, 1.98M boards already written, 64,480 with more than 32 pieces, 941 FENs the engine refuses.
Buckets 0-7 (2-5 ... 30+ pieces): 2.1, 6.9, 9.6, 11.9, 14.6, 18.9, 21.2, 14.8%. On bawn in
`~/data/lemonate-nnue/lichess-evals/` (`data/` with `manifest.txt` and `SHA256SUMS`, `SOURCE.txt`, the raw file in
`raw/`). The conversion took about 55 minutes on one core; most of the wall time went to sharing the CPUs with datagen.
A 10% share of a 200M-position mix is about 5 shards.

## Stockfish binpack data (2026-12-17)

Stockfish's NNUE training data is public: the `.binpack` files of
<https://huggingface.co/datasets/official-stockfish/master-binpacks> (12 files, 287 GB, Stockfish self-play at 5000 nodes
and Leela-derived sets) and of `master-smallnet-binpacks`. `src/bin/import-binpack.rs` converts them to the same 32-byte
records as the other importers; the decoder is `src/nnue/binpack.rs` (std only, MIT, no code of Stockfish or of the GPL-3
`sfbinpack` crate):

```bash
cargo build --release --bin import-binpack
target/release/import-binpack --fit-scale FILE.binpack                       # the score factor and the size of the file, no output
nice -n 19 target/release/import-binpack --out DIR [--shards 64] [--cp-scale auto|F] [--target-k 255] \
    [--max-score 4000] [--sample-rate R | --target-positions N] [--seed 1] [--limit N] [--dedupe] [--score-only] \
    [--fit-blocks 64] [--progress-secs 30] FILE.binpack...
```

- **Format.** A binpack is a list of 1 MB blocks of chains, a chain being one run of a game (a stem position, then the
  moves after it, each with a score; a game result per chain). The decoder was written from Stockfish's `docs/binpack.md`
  (<https://github.com/official-stockfish/Stockfish/blob/tools/docs/binpack.md>) and chess_pos_db's
  `docs/bcgn/variable_length.md` (how a move is packed into the fewest bits: the index of the piece among its side's pieces,
  then of its destination). The 24-byte packed position, the 2-byte move and the score code are only linked from the first
  document, so they were worked out from the data and are checked on it: on `test77-jan2022-2tb7p.high-simple-eval-1k.min-v2.binpack`
  (62,742,754 bytes, sha256 `71401e20bac4113353c7ee983b74ae30877af529cdc48dd59669912f9530ecdd`) all 18,271,788 entries decode,
  every one of their moves is legal in `Board::generate_legal_moves` (including 10,854 castlings, 3,711 en passant captures and
  173,249 promotions), and every chain ends on the byte where the next one starts, 1 MB block after block. Two points differ
  from `docs/binpack.md`: the score code holds `current + previous` (the document says `-previous - current`, which gives scores
  that stop agreeing with Stockfish within a few plies), in 16-bit arithmetic (the marker `VALUE_NONE`, 32002, is a sum that
  wraps). Moves are the same pseudo-legal piece and destination indices in check as anywhere else. One more rule
  came from the 5000-node file (the smallnet file has no such case): **the en passant square is a destination only if
  the capture is legal for at least one pawn**. A pawn pinned to its king (or a king in check that the capture does not
  resolve) does not count; a decoder that offers the square whenever a pawn attacks it reads one bit too many at that
  move and loses the rest of the chain. It happens about once in 20 million entries, and the first case is in block 113.
- **Filters** (the Lichess importer's): `VALUE_NONE` (the generators write it for positions they do not want trained on,
  among them most of those in check), the side to move in check, dead drawn material, a best move that captures
  (en passant included) or promotes, and mate scores (`|score| >= 31000`). Records keep the **game result** (loss 0, draw 1,
  win 2, side to move relative; `--score-only` writes result 3 instead), so the trainer's WDL share works. `--dedupe` drops a
  board already written (16 bytes of memory per kept board, off by default: the trainer has `--dedupe` too).
- **Score scale.** Lemonate's scores follow `result ~ sigmoid(score / K)` with K = 255 (see "Lichess evaluation data"; the
  Stockfish centipawns of the Lichess database and of `relabel-stockfish` are multiplied by 0.94 for that). The units of a
  binpack differ by file, so the factor is fitted: `--cp-scale auto` (the default) reads 64 blocks spread evenly over the file,
  keeps what passes the filters, fits K of `result ~ sigmoid(score / K)` by least squares and uses `255 / K`; the fit is in
  the manifest. A factor outside 0.1 to 5 is refused (pass `--cp-scale` to use it anyway). On the smallnet file above:
  K = 229.4 on 14.5M positions of 60 blocks (mean squared error 0.0028; 20 blocks give 229.1), factor **1.112**. Its scores
  are about twice Stockfish 15.1's centipawns (for example -739 against -368, +469 against +234, +301 against +162),
  and most of them are large (this set is the "high simple eval" one: 90% clamp at +-4000). The 5000-node file will have its own K: run
  `--fit-scale` on it before converting, and read the fit line.
- **Sampling.** `--sample-rate R` keeps an entry with probability R, decided by a hash of (`--seed`, input number, entry
  number): repeatable, and a uniform sample of the whole file rather than its start. `--target-positions N` chooses R for
  about N written positions from the size of the file and the share that passes the filters (measured on the blocks of
  the fit; 3,000,000 asked of the smallnet file gave 2,998,726). `--limit N` stops after N written positions and says
  in the manifest how much of the input it had read, because a sample cut short covers only the start. The records
  go to `shard-NNNN.bin` by board hash as in the Lichess import, in pseudo-games of 128 records (the output of that run: 64 shards, 464,523,168 bytes, 14,516,349 records).
- **Check on real data** (2026-12-17, the smallnet file, one E-core at nice 19): 18,271,788 entries in 5.8 s, **3.1M
  entries/s, 2.5M positions/s** (8.4 s on a busier minute; the decoder alone does 8.1M entries/s, and with
  `--target-positions` taking a fifth of the entries the importer did 4.4M entries/s); 14,516,349
  written (79.4%); dropped: 2,417,115 `VALUE_NONE`, 1,107,830 in check, 230,494 capture or promotion as the best move, 0 mate
  scores, 0 dead draws, 13,006,177 scores clamped to +-4000; results (loss draw win) 6.81M / 0.40M / 7.31M. 1,603 positions spread evenly over the file
  (not in check, quiet best move) went through Stockfish 15.1 at depth 12: it accepted all of them, and the stored score has
  the sign of its score in 1,544 of 1,544 cases where it is at least 150 centipawns away from zero (the first, the
  second to twelfth and the later entries of a chain alike, which is how the sign of the score code was found), and
  the sign of the game result in 1,552 of 1,556 decisive games. The stored move is Stockfish's own choice in 29%: the
  moves are those of the games, not a search.
- **The 5000-node file** (`data_pv-2_diff-100_nodes-5000.binpack`, 31,580,023,731 bytes, 30,176 blocks; 2026-12-17).
  The whole file decodes: **10,284,450,101 entries in 362,068,635 chains**, the blocks ending exactly on the file's last
  byte, in 562 s on four E-cores at nice 19. Every one of the 10.28 billion moves is legal (`Pos::is_legal`: no move leaves
  its king attacked, castlings included), and lemonate's own move generator agrees on every 997th entry (10,300,382
  entries, no illegal move). Counts of what the importer's filters would do: 0 `VALUE_NONE`, 0 mate scores, 997,946,522 in
  check, 7,277 dead draws, 1,655,099,002 best moves that capture or promote, **7,631,397,300 kept (74.2%)**; 18,944,386
  castlings, 6,420,139 en passant captures, 40,565,474 promotions. `--fit-scale` (64 blocks, 2.6 s): K = 304.0 on 16.6M
  positions (mean squared error 0.034), factor **0.8389**, and it sizes the file at 10.50 billion entries with 74.3% kept
  (2% over, 0.1 points off). The importer end to end, one E-core: `--target-positions 3000000` read all 10.28 billion
  entries in 1,393 s (7.4M entries/s) and wrote 2,933,015 positions (loss/draw/win 0.77M / 1.39M / 0.77M; 18,234 scores
  clamped to +-4000). After the factor the mean absolute score is 564 and 20% of the positions are beyond 1000 (the smallnet file's 90% clamp).
- **Taking a share of a large file.** About 600M positions of the 5000-node set:

  ```bash
  target/release/import-binpack --fit-scale ~/data/lemonate-nnue/sf-binpack/raw/data_pv-2_diff-100_nodes-5000.binpack
  nice -n 19 taskset -c 16-19 target/release/import-binpack --out ~/data/lemonate-nnue/sf-binpack/data-pv2-5000 \
      --target-positions 600000000 --seed 1 --progress-secs 60 \
      ~/data/lemonate-nnue/sf-binpack/raw/data_pv-2_diff-100_nodes-5000.binpack
  ```

  The conversion reads the whole file once, at about 7M entries per second per core when it samples (25 minutes for the
  10.28 billion entries of this file) and 2 to 3M when it keeps most of them (an hour or so). Skip `dfrc_n5000.binpack` (Chess960 starts; lemonate plays standard chess; the decoder has not been
  run on it).
- **Tests.** `src/nnue/binpack.rs` (a writer in the tests: random legal games from five starts, with castling, en passant
  and promotions favoured, round-trip through the format and compared with the board's own records; corrupted bytes give
  an error, never a panic), `tests/binpack_fixture.rs` (93 whole chains of the smallnet file, `tests/data/binpack-slice`:
  every move legal, ends on its last byte, the known first chain), `tests/import_binpack.rs` (the importer on that
  slice: the shards equal an independent reading by the board's FEN parser and `ChessBoard::from_board`, with
  sampling, limit, target, dedupe, score-only, standard input, the fit and its refusals), and unit tests in the binary.

**Licence and notice.** The binpack files of `official-stockfish/master-binpacks` are licensed under the Open Database
License 1.0 (ODbL, <https://opendatacommons.org/licenses/odbl/1-0/>). Training privately needs nothing. A net trained on
them is a Produced Work (ODbL 4.3) and may be published under any licence (Stockfish's nets are CC0), with this notice
(4.3 b) in the release notes and next to the net:

> This net was trained on positions from the Stockfish project's training data
> (<https://huggingface.co/datasets/official-stockfish/master-binpacks>), made available under the Open Database License
> (ODbL) 1.0, <https://opendatacommons.org/licenses/odbl/1-0/>. Converter and recipe: `src/bin/import-binpack.rs` and the
> "Stockfish binpack data" section of `research/nnue/README.md` in <https://github.com/Toby-Faucher/lemonate>.

The converted shards are a Derivative Database (4.4); publishing the converter and the recipe (which files, `--seed`,
`--target-positions`, the filters above, all in `manifest.txt`) offers "the method of making the alterations" (4.6 b), so
the shards need not be hosted. This is a reading of the licence text, not legal advice. The small-net Leela-derived sets
are untagged on Hugging Face and derive from Leela data (ODbL); treat them the same way. The slice in
`tests/data/binpack-slice` is 10 KB of that data, under the same notice.

## Lichess multi-PV audit and matched mixes (2026-12-15)

**Alternative-move labels.** `audit_lichess_multipv.py` reads the first N JSON lines of the Lichess evaluation database
(`zstdcat raw/lichess_db_eval.jsonl.zst | head -n 100000 | python3 research/nnue/audit_lichess_multipv.py 100000`) and
counts, before any legality, quietness or leakage filter: positions whose deepest evaluation has two or more lines
(43,536 of 100,000), positions with an evaluation holding two distinct first moves with centipawn lines of at least two
plies (64,296), of these with a gap of 20-150 cp between the first two (19,731), at depth 18 or more (18,190) and at
depth 30 or more (5,575). The first 100,000 lines are not a random sample (the file's order is not shuffled), so the
fractions are a feasibility check, not an estimate for the 418.7M positions. The full result is in
`lichess-evals/audit-multipv-100k.json` on bawn.

**Matched mixes.** `mix_manifest.py` builds a training mix with a chosen Lichess share at a fixed total number of rows:
all the v2 rows of the recipe, the first N Lichess shards, and older chunk files (a seeded shuffle within each older
source, whole files so no game is split) for the rest. `net11c.json` with 16 shards gives 330,644,393 rows with a
19.40% Lichess share (88.9M older rows kept), with 24 shards 330,632,837 rows and 29.11% (56.8M older rows kept);
the net 11c mix is the 9.70% one. Manifests with the sha256 of the kept file list are written next to the symlink
directories (`mixm-m19`, `mixm-m29` on bawn).


**Lichess share study (2026-12-16).** Three arms at a fixed total of about 330.6M training positions, the same recipe
(v3, `HIDDEN` = 512, 12 epochs): net 11c 9.7% Lichess, m19 19.4%, m29 29.1% (older rows are what makes room). Self-play
SPRTs [0, 5] on bawn against net 11c (experiments 0141, 0146, 0147): net 11c was +29.0 ± 12.9 over the no-Lichess net 11b;
m19 +12.6 ± 8.1 and m29 +11.3 ± 7.5 over net 11c. The head-to-head m29 against m19 was cancelled at 42 games (no
result); the two arms differ by about 1 Elo. Fixed 1M val file (self-play labelled): 0.007587, 0.007713, 0.007944 for
9.7, 19.4, 29.1% (val_result 0.073247, 0.073696, 0.074344): it rises with the share, because that file cannot reward
score-only data. External A/B of m19 against net 11c against Stockfish 2700, 2000 games each (experiment 0149): -0.9 ±
17.9 Elo, so the doubling gave nothing measurable externally. Reading: more Lichess helps in self-play up to about 19%
and is flat to 29%; the external check shows no gain from going from 9.7% to 19.4%. Net 11d's 16.5% sits inside the flat
region.

## Stockfish relabelling of our own positions (2026-12-16)

`relabel-stockfish` (src/bin/relabel-stockfish.rs) rescores positions lemonate searched with Stockfish 15.1 at a fixed node
count and writes them as score-only records (result byte 3, like the Lichess import): the labels come from an engine that
is not lemonate, on exactly the positions lemonate plays. The 32-byte record is side-to-move relative and carries no
castling rights, en passant square or move counters, so Stockfish gets the board as White to move with none of them.
Dropped, as in the Lichess import: side to move in check, dead drawn material, Stockfish's best move a capture or
promotion, mate scores. Score = round(cp x 0.94), clamped to +-4000. Input chunk files are sampled at `--rate` with a
seeded hash and visited in a seeded random order (`--shuffle`), so a run that is stopped early is a uniform sample; each
input file becomes `PARENT__NAME.bin` in the output directory (written as `.tmp`, renamed), so a run resumes.

Measured 2026-12-16 at 5000 nodes, four E-core threads at nice 19 with the P-cores training: 404 labelled positions/s
(about 100 per thread); 96% of the sampled positions survive (tactical 4.3%, mate 0.1%, none in check). On 10,163 sampled
positions Stockfish's score correlates 0.95 with the score lemonate's own net-11b-labelled data holds (standard
deviation 239 against 416 after the 0.94 factor).

**Net 12: the relabelled share in training (2026-12-16).** Net 12 is net 11e's data (older 120.9M, all v2 data banked at
11:56, 18 Lichess shards = 72.2M) with 50,715,481 v2 positions relabelled by Stockfish 15.1 at 5000 nodes
(`relabel-stockfish`, 35% sample of the v2 chunk files in a seeded random order, E-cores, the 20 local CPUs and the
Proxmox slice, about 3400 positions/s together). The relabelled rows replace their originals:
`build_mixr.py` (numpy) writes the v2 chunk files without the rows whose 24 board bytes are in a relabelled output
(52,670,953 rows removed: a board repeated in one file loses every copy but one relabelled copy comes back), so the
relabelled boards are seen once, with Stockfish's score (result byte 3, no WDL share); 469,752,096 positions, 10
epochs, recipe `nets/net12.json`. Self-play SPRT [0,5] vs net 11d (experiment 0151): +25.0 ± 11.8, H1 in 1154 games;
external A/B against Stockfish 2700 (experiment 0152): +30.4 ± 17.9 (2000 games each, two seeds). Net 11e (the same
data without the relabelling, 17% more positions than net 11d) was +4.4 ± 7.6 (experiment 0150, inconclusive). On the
1M val file (self-play labels) net 12 scores 0.007786 | 0.074425 against 0.007652 | 0.073524 for net 11d.

## Cheap trainer experiments: WDL 0.4, smooth LR decay, deeper labels (2026-12-17)

Three one-flag changes to a net recipe, each off by default (a default run stays bit-identical; `tests/nnue_trainer.rs`
pins it):

- **WDL share 0.4**: `--wdl 0.4` (the flag already existed; the default is 0.25). Score-only records (result 3, Lichess
  and Stockfish relabels) ignore it, so it only acts on the self-play part of the mix.
- **Smooth learning-rate decay**: `--lr-schedule cosine` or `linear`. The rate falls from `--lr` to 0 over the whole run,
  updated every batch from the share of the run's samples already trained on, instead of the default `step` schedule
  (x0.3 at 50%, 75% and 90% of the epochs). The epoch log keeps `lr` (the rate at the epoch's start) and adds
  ` lr_end` at the end of the line (the rate after the epoch's last batch); the last epoch ends at 0.000000.
- **Deeper labels on a sample**: `relabel-stockfish` takes any UCI engine, so lemonate itself relabels a sample at a
  higher depth. `--depth N` searches to a depth instead of `--nodes`; `--keep-result` keeps each record's game result (the
  default makes score-only records); `--orig-out DIR` also writes the unchanged records of exactly the positions that were
  labelled, so the two arms train on the same positions. Use `--cp-scale 1`, lemonate's scores are already in its own
  units (the 0.94 is Stockfish's):

  ```text
  relabel-stockfish --stockfish target/release/lemonate --depth 12 --cp-scale 1 --keep-result \
      --rate 0.01 --seed 1 --shuffle --threads 4 --orig-out $SAMPLE/orig --out $SAMPLE/deep  DATA_DIR...
  nnue-trainer --data $SAMPLE/orig --out a.nnue ... --val FIXED_VAL.bin     # same flags for both arms,
  nnue-trainer --data $SAMPLE/deep --out b.nnue ... --val FIXED_VAL.bin     # compare val_result and val on one file
  ```

  The tool drops in-check, dead-drawn, mate and (unless `--keep-tactical`) capture/promotion-best-move positions, in both
  output directories alike. `--limit` stops at a file boundary, so size the sample with `--rate`.

**Net 13: more relabelled positions (2026-12-17).** Net 12's recipe and mix with 79,917,509 Stockfish-relabelled positions
(the relabel pool at 01:05, a 35% sample of the v2 positions) instead of 50,715,481: the same `build_mixr.py` replacement of
the original rows (82,994,752 removed), 468,630,325 positions, 10 epochs, recipe `nets/net13.json`. Self-play SPRT [0,10]
(beta 0.2) against main with net 12 and #289, #301, #209 (experiment 0153): +16.3 ± 12.3, H1 in 1068 games; external A/B
against Stockfish 2700 (experiment 0154): +15.1 ± 17.9 (2000 games each, two seeds). On the 1M val file (self-play
labels) it scores 0.008005 | 0.075177 (net 12 0.007786 | 0.074425). The relabelled share went from 10.8% to 17.1%; the
gain per 10M positions fell from about +5 (net 12: +25.0 for 50.7M) to about +5.6 (net 13: +16.3 for 29.2M more), so the pool
is not saturated; `relabel-stockfish --rate-from` (#303) extends it by a disjoint band.

**Growing net 13 from 512 to 640 hidden neurons (2026-12-17, the trainer's `--grow`).** A wider net that starts as an
exact copy of net 13's function (Net2Net, Chen, Goodfellow and Shlens 2015, arXiv:1511.05641), so a short continuation
measures what 128 more neurons learn apart from the speed they cost. The width is still one constant per build:
`--features hidden-640` makes `HIDDEN` 640 for engine and trainer alike (640 = 5 x 128 passes the kernels' 16-lane x
8-register tile; the shipped 512 net loads zero-padded). `nnue-trainer --init net13.f32 --grow` reads the file's width,
copies its 512 neurons and adds 128 clones of every fourth column: the same quantised input weights and bias (the
floats jittered inside the quantisation cell), and each of the column's 16 output weights split between column and
clone in whole steps of 1/64 that sum to the old integer (shares drawn from [1/4, 3/4], so Adam does not train the pair
in lockstep; a plain halving does, `grown_clones_train_apart`). The loader's guards are unchanged by construction: the
accumulator range is the column's, and a half-row's sum of |w| (the i32 bound of the fused output) stays the same because
the two parts share the whole's sign. `--init FILE --epochs 0` writes the starting net without training.

Checked on net 13 (bawn room, 2026-12-17): `--init net13.f32 --epochs 0` at 512 writes back the shipped net byte for byte;
the grown net (1,004,848 bytes) evaluates 10,578 positions (`bench/sts/sts.epd` and `bench/suite.epd` plus 6-ply random
walks, `examples/nnue_compare.rs`) **bit-identically** to net 13 (eval hash `2499fc575303c059` in the 512 and the 640
build), and `bench 12` gives **990,366 nodes** for net 13 at 512, net 13 padded at 640 and the grown net at 640. A 2-epoch
smoke run on `tests/data/trainer-tiny` trains, loads and searches (836,865 nodes). Not yet trained for real or played.

Night run (one width per binary; the H512 control arm is the same command with the 512 trainer and no `--grow`):

```text
cargo build --release --features hidden-640 --bin nnue-trainer   # on trainer/grow-width, then copy to
                                                                 # $D/bin/nnue-trainer-h640-<sha>
taskset -c 0-15 nice -n 5 $D/bin/nnue-trainer-h640-<sha> <net13's 23 --data dirs, bin/net13.sh> \
    --init $D/nets/net13.f32 --grow --arch v3 --epochs 4 --lr 0.0003 --threads 16 --out $D/nets/net14w.nnue
```

**Dense head, v4 nets (2026-12-18, branch `nnue/dense-head`).** Stockfish-style head after the accumulator, as a new
net version so v1-v3 nets load and play exactly as before (net 13: `bench 12` 990,366 nodes in both builds;
`--epochs 0 --init net13.f32` still writes the shipped file byte for byte; default v2 and v3 trainer runs give
byte-identical `.nnue` and `.f32` to the trainer on main). A v4 net has the v3 inputs (mirrored, 1, 2 or 4 king
buckets), the same `512 x 2` i16 accumulators, then per output bucket instead of one SCReLU dot product:

```text
x  = for each side (side to move first): clamp(a[i], 0, 1) * clamp(a[i + 256], 0, 1), i < 256   -> 512 u8 (x127)
h1 = clamp(W1 x + b1, 0, 1)    16 neurons    int8 weights (x64), int32 sums and bias (x127*64)
h2 = clamp(W2 h1 + b2, 0, 1)   32 neurons    int8, int32
out = w3 . h2 + b3             cp = out * 400 / (127 * 64)
```

Activations round to nearest (`(a*b + 256) >> 9` via `vpmulhrsw`, `(z + 32) >> 6`); every sum is exact in i32 (the
loader bounds the head biases at 2^24). Kernels (`src/nnue/simd.rs`): pairwise products (AVX2), L1 (`vpmaddubsw` +
`vpmaddwd`, or `vpdpbusd` with AVX-VNNI), L2 (`vpmaddwd` on weights paired at load), each with a portable version; all
are bit-identical to the portable ones and to an i64 reference of the formulas above (tests). The file: the v3 header
with version 4 and L1 = 16, L2 = 32 in bytes 20-23, the i16 feature weights and bias, then per bucket W1, b1, W2, b2, w3,
b3 (i8 weights, i32 biases); 858,944 bytes at K = 1.

Trainer: `--arch v4 [--king-buckets N]` (f32 forward and backward for the head, gradient checked against finite
differences in every block), `--init-ft NET.f32` (feature transformer from a v3 net, head random), and
`--init NET.f32 --epochs 0 --quant-report FILE.epd` (float net against the engine reading its quantised file). The
head draws one init (uniform +-1/sqrt(fan in), zero biases) copied into all 8 buckets.

Checked in a bawn room: engine against the trainer's float forward on 1,512 positions (`bench/sts/sts.epd`,
`bench/suite.epd`) with a random net built to keep the clipped ReLUs active, mean |eval| 593 / 418 cp at K = 1 / 4:
mean |diff| 17.6 / 32.5 cp, max 84.5 / 80.3; against the float net on the quantised weights (what is left is the
activations' rounding) mean 3.2 / 3.5, max 18.3. Most of the first figure is one offset per net, from L1 weights of
+-0.15 rounded to steps of 1/64. For scale, net 13 itself is 6.4 cp mean, 29.1 max from its float net on STS. A
trained v4 net's figure is the `--quant-report` line; QAT (backlog, after the head) is the fix if it is large.
Speed, E-core 17 with SPRTs running (load 15-20, so noisy): `bench 12` with a v4 net (net 13's feature transformer
and a random head, 399,929 nodes, a different tree) against net 13, 8 interleaved runs: median -10%, mean -12% nps
(per run +1% to -33%); the head alone costs about 370-460 ns per evaluation against 80-140 for net 13's output layer
(same core). The trainer runs a v4 net at about 0.7-0.8 of the v3 speed (4 threads). Smoke run: 2 epochs on
`tests/data/trainer-tiny` train, the net loads, searches and re-exports byte for byte.

Default builds kept net 13 until net 14h (below). Night run (net 13's data and recipe, `--arch v4`, from scratch; about 2.5 h at net 13's
1.9 h x 1/0.75):

```text
git checkout nnue/dense-head && cargo build --release --bin nnue-trainer
cp target/release/nnue-trainer $D/bin/nnue-trainer-v4-<sha>
taskset -c 0-15 nice -n 5 $D/bin/nnue-trainer-v4-<sha> <net13's 23 --data dirs, bin/net13.sh> \
    --out $D/nets/net14h.nnue --epochs 10 --arch v4 --threads 16 > $D/nets/net14h.log 2>&1
$D/bin/nnue-trainer-v4-<sha> --init $D/nets/net14h.f32 --arch v4 --epochs 0 --out /tmp/check.nnue \
    --quant-report bench/sts/sts.epd
```

From scratch rather than `--init-ft net13.f32`: net 13's neurons were trained to be useful one at a time under
SCReLU, and the pairwise product multiplies neuron i with i + 256, an arbitrary pairing, so its features are not the
ones a product wants; a from-scratch run also measures the architecture alone, and 10 epochs fit a night. If there is
room, `--init-ft $D/nets/net13.f32` with the same flags is the second arm. Compare both on the fixed
`val-seed9999-1M.bin` (`--val`), then embed (`nets/lemonate-1.nnue`) and SPRT against main.

**Net 14h ships: the dense head as the default (2026-12-18, exp 0314).** `nets/net14h.json`: net 13's data (468,630,325
positions) and recipe, 10 epochs from scratch, with `--arch v4`, trained in 3678 s on 16 threads (trainer `029be1f`).
`nets/lemonate-1.nnue` is now this v4 net (858,944 bytes). It was gated externally, not by self-play: 4 seeds of 1000
games per side against Stockfish 15.1 at `UCI_Elo` 2700 (`bench/ext_ab.py`, seeds 20261228-31): **+5.0 ± 12.6 Elo**
per game, +5.1 ± 10.6 by 1999 opening blocks; per seed +16.3, +1.0, +1.7, +1.0 (each ±25). Seed 1 carried most of the
early gain: seeds 2-4 alone pool to about +1.3 ± 14.5, so the honest reading is "probably slightly positive, not
proven" (the interval includes zero). It ships anyway because it is the only net since net 13 with a positive pooled
external A/B, and v4 is the base for the next dense-head nets. Speed
(E-cores, `bench.py check`): CPU time per node +14.9% and +17.1%, time to depth +9.5..+12.1%, `bench 12` 933,480
nodes against 975,004 (a different tree). The A/B is at equal time, so the speed cost is already inside the +5.0. The
`v4` loader and the v3 loader both stay, so older v3 nets still load. The data is net 13's, so no ODbL notice is added
(no Stockfish binpack positions). Records: `research/experiments/0314-external-ab-net13-net14h`.

**Net 14v768 ships: the v4 net at width 768 (2026-12-18, exp 0315).** `nets/net14v768.json`: net 14h's data and recipe
(net 13's 468,630,325 positions, 10 epochs, `--arch v4`, random init) with the feature transformer 768 wide instead of
512, 8990 s on 16 threads. `HIDDEN` is now 768 by default (`--features hidden-512` rebuilds the 512-wide engine and
trainer for net 14h and older nets, `hidden-640` stays; a v4 net must match the build's width exactly, v3 nets narrower
than the build still load zero-padded). Gated externally: 4 seeds of 1000 games per side against Stockfish 15.1 at
`UCI_Elo` 2700 (seeds 20270101-04) against main 6f28047 (net 14h): **+11.7 ± 12.6 Elo** per game, +11.7 ± 10.8 by 2000
opening blocks; per seed +15.0, +21.9, +7.7, +2.1 (each ±25). The seeds fall in order, as net 14h's did (+16.3, then
about +1): the first seeds of a run look better than its pool, so the honest reading is "positive, somewhere
between +1 and +24, probably +5 to +12". Speed (E-cores, `bench.py check` against net 14h): CPU time per node +13.0% and
+13.5%, time to depth +28%, `bench 12` 1,059,122 nodes against 933,480; with net 14h's cost over net 13 that is about
+30% per node over net 13, paid for inside the equal-time A/B. Records: `research/experiments/0315-external-ab-net14h-net14v768`.
The tests that compare the engine with the trainer's float net on random weights scale their tolerances with the
width (the rounding of random weights adds up over `H`).

**Net 14v768sf ships: Stockfish binpack data on the relabel scale (2026-12-18, exp 0332, 0333).** The binpack data had been
tried three times (netsfa: SF alone; netsfb: 30% share; netsf15: 1.5B positions, SF alone) and lost. Experiment 0332
found why: relabelling 26,019 binpack positions with `relabel-stockfish` (Stockfish 15.1, 5000 nodes, x0.94) showed the
binpack scores (cp-scale 0.8389) are about **3x** the relabel scores on the same boards, and nonlinearly (mean |score| 563
against 185; ratio 0.96 at |score| ~23, 0.47 at ~170, 0.34 at ~720, 0.27 at ~2800), so every earlier mix put two sources
on scales 3x apart. `research/nnue/sf_remap.py` maps the binpack scores onto the relabel scale (a monotone piecewise-linear
map through the bin means; mean absolute error against the real relabels 36 cp, 387 cp unmapped). Net 14v768sf is net
14v768's recipe (v4, width 768, 10 epochs, random init, 11,770 s on 16 threads) on net 13's data plus shards 0000-0015 of
the 5000-node binpack import remapped: 146,713,467 positions, 23.8% of 615,343,792 (`nets/net14v768sf.json`). External A/B
against main (net 14v768), 4 seeds x 1000 games per side: **+21.5 ± 12.6** per game, +21.5 ± 10.9 by 2000 opening blocks;
per seed +26.1, +13.3, +27.0, +19.6, all positive (0333). Same architecture, so the same speed. 48 of the 64 converted shards
and the other binpack files are unused, and the map was fitted on one shard's sample: a fit on more data, and more data, are
the next tests. The net is a Produced Work of ODbL data: `nets/NOTICE.md` is the required notice.

**King-bucket factoriser, `--factoriser` (2026-12-19, catalog C-31).** `nnue-trainer --arch v4 --king-buckets 4 --factoriser` adds a
shared block of 768 inputs to the king buckets' own (`InputArch::MirroredFactored`, trainer only): each piece activates its
bucket's input and the shared one, the buckets' inputs start at zero, and the net is written with the shared block summed into
every bucket, so the file is a plain v3/v4 net with 4 king buckets that today's engine loads at the same nps. Active inputs per
perspective double (up to 64), so the trainer is slower per position. Tests: the factorised forward equals the folded net's
(flat and dense, 400 boards), the written file equals the folded plain net's, the gradient check passes with the shared block,
the shared block is the only random start, and the flag's argument errors. It did not pay at full epochs
(exp 0352, -4.9 ± 11.3 Elo).

**Net 14v768sf2 ships: 32 binpack shards instead of 16 (2026-12-19, exp 0338).** Net 14v768sf's recipe with shards 0000-0031 of the
remapped 5000-node binpack import (`sfmap768` + `sfmap768b`, 293,441,616 positions, 38.5% of 762,071,941) instead of the first 16
(`nets/net14v768sf2.json`, 15,226 s on 16 threads, memory 41 of 46 GB). External A/B against main (net 14v768sf), 4 seeds x 1000
games per side: **+9.1 ± 12.5** per game, +9.1 ± 10.6 by 2000 opening blocks (about -1.5 to +19.7); per seed -1.4, +25.1, +9.1, +3.5.
Seed 1 read flat, the 2-seed pool +11.8: the 4-seed pool is the figure. Doubling the data gave less than half of what the first 16
shards gave (+21.5, exp 0333): diminishing returns; 32 more converted shards and the other binpack files are unused. Same
architecture, same speed. `nets/NOTICE.md` (ODbL) is unchanged in substance.

## GPU trainer (2026-12-28)

[`gpu/`](gpu/README.md) trains the v4 net with PyTorch on exported shards of the same data (`nnue-trainer --export-shards`), for
Kaggle's free GPUs. The CPU trainer still writes the net file, from the `.f32` the GPU trainer makes.

## Visited-position screen (2026-12-17)

`visited-screen` scores nets on positions from real games, labelled with Stockfish, and checks the score against measured Elo. It ranks our nine nets better than the fixed validation file but not clearly enough to gate SPRTs; method, numbers and verdict in [`visited-screen.md`](visited-screen.md).
