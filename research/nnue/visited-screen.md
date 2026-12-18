# Visited-position screen

A tool (`src/bin/visited-screen.rs`) that scores NNUE nets on positions lemonate's search reaches in real games, and
a first validation of it. **Verdict: not useful as a gate yet.** It ranks our nine nets better than the fixed
validation file does (the validation file ranks them backwards), but not clearly: the correlation with measured
Elo is +0.4..+0.5 against the file's -0.6..-0.8, the 5-95% band still includes 0, and it rates the two nets
trained on Stockfish's data far above what they played. Details below.

## Why

Test games are the bottleneck (15-45 games/min). The fixed 1M validation file (self-play labels,
`~/data/lemonate-nnue/val/val-seed9999-1M.bin`) mis-ranks nets: net 12 (Stockfish relabels) had a worse loss than
net 11d and played +25; net 14 had a worse loss and lost its SPRT; the net trained on Stockfish's data alone had a
much worse loss and played about like net 13. A screen that predicts the winner would let only promising nets
reach an SPRT.

## What the tool does

`visited-screen sample | score | correlate` (usage in the file header). Positions come from PGNs, labels from
Stockfish via the existing `relabel-stockfish`, nets are evaluated with `Network::evaluate` (the engine's quantised
net, not the trainer's float one). `score` also prints the trainer's `val` / `val_result` for any data file, so the
old validation file goes through the same code: on that file it reproduces the trainer's own `.val` numbers
within quantisation error (net 14: 0.008324 against 0.008297; the order of the six nets that have a `.val` file
is the same).

Metrics per net (the `_lo` / `_hi` suffix says which way is better):

| column | what |
|---|---|
| `val`, `val_result` | the trainer's loss against the blended target / the result alone (squared error of sigmoid(eval/400)) |
| `ll_result` | log-loss of sigmoid(eval/400) against the game result (draw = 0.5) |
| `ll_cal` | the same at the best single scale for that net on that data (removes "this net is less confident") |
| `mse_label`, `rho_label` | squared error of the win probability against the label's, and Spearman correlation of eval with the label |
| `dll_result`, `dll_se` | mean per-position difference of `ll_result` to the first net, and its standard error with positions of one game clustered |

## How to run it

Everything runs on bawn, light: pin to the E-cores (`taskset -c 16-19 nice -n 19`) while an SPRT plays.
Build with `--features hidden-640` so the same binary reads every net of width 640 or less (a narrower net
loads zero padded, exactly):

```bash
RUSTFLAGS="-C target-cpu=native -C target-feature=+bmi2,+popcnt" \
  cargo build --release --features hidden-640 --bin visited-screen --bin relabel-stockfish
```

1. **Sample** positions from games lemonate played (the external A/B runs, `~/data/lemonate-nnue/ext-ab-*/{base,cand}.pgn`;
   `xz -dc games.pgn.xz | visited-screen sample ... -` for a recorded experiment). 8 positions per game, chosen by a
   seeded hash, none in check, none before ply 4, no mate score, no board twice:

   ```bash
   visited-screen sample --out ext.bin --per-game 8 --seed 1 --min-ply 4 ~/data/lemonate-nnue/ext-ab-*/*.pgn
   ```

2. **Label** them with Stockfish. `relabel-stockfish` wants a directory of `chunk-*.bin` files and runs one Stockfish per
   file, so split the sample into 8 files (`split -b 512000 -d -a 2 --additional-suffix=.bin ext.bin p`, rename to `chunk-NN.bin`).
   Depth 10 on the four E-cores does about 130 positions/s, so 127k positions take 16 minutes:

   ```bash
   taskset -c 16-19 nice -n 19 relabel-stockfish --stockfish ~/.cache/lemonate-sprt/stockfish/bin/stockfish \
     --out lab --orig-out orig --depth 10 --threads 4 --cp-scale 1 --keep-result --hash 16 split/
   ```

   It drops positions in check, dead draws, mate scores and positions where Stockfish's best move is a capture or a
   promotion (a static evaluation is not meant to be right there; the trainer drops the same ones). `lab/` holds the
   Stockfish score and the game result, `orig/` the same positions with the score the engine printed in the game.

3. **Score** nets (the old validation file goes through the same command, so the numbers are comparable):

   ```bash
   taskset -c 16-19 nice -n 19 visited-screen score --threads 2 \
     --data lab/chunk-*.bin  NET.nnue ...
   ```

   One block per data file, one line per net, tab separated. `*_lo` columns are better when lower, `*_hi` when higher.
   The first net is the reference of `dll_result`/`dll_se`: the mean difference of its per-position result log-loss
   and the standard error of that difference with positions of one game clustered.

4. **Correlate** with measured Elo (`ELO.tsv` has `net`, `elo`, `sigma`):

   ```bash
   visited-screen correlate --elo ELO.tsv --scores val=val.tsv --scores sf=sf.tsv --baseline val.val
   ```

## Validation

**Positions.** 16,000 games from the eight external A/B runs (`ext-ab-{m19,net12,net13,net14w}-*`, lemonate against
Stockfish 15.1 at 2700, 10+0.1), 8 positions per game (seed 1, ply >= 4, none in check, no mate score, no board
twice): 127,406 positions. Labelled with Stockfish 15.1 at **depth 10, one thread per process on E-cores 16-19, 16
minutes** (about 140 positions/s); 102,032 kept (25,370 dropped because Stockfish's best move is a capture or
promotion, 4 mate scores). Results are the game results (adjudicated games count).

**Elo.** Measured against net 13 (net 11d and net 12 by adding the chain of SPRTs); from `~/data/lemonate-nnue/netexp-*.log`,
`ext-ab-*.log` and `control/status.md`:
net 12 vs 11d +25.0 +- 11.8 (self-play), +30.4 +- 17.9 (ext); net 13 vs 12 +16.3 +- 12.3 (self-play), +15.1 +- 15.1 (ext, two
runs); net 14 -13.5 +- 21.2 (0304, stopped at 310 games); net 14w +16.0 +- 12.2 (0302 self-play) but -10.9 +- 14.7 (ext vs
Stockfish 2700, two runs); net 14c -11.8 +- 20.0 (0303); netkb4 +1.5 +- 9.1 (0299); netsfa (SF data alone) +2.4 +- 7.8
(0305); netsfb (30% mix) -38.0 +- 30.4 (0306, stopped at 110 games). Errors add in quadrature along the chain.
The "best" column takes the external A/B where one was run (it is the less self-flattering measure; it
disagrees with self-play for net 14w by 27 Elo), else the SPRT.

| net | Elo vs net13 (ext where run, else SPRT) | Elo vs net13 (self-play SPRT) | val file `val` | visited `ll_cal` | visited `rho_label` | visited `mse_label` |
|---|---|---|---|---|---|---|
| net11d | -45.5 +- 23.4 | -41.3 +- 17.0 | 0.007668 | 0.585560 | 0.7722 | 0.013108 |
| net12 | -15.1 +- 15.1 | -16.3 +- 12.3 | 0.007816 | 0.584121 | 0.7767 | 0.011304 |
| net13 | 0 | 0 | 0.008029 | 0.583298 | 0.7794 | 0.010365 |
| net14 | -13.5 +- 21.2 | -13.5 +- 21.2 | 0.008324 | 0.580556 | 0.7859 | 0.009268 |
| net14w | -10.9 +- 14.7 | +16.0 +- 12.2 | 0.007979 | 0.581447 | 0.7839 | 0.010175 |
| net14c | -11.8 +- 20.0 | -11.8 +- 20.0 | 0.008014 | 0.582884 | 0.7807 | 0.010313 |
| netkb4 | +1.5 +- 9.1 | +1.5 +- 9.1 | 0.008060 | 0.579114 | 0.7882 | 0.009799 |
| netsfa | +2.4 +- 7.8 | +2.4 +- 7.8 | 0.010340 | 0.556923 | 0.8343 | 0.018131 |
| netsfb | -38.0 +- 30.4 | -38.0 +- 30.4 | 0.007877 | 0.571633 | 0.8060 | 0.011641 |

**Rank correlation with Elo** (Spearman; higher = metric agrees with strength; in brackets the 5-95% range when the Elo
of each net is redrawn from its error, 20,000 draws; "pairs" = share of net pairs more than 15 Elo apart that the
metric orders the same way as the Elo):

| metric | all 9 nets, "best" Elo | all 9, self-play Elo | 7 nets without the two SF-trained |
|---|---|---|---|
| old val file, `val` | -0.80 [-0.87, -0.10], pairs 11% of 19 | -0.63 [-0.73, -0.07], 22% of 23 | -0.61 [-0.89, +0.11] |
| old val file, `val_result` | -0.15 [-0.63, +0.23], 26% | -0.15 [-0.60, +0.20], 35% | |
| old val file, `ll_cal` | -0.40 [-0.63, +0.20], 32% | -0.15 [-0.40, +0.38], 43% | +0.07 |
| visited, `ll_cal` | +0.50 [-0.15, +0.65], 68% | +0.43 [-0.08, +0.62], 70% | +0.68 [-0.11, +0.79], 100% of 9 |
| visited, `rho_label` | +0.50 [-0.15, +0.65], 68% | +0.43 [-0.08, +0.62], 70% | +0.68 [-0.11, +0.79], 100% of 9 |
| visited, `mse_label` | +0.18 [-0.27, +0.62], 74% | +0.30 [-0.12, +0.70], 74% | +0.54 [-0.21, +0.82] |
| visited, `ll_result` (no calibration) | -0.02 [-0.55, +0.35], 32% | -0.10 [-0.58, +0.27], 39% | -0.21 |
| visited, `val` | -0.03 [-0.42, +0.47], 53% | +0.05 [-0.32, +0.52], 57% | +0.54 |

Splitting the 102k positions by game parity gave the same rank correlations on both halves (51,068 and 50,964
positions), so position sampling is not the noise source; the Elo errors are.

## Reading

1. The old validation file is anti-correlated with strength on these nine nets: the better the `val`, the worse
   the net played (-0.8). That is the failure the screen was meant to fix.
2. The visited-position screen has the right sign (+0.4..+0.5; +0.7 among the seven nets trained on lemonate's own
   games) and `ll_cal` / `rho_label` order 68-70% of the clearly separated pairs correctly against 11-22% for `val`.
   It is the metrics that are calibrated or rank-based that work; plain `ll_result` does not.
3. It is **not clearly better** and not a gate: the 5-95% band for the best metric still reaches -0.15 (nine
   nets, Elo errors of 8-30 against a spread of 40), the metrics were picked after seeing the table (no
   pre-registered metric), and above all the screen rates `netsfa` far above everything (`ll_cal` 0.557 against
   0.58) although it played like net 13, and `netsfb` second although it played -38. A net trained on Stockfish's
   data fits Stockfish labels and the results of games against Stockfish by construction, which is the label-source
   bias a screen with Stockfish labels cannot avoid. Among the lemonate-only nets the screen order is mostly the
   order of training date (11d < 12 < 13 < the rest); kb4 and net 14, which did not beat net 13, rank above it.
4. What would settle it: Elo errors under 5 for these nets (4000+ games each against the same base), more nets,
   a label source that is not the training source (deeper lemonate search, or a different engine), and a metric fixed
   before looking. A search-based screen (move regret with the candidate net inside the search) needs a runtime net
   option the engine does not have; it is not built here.

Not done: positions from the search itself (PV leaves, probe nodes); move-regret; labels deeper than depth 10 (Stockfish
at 20k nodes is what the relabel work uses). Nothing under `~/data` was written.

