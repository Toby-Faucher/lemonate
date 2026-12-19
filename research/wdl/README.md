# `UCI_ShowWDL`: the win/draw/loss model

`UCI_ShowWDL` (default off) prints `wdl W D L` per mille after each score. The model is in
[`src/uci/wdl.rs`](../../src/uci/wdl.rs); the search never reads it, so `bench` nodes are unchanged.

## The model

For the side to move, with score `s` (the number after `score cp`) and material `m` (pawn 1, knight
and bishop 3, rook 5, queen 9, both sides together; 78 at the start; clamped to 17-78):

```text
win(s, m)  = 1 / (1 + exp((a(m) - s) / b(m)))
loss(s, m) = win(-s, m)
draw       = 1 - win - loss
x = m / 58;  a(m) = a2 x² + a1 x + a0;  b(m) = b2 x² + b1 x + b0
```

`a` is the score where winning is a coin flip, `b` how steeply the chance rises. Fitted constants:

```text
a = [142.7630, -379.7453, 341.6693]
b = [-167.3954, 357.7342, -3.4412]
```

## How it was fitted

`examples/wdl_fit.rs` replays the SPRT games kept in `research/experiments/*/games.pgn.xz`
(fastchess output, one `{+1.32/13 0.426s}` comment per move: the mover's score in pawns and the depth),
takes each scored move's position (material) and the game's result seen from the mover, and
minimises the log-loss of the three results with Adam. The data is the NNUE-era experiments 0051,
0052, 0053, 0056, 0058, 0061 and 0068: 11,528 games, 11,227 not lost on time, 1.14 million scored
positions; every fifth game is held out.

```sh
for f in research/experiments/00{51,52,53,56,58,61,68}-*/games.pgn.xz; do xz -dc $f; done |
    cargo run --release --example wdl_fit        # about 80 s
```

| Log loss per position | Fitted on | Held out |
|---|---|---|
| Score and material (this model) | 0.8142 | 0.8158 |
| Score only (`a`, `b` constant) | 0.9079 | 0.9145 |
| Overall win/draw/loss rates, no score | 1.0964 | |

Material matters: with the same score, fewer pieces means many more draws. The model's per mille
`W D L` for the side to move:

| Material | Score 0 | Score 50 | Score 150 | Score 400 |
|---|---|---|---|---|
| 78 | 375 250 375 | 444 245 311 | 586 211 203 | 855 88 57 |
| 60 | 368 264 368 | 432 260 308 | 564 229 207 | 831 105 64 |
| 40 | 289 422 289 | 355 415 230 | 504 356 140 | 824 142 34 |
| 24 | 142 716 142 | 202 701 97 | 375 582 43 | 839 156 5 |

On the held-out games, in each 100 cp band of scores from -400 to +600, the predicted win rate is
within 6 percentage points of the observed one (it over-predicts wins by 3-6 points between -200 and
+400) and the draw rate within 3 points, except below -400: there the model gives a draw 106 in
1000 against 16 observed (the data has few such positions, 3,299 and 1,093 in the two bands, and
the adjudication below makes them lose).

## What it does not cover

- **Short games.** All the games are 10+0.1 self-play from book openings that start around move 8, so
  they are decided more often than longer games, and there are few positions with material above
  70. Treat the draw rate in full-material positions as low.
- **Adjudication.** The matches adjudicate a win at 4.00 for three moves and a draw at 0.10 for eight
  moves after move 40 (`bench/sprt.py`). A game ended that way gives its adjudicated result to
  every earlier position, which makes scores near 400 look surer than they are and draws at move
  40+ more common than in played-out games.
- **One engine.** The score scale is Lemonate's own (the NNUE's centipawns, not normalised to a 50%
  point at 100 cp as some engines do), so the numbers say what Lemonate's scores meant against
  Lemonate. Refit with `wdl_fit` after a net change that moves the score scale.
- **Symmetry.** Loss is the win curve mirrored, which cannot represent a side that is more likely
  to lose than its opponent is to win at the same score (it fits the average).
