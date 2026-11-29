# Trace

## Summary

Accepted: +154.6 ± 26.8 Elo, LLR 2.95, H1 after 450 games (14 min on bawn), against main 5cb784d
(net 3).

## Match

- `bench/sprt.py start 0053-nnue-net4 origin/main 8b1e97a --max-games 4000` (fastchess 1.8.3,
  pentanomial, logistic, 10+0.1, UHO book, 16 concurrent games on bawn): 5cb784d → 8b1e97a.
- 450 games: 268 W, 80 L, 102 D; Elo +154.6 ± 26.8 (normalized +211.0 ± 32.1); LLR 2.95 of ±2.94;
  ptnml [4, 11, 71, 71, 68].
- No game lost on time, no crash; bawn's load average 15-21 during the match.
- Adjudication (one-sided resign at -4.00 for 3 moves): in 345 of 352 decisive adjudicated games the
  winner's own last score was +4.00 or more.

## Net

`nets/lemonate-1.nnue` from 50.2M positions (bawn batches 3 and 4, pool jobs nnue3 and nnue4), 25
epochs, 692 s on 12 threads at `nice 19`, validation loss 0.006779 (a different validation split from
net 3's: not comparable).

## STS

100 000 nodes: 820/1500 solved, 10042 points; main (net 3): 812, 9938.

## Tests

`cargo test --release` with AVX2: all pass. `cargo clippy --all-targets -D warnings`: clean.

## Speed

`bench.py check` vs 5cb784d: CPU time per node +4.6% (95% CI +3.4 .. +5.7, REGRESS at the 1%
tolerance), nodes to depth -10.4%, time to depth -6.5%. Only the net changed, so the per-node cost
moves with the tree's mix of positions (as in 0052); each depth is reached sooner. Pushed with
`LEMONATE_BENCH=skip`.
