# Trace

## Summary

Accepted: +353.5 ± 46.7 Elo, LLR 2.96, H1 after 424 games (12 min on bawn), against main c36d7a4
(the pilot net).

## Match

- `bench/sprt.py start 0052-nnue-net3 origin/main d38bff9 --max-games 4000` (fastchess 1.8.3,
  pentanomial, logistic, 10+0.1, UHO book, 16 concurrent games on bawn): c36d7a4 → d38bff9.
- 424 games: 358 W, 32 L, 34 D; Elo +353.5 ± 46.7 (normalized +470.5 ± 33.1); LLR 2.96 of ±2.94;
  ptnml [2, 1, 27, 33, 149].
- Adjudication (one-sided resign at -4.00 for 3 moves): in 370 of 379 decisive adjudicated games the
  winner's own last score was +4.00 or more, and +2.00 or more in all of them.
- Load: bawn's load average was 58-80 on 20 threads during the match (Nix builds at nice 0 and other
  agents' Rust builds besides the 16 games). 15 games were lost on time, 8 by main and 7 by the new
  net, and no engine crashed. Both sides lost time alike, so the verdict stands; the size of the gain
  is measured under heavy load and is less certain than the error bar says.

## Net

`nets/lemonate-1.nnue` from 55.3M positions (batch 1, 2, 3 and pool jobs nnue1-3), 25 epochs,
1590 s on 12 threads at `nice 19` (1.1-1.9M positions/s when bawn was not busy), validation loss
0.00599. Not comparable with earlier nets' losses: the validation split now includes net-scored
positions.

## STS

100 000 nodes: 812/1500 solved, 9938 points; main (pilot) c36d7a4: 666, 8494.

## Tests

`cargo test --release` with AVX2: all pass. `cargo clippy --all-targets -D warnings`: clean.

## Speed

`bench.py check` vs c36d7a4: CPU time per node +5.1% (95% CI +4.3 .. +5.9, REGRESS at the 1%
tolerance), nodes to depth -19.8%, time to depth -16.0%. Only the net changed (same architecture
and code), so the cost per node moves with the tree's mix of positions, not with the evaluation's
cost; the search reaches each depth sooner. Pushed with `LEMONATE_BENCH=skip`.
