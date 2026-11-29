# Trace

## Summary

Accepted: +42.6 ± 16.0 Elo, LLR 2.97, H1 after 976 games (28 min on bawn), against main 7396b9d
(net 5 plus the backlog's merged search changes).

## Match

- `bench/sprt.py start 0061-nnue-net6 origin/main 4d8b08f --max-games 4000` (fastchess 1.8.3,
  pentanomial, logistic, 10+0.1, UHO book, 16 concurrent games on bawn): 7396b9d → 4d8b08f.
- 976 games: 392 W, 273 L, 311 D; Elo +42.6 ± 16.0 (normalized +58.5 ± 21.8); LLR 2.97 of ±2.94;
  ptnml [20, 89, 193, 124, 62].
- No game lost on time, no crash; load average about 21.
- Adjudication (one-sided resign at -4.00 for 3 moves): in 631 of 669 decisive adjudicated games the
  winner's own last score was +4.00 or more.

## Net

`nets/lemonate-1.nnue` from 69.9M positions (bawn batches 5 and 6, pool jobs nnue5 and nnue6), 25
epochs, 3677 s on 6 threads at `nice 19` while another match played, validation loss 0.00759
(different split: not comparable).

## Speed and STS

- `bench.py check` vs 7396b9d: CPU time per node +2.6% (95% CI +2.2 .. +3.0, REGRESS at 1%), nodes
  to depth +22.6%, time to depth +25.8%. Net 6 makes the search grow a much larger tree to the same
  depth (the pruning margins were set for the hand-crafted evaluation's scale; a net that scores
  positions more decisively or less changes how much they prune). It still wins at equal time.
  Pushed with `LEMONATE_BENCH=skip`. Retuning the margins for the net is a candidate follow-up.
- STS at 100 000 nodes: 895/1500 solved, 10682 points; main: 862, 10478.

## Tests

`cargo test --release` with AVX2: all pass. `cargo clippy --all-targets -D warnings`: clean.
