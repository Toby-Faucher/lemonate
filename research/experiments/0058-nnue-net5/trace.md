# Trace

## Summary

Accepted: +105.1 ± 24.2 Elo, LLR 2.96, H1 after 538 games (16 min on bawn), against main 0a50d4f
(net 4).

## Match

- `bench/sprt.py start 0058-nnue-net5 origin/main 60f8f43 --max-games 4000` (fastchess 1.8.3,
  pentanomial, logistic, 10+0.1, UHO book, 16 concurrent games on bawn): 0a50d4f → 60f8f43.
- 538 games: 273 W, 115 L, 150 D; Elo +105.1 ± 24.2 (normalized +135.9 ± 29.4); LLR 2.96 of ±2.94;
  ptnml [9, 28, 92, 76, 64].
- No game lost on time, no crash. Load average about 40 at the end (other agents' builds).
- Adjudication (one-sided resign at -4.00 for 3 moves): in 367 of 389 decisive adjudicated games the
  winner's own last score was +4.00 or more.

## Net

`nets/lemonate-1.nnue` from 54.2M positions (bawn batches 4 and 5, pool jobs nnue4 and nnue5), 25
epochs, 6159 s on 6 threads at `nice 19` (slow while the 0056 match shared the CPU), validation loss
0.00723 (a different split from net 4's: not comparable).

## Speed and STS

- `bench.py check` vs 0a50d4f: CPU time per node -0.2% (95% CI -0.5 .. +0.2), PASS; nodes to depth
  +7.0%, time to depth +6.6%.
- STS at 100 000 nodes: 880/1500 solved, 10589 points; main (net 4): 819, 10099.

## Tests

`cargo test --release` with AVX2: all pass. `cargo clippy --all-targets -D warnings`: clean.
