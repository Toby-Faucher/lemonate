# Trace

## Summary

Accepted: +234.2 ± 38.1 Elo, LLR 2.95, H1 after 468 games (13 min on bawn), against main d212a22,
which already has the king attack term (+94 in 0045).

## Match

- `bench/sprt.py start 0050-nnue-pilot origin/main 22ec63d` (fastchess 1.8.3, pentanomial,
  logistic, 10+0.1, UHO book, 16 concurrent games on bawn): d212a22 → 22ec63d.
- 468 games: 363 W, 88 L, 17 D; Elo +234.2 ± 38.1 (normalized +259.4 ± 31.5); LLR 2.95 of ±2.94;
  ptnml [9, 2, 68, 15, 140].
- 448 games ended by resign adjudication, which is one-sided (`-resign movecount=3 score=400`):
  an engine loses once its own score is at -4.00 for 3 moves. Since the two engines' scores come
  from different evaluations, the winner's own last score was checked in every adjudicated game:
  it was +4.00 or more in 443 of 448 (358 of 362 the net's wins, 85 of 86 main's), and at least
  +2.00 in all of them. So the adjudications are wins both engines saw.
- 3 games were lost on time (overruns of 155-170 ms), 1 by the net and 2 by main; no crashes.
- An earlier start was cancelled before its first game so bawn could be quiet for another
  measurement.

## Net

`nets/lemonate-1.nnue` (394,754 bytes): 8.5M positions (bawn batch 1, 3.0M, seed 1; batch-pool job
nnue1, 5.5M, seeds 1001-1004), 20 epochs, 158 s on 4 threads, validation loss 0.00459.

## Speed and STS

- `bench.py check` vs main: CPU time per node -5.1% (95% CI -6.5 .. -3.7), time to depth -13.2%.
- STS at 100 000 nodes: 666/1500 solved, 8494 points; main c0115c6: 600, 7895.

## Tests

- `cargo test --release` with and without AVX2: all pass. Debug build: every evaluation in the
  search compared with a refresh, no mismatch.
- `cargo clippy --all-targets -D warnings`: clean with and without AVX2.
- Changed: `test_quiescence_finds_quiet_promotion` now uses the net's own stand pat and queen scores
  instead of the hand-crafted queen value (see the README).
