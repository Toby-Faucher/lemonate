# Trace

## Summary

Stopped at a fixed budget of about 4000 games with no verdict: +0.6 ± 8.0 Elo, LLR -0.57. No gain shown on top of SEE pruning (#78); not merged.

## Match

- `bench/sprt.py start 0049-razoring-on-see 5cc156b d8d7585` (fastchess 1.8.3, pentanomial, logistic, 10+0.1, UHO book, 16 concurrent games on bawn).
- Stopped at 4022 games after 2h07m: 1262 W, 1255 L, 1505 D; Elo +0.6 ± 8.0 (normalized +0.8 ± 10.7); LLR -0.57 of ±2.94; ptnml [149, 479, 775, 432, 176].
- The 95% interval (-7.4 .. +8.6) leaves a small gain possible, but the +19 measured alone on the older main is out of reach. The two prune overlapping nodes (shallow, non-PV, hopeless), so most of razoring's gain seems already taken by SEE pruning, ProbCut and the rest of today's search. The decision was to stop at this budget and give the lock to the next experiments rather than spend the 16000-game cap.
- `games.pgn.xz`: every game of the match.

## Speed

- `bench.py check` of #79 alone vs cad906d: CPU time per node -7.6% (PASS), nodes to depth 12 -8.0%, time to depth -13.9%.

## Tests

- Stack and #79 alone: 255 unit, 30 UCI, 9 perft, 14 tuner, STS pass; clippy `--all-targets -D warnings` clean.
