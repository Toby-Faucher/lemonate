# Trace

## Summary

Accepted on today's main: +25.9 ± 12.4 Elo, LLR 2.94, H1 after 1824 games (58 min on bawn).

## Match

- `bench/sprt.py start 0048-see-pruning-main origin/main 5cc156b` (fastchess 1.8.3, pentanomial, logistic, 10+0.1, UHO book, 16 concurrent games on bawn): cad906d → 5cc156b.
- 1824 games: 639 W, 503 L, 682 D; Elo +25.9 ± 12.4 (normalized +33.6 ± 15.9); LLR 2.94 of ±2.94; ptnml [60, 193, 321, 227, 111].
- `games.pgn.xz`: every game of the match.
- An earlier start on d74e0d8 was stopped after 5 minutes when #91 (en passant hash) merged, so the match measures today's main.

## Speed

- `bench.py check` vs cad906d: CPU time per node +1.7% (REGRESS at the 1% tolerance), nodes to depth 12 -7.9%, time to depth -6.6%. The cost is the SEE call on each shallow capture; the tree it saves is larger. Pushed with `LEMONATE_BENCH=skip`.

## Tests

- 255 unit, 30 UCI, 9 perft, 14 tuner, STS: pass. clippy `--all-targets -D warnings`: clean.
- The UCI `go nodes 5000` test failed on the rebased branch (5003 nodes); main overshot too, by luck under 5000. Fixed on main in #101 first.
