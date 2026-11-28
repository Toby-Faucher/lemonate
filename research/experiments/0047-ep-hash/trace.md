# Trace

## Summary

Fixed-budget non-regression for a correctness fix: stopped by decision at about 4000 games with no SPRT verdict; no regression visible.

## Match

- `bench/sprt.py start ep-hash-nr d74e0d8 71d4b8f --elo0 -4 --elo1 1 --runner bawn` (fastchess 1.8.3, pentanomial, 10+0.1, UHO book, 16 concurrent games on bawn).
- Stopped at 4028 games after 2h06m: 1296 W, 1292 L, 1440 D; Elo +0.3 ± 8.2 (normalized +0.45 ± 10.7); LLR 0.53 of ±2.94; ptnml [190, 434, 743, 476, 171].
- The 95% interval (-7.9 .. +8.5) puts a large regression out of reach; the decision was to accept the fix on that budget rather than spend the 16000-game cap.
- `games.pgn.xz`: every game of the match (4038 results: the PGN kept a few games finished between recording and cancelling).

## Speed

- Nodes to depth 12 on the bench suite +7.8%, time to depth +9.7% (the tree changes: positions after quiet double pushes now hash as transpositions and repetitions).
- `bench.py check`: CPU time per node +1.8% (REGRESS at the 1% tolerance); a build computing the new test but keeping the old behaviour (same tree) measured +0.6%, so most of it is the changed tree. Pushed with `LEMONATE_BENCH=skip`.
