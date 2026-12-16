## Summary

Against Stockfish 2700, the m19 net (19.4% Lichess) is -0.9 ± 17.9 Elo against net 11c (9.7%): no external gain from
doubling the Lichess share, although self-play said +12.6.

## Tried

1. `bench/ext_ab.py 43a04b7 m19-net --anchor 2700 --games 1000 --concurrency 8 --srand SEED`, seeds 20261216 and
   20261217, one after the other on bawn (the P-core datagen paused by its gate); raw results in
   `ab-run1-seed20261216.json` and `ab-run2-seed20261217.json`.
2. Pooled the two runs: `pooled.json`.

## Surprises

Nothing external at all: both runs give -1 and the pool -0.9. A transfer of half the self-play gain (+6) is inside the
interval (about -17 .. +15), so this does not show the larger share is harmful, only that there is no evidence it
helps against Stockfish. Net 11c's own score replicated within noise across experiments 0145 and 0149 (same openings,
same engine). The seeds were reused from experiment 0145, not new ones; each run compares both engines on the same
openings, so the difference is unaffected.
