## Summary

Against Stockfish 2700, net 14h is **+5.0 ± 12.6** Elo above net 13 per game (+5.1 ± 10.6 by 1999 distinct opening
blocks), 4000 games each: positive, the interval includes zero. Net 13: 1346-1358-1296, -1.0 ± 8.9. Net 14h:
1405-1359-1236, +4.0 ± 9.0.

## Tried

1. `bench/ext_ab.py fab293e 15de1bd` with seeds 20261228, 20261229 (run 1, 2; 2-seed pool +8.7 ± 17.9, posted before
   the rest ran) and 20261230, 20261231 (run 3, 4). Raw results `ab-run*-seed*.json`; `pooled.json` has the per-game
   counts and the opening-block difference over the four runs.
2. Per seed: +16.3 ± 25.2, +1.0 ± 25.3, +1.7 ± 25.3, +1.0 ± 24.8.

## Surprises

The first seed carried most of the early gain: seeds 2-4 alone pool to about +1.3 ± 14.5. The four-seed estimate is
the honest one, and it is positive but small. The runs are from the same book with different seeds, so the seeds are
independent samples of the same difference; their spread (16.3 against 1.0-1.7) is within the ±25 per-run error.

## Cost

Speed, E-cores, `bench.py check`: CPU time per node +14.9% and +17.1% (two runs), time to depth +9.5..+12.1%, `bench
12` nodes 933,480 against 975,004 (-4.3%, a different tree). All of this is inside the +5.0, because the games are
equal-time. Self-play SPRT of net 14h was not run (the external A/B is the net gate).
