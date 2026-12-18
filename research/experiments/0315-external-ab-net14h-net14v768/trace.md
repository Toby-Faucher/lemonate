## Summary

Against Stockfish 2700, net 14v768 is **+11.7 ± 12.6** Elo above net 14h per game (+11.7 ± 10.8 by 2000 distinct
opening blocks), 4000 games each: positive, the interval reaches +1 at its lower end by blocks. Net 14h: 1412-1341-1247,
+6.2 ± 8.9. Net 14v768: 1484-1279-1237, +17.8 ± 9.0.

## Tried

1. `bench/ext_ab.py 6f28047 fc89b87` with seeds 20270101-04. Raw results `ab-run*-seed*.json`; `pooled.json` has the
   per-game counts and the opening-block difference over the four runs. The candidate commit differs from this PR's
   code only in that the PR also has the SSE4.1 kernels of #316 (bit-identical, and the A/B ran on AVX2).
2. Per seed: +15.0 ± 25.4, +21.9 ± 25.6, +7.7 ± 25.0, +2.1 ± 25.3.

## Surprises

The seeds fall in order (+15.0, +21.9, +7.7, +2.1); seeds 3-4 alone pool to about +4.9 ± 17.8. Net 14h's own A/B went
the same way (+16.3 then +1.0, +1.7, +1.0), so the first seeds of a run look better than the pool; the honest figure is
the four-seed pool, +5 to +12 at most and not proven (the per-game interval is -1 .. +24).

## Cost

E-cores, `bench.py check fc89b87 --base 6f28047`, two runs: CPU time per node +13.0% and +13.5%, time to depth +28%,
`bench 12` nodes 1,059,122 against 933,480 (a different tree). All of it is inside the +11.7 (equal time). With net
14h's cost over net 13 (+15-17%) that is about +30% per node over net 13. node1's Celeron (no AVX2) runs the SSE4.1
path of #316; its nps with this net is measured after the bot deploy.
