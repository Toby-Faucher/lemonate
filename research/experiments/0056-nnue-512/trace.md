# Trace

## Summary

Stopped at its budget of 4000 games: -3.5 ± 8.9 Elo, LLR -1.44. No gain shown over net 4 at 256
neurons; not merged.

## Match

- `bench/sprt.py start 0056-nnue-512 origin/main a4d9cce --max-games 4000` (fastchess 1.8.3,
  pentanomial, logistic, 10+0.1, UHO book, 16 concurrent games on bawn): 6afe848 (net 4) → a4d9cce.
- 4000 games: 1519 W, 1559 L, 922 D; Elo -3.5 ± 8.9; LLR -1.44 of ±2.94; ptnml
  [278, 319, 808, 355, 240]; 1 h 58 min.

## Net

790 KB (768 x 512 x 2 + 1024 x 2 + 2 bytes x 2). 54.2M positions, 25 epochs, 4403 s on 6 threads
(257k positions/s, about half the 256-wide rate per thread).

## Speed and STS

- `bench.py check` vs 6afe848: CPU time per node +4.2% (95% CI +3.8 .. +4.6), nodes to depth -4.4%,
  time to depth -0.6%.
- STS at 100 000 nodes: 800/1500, 9981 points; net 4: 820, 10042.

## What it says

At this data size (about 50M positions) and this speed, the wider layer does not pay for itself.
The gains so far came from better teachers (0052, 0053), not from capacity. A wider net may help
again with much more data; for now the generations stay at 256.
