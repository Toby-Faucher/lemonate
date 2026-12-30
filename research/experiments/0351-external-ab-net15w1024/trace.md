## Summary

Width 1024 does not pass: **+6.8 ± 10.9** Elo by opening blocks (+6.8 ± 13.1 per game) over 4000 games each, with the pass mark at
+7.0. Zero is inside the interval, so the games do not show that it is stronger, nor that it is not. The embedded net stays.

## Tried

1. Trained on one Kaggle T4 with amp: val 0.006923 | 0.068543 after 10 epochs, 11,125 s (687k positions/s). For comparison, width 768
   with the same trainer has 0.007050 (exp 0350) and net 14v768sf2 has 0.007012.
2. `bench/bench.py compare` on a quiet bawn: 393 ms for 800,687 nodes against 373 ms for 824,902, +8.5% CPU per node.
3. `bench/ext_ab.py 639e907 7f054ac` with seeds 20270501-04; the candidate is main with `HIDDEN` 1024 and the net file. By blocks:
   +13.0, +15.3, +2.0, -3.1 (each about ±22). Raw results `ab-run*-seed*.json`, pooled in `pooled.json`.

## Surprises

**The count of the blocks decided on which side of the mark the result falls.** Seeds 20270502 and 20270503 drew one opening in common.
The first pooling merged its eight games into one block, which then weighed as much as a block of four: +7.03 ± 10.91 over 1999
blocks. Counted as one block per opening and seed, every game weighs the same: +6.83 ± 10.91 over 2000 blocks, equal to the
per-game difference (`bench/ext_ab_pool.py`). The hypothesis did not say how a repeated opening counts. The second figure is used, because the block formula
assumes the same number of games in every block. Exp 0350 had no repeated opening and is the same either way.

A val 1.8% better than width 768 from the same trainer did not turn into a clear gain in games.

## Cost

+8.5% CPU per node, 3.1 hours of one Kaggle T4.
