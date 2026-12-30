## Summary

Four king buckets with a factoriser do not pass: **-4.9 ± 11.3** Elo by opening blocks (-4.9 ± 13.2 per game) over 4000 games each,
with the pass mark at +7.0. The upper end of the interval is +6.4. This is the fair retest exp 0337 asked for: 10 epochs, and the same
32-shard data as main's net.

## Tried

1. Trained on one Kaggle T4 with amp: val 0.007023 | 0.068727 after 10 epochs, 11,443 s (668k positions/s). On the CPU the same run
   would have taken 12.8 hours (exp 0337). Width 768 with one bucket has 0.007050 with this trainer (exp 0350).
2. `bench/bench.py compare` on a quiet bawn: 410 ms for 906,506 nodes against 372 ms for 824,902, +0.3% CPU per node.
3. `bench/ext_ab.py 639e907 2e9c5d7` with seeds 20270601-04; the candidate is main plus the net file only. By blocks: +0.0, -14.4,
   -11.1, +5.9 (each about ±23). 2000 blocks, counted per opening and seed (`bench/ext_ab_pool.py`), as decided before the games.

## Surprises

The buckets lower the training loss (0.006983 against 0.007089) far more than the validation loss (0.4%). The extra weights mostly fit
the training positions, which would explain a gain that does not show in games. That reading was not tested.

During seed 3 another virtual machine used about 3 cores of bawn (load 24 instead of 17). Both versions played under it alike.

## Cost

3.2 hours of one Kaggle T4, 4.4 hours of bawn.
