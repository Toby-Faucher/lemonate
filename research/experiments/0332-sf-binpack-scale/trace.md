## Summary

On the same 26,019 boards the binpack scores are about 3x our relabel scores, and the ratio falls with the size of the
score: mean |score| 563 against 185. `calibration.json` has the 12 bins (binpack score range, count, mean of each); the
ratio of means is 0.96 at |score| ~23, 0.47 at ~170, 0.40 at ~360, 0.34 at ~720, 0.31 at ~1430, 0.27 at ~2790. Fitting
the sigmoid scale K to the games' results gives K = 255 for the binpack scores (what the importer fitted) and K = 110 for
the relabels, the same factor of about 2.3 in the other direction.

## Tried

1. `relabel-stockfish --stockfish stockfish-15.1 --nodes 5000 --threads 16 --rate 0.003 --seed 5 --orig-out DIR
   sf-binpack/data/shard-0000.bin` (the relabeller's settings for net 13): 26,019 boards labelled (1,615 dropped as
   tactical, 17 as mate), 72 s. `--orig-out` keeps the original records of the same boards in the same order.
2. The mapping: through the bin means, symmetric in sign, piecewise linear: binpack |score| 0, 23, 170, 358, 718, 1433,
   2792, 4000 to relabel |score| 0, 19, 76, 138, 244, 444, 752, 1000 (`research/nnue/sf_remap.py`). Mean absolute error
   of the mapped score against the real relabel of the same board: 36 cp (387 cp unmapped); mean |score| 179 against 185
   (in sample: the map has 8 parameters on 26,019 points).

## Surprises

The earlier mixes were not "too much Stockfish data" but Stockfish data on a scale about 3x ours. Net 14v768sf
(experiment 0333) is the first net trained with the mapped scores.

## Out of sample (2026-12-19)

The map was fitted on 26,019 positions of shard 0000. The same relabelling on 77,866 positions of three other shards (0040-0042, `--rate 0.003 --seed 9`) gives a mean absolute error of the mapped score against the real relabel of **36.0 cp** (36.0 in sample), 384.9 cp unmapped; mean |score| 560 (binpack), 185 (relabel), 178 (mapped). By bin of |binpack score|, mean relabel / mean mapped: 100-250: 79.1 / 75.2; 250-500: 138.5 / 137.3; 500-1000: 244.1 / 244.1; 1000-2000: 444.2 / 439.1; 2000-4000: 759.7 / 743.8. Below 100 the mapped |score| is smaller (13.9 against 26.3): the relabel's own noise adds to its |score|, so the signed score is not biased by it.
