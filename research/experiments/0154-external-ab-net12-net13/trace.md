## Summary

Against Stockfish 2700, net 13 is +15.1 ± 17.9 Elo above main (net 12 with three search changes), 2000 games each: positive,
and about what the self-play SPRT said (+16.3).

## Tried

1. `bench/ext_ab.py 9241f04 net13-net --anchor 2700 --games 1000 --concurrency 8 --srand SEED`, seeds 20261220 and
   20261221 one after the other on bawn (03:33-04:41 and 04:41-05:50), the E-core relabel running at nice 19 beside it;
   raw results in `ab-run1-seed20261220.json` and `ab-run2-seed20261221.json`, the pool in `pooled.json`.

## Surprises

Both runs agree (+15.7, +14.6) and each is positive though neither excludes zero alone; the pooled interval just reaches
zero at its lower end. The external gain follows the self-play one for the second net in a row on the relabelled data
(net 12: +25.0 self-play, +30.4 external; net 13: +16.3, +15.1), which none of the self-labelled steps did.
