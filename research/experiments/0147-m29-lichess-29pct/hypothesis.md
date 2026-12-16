# net 11 m29: the same data and recipe as net 11c with 29.1% Lichess instead of 9.7% (exp 0147)

The third matched-mix arm of the Lichess share study (net 11c is 9.7%, m19 is 19.4%, experiment 0146). 24 of the 64
Lichess shards (96.1M positions, 29.11%), all v2 self-play data and older positions chosen by
`research/nnue/mix_manifest.py`; 330,632,837 positions in all. v3, `HIDDEN` = 512, 12 epochs, 16 threads, the #272
trainer; 5067 s (2026-12-16 06:33-07:57).

Fixed 1M validation file (self-play labelled): val 0.007944 | val_result 0.074344 (net 11c 0.007587 | 0.073247; m19
0.007713 | 0.073696). The val loss rises with the share; it cannot see what Stockfish-scored data adds.

Bounds [0, 5], logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 3000 games; base 43a04b7 (net 11c shipped),
candidate the same code with the m29 net.

Result: H1 at 2902 games: +11.3 ± 7.5 Elo, LLR 2.95 (bound 2.944), ptnml [32, 327, 656, 387, 49], 832-738-1332 W-L-D.
