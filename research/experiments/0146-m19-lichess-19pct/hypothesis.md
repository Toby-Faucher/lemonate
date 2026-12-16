# net 11 m19: the same data and recipe as net 11c with 19.4% Lichess instead of 9.7% (exp 0146)

A matched-mix arm for the Lichess share study. Total training positions are held at net 11c's 330.6M; only the share of
Stockfish-scored Lichess positions changes. 16 of the 64 Lichess shards (64.1M positions, 19.40%), the v2 self-play data
(all of it, as for net 11c) and 88.9M older positions, chosen by `research/nnue/mix_manifest.py` (seeded shuffle of
the older chunk files) so the total stays 330,644,393. v3, `HIDDEN` = 512, 12 epochs, 16 threads, the #272 trainer;
5085 s (2026-12-16 03:53-05:17). Net 11c is the 9.7% arm. The question: where does the Lichess optimum sit, if self-play
gains from the data do not saturate on the first eight shards?

Fixed 1M validation file (self-play labelled, so it cannot reward Lichess data): val 0.007713 | val_result 0.073696
against net 11c 0.007587 | 0.073247.

Bounds [0, 5], logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 3000 games; base 43a04b7 (net 11c shipped),
candidate the same code with the m19 net.

Result: H1 at 2460 games: +12.6 ± 8.1 Elo, LLR 2.97 (bound 2.944), ptnml [21, 281, 555, 334, 39], 701-612-1147 W-L-D.
