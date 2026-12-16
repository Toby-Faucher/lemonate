# External A/B: net 10e against net 11b, each against one Stockfish 15.1 anchor (exp 0142)

The self-play SPRTs of the night said net 10e -> net 11a2 +57.7 and net 11a2 -> net 11b +30.1 (about +88 together), while
the four-anchor Stockfish gauntlets (400 games each) read 2593, 2606 and 2610 for net 10e, net 11a2 and net 11b, and
the full STS suite (1500 positions, 100,000 nodes) 74.3%, 74.8% and 75.7%. Nets trained on data the engine produced
itself may gain more in self-play than against another opponent. This experiment measures the pair (net 10e, a548901,
and net 11b, e511b62) against ONE opponent with enough games to resolve about +/-26 Elo on the difference.

Method (`bench/ext_ab.py`, research/README.md "External A/B"): each version plays 1000 games (500 opening pairs,
colours swapped) against Stockfish 15.1 limited to `UCI_Elo` 2700 (1 thread, 64 MB hash), fastchess, 10+0.1, time margin
500 ms for both sides, the UHO_Lichess_4852 book with one opening seed (20261215) for both matches, adjudication as in the
SPRT matches. The two matches ran at the same time on bawn's cpus 0-15 (8 games each), so load and machine are the
same; nothing else ran there (the datagen was paused by its gate).

Result: net 10e 223-489-288, score 0.3670, -94.7 ± 18.6 Elo against the anchor; net 11b 280-427-293, score 0.4265,
-51.4 ± 18.2. Difference net 11b - net 10e: **+43.2 ± 26.0 Elo** (95% about +17 .. +69).
