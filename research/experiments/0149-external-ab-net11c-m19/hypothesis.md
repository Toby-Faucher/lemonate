# External A/B: net 11c against the m19 net (19.4% Lichess), 2000 games each against one Stockfish 15.1 anchor (exp 0149)

The check that decides whether the larger Lichess share (m19, experiment 0146: self-play +12.6 ± 8.1 over net 11c's
9.7%) helps against an opponent that is not the engine itself (research/README.md, "External A/B"). Net 11c (9.7%,
base 43a04b7) against m19 (19.4%, 2bc09f2), each against Stockfish 15.1 at `UCI_Elo` 2700, same book, 10+0.1, concurrent
on bawn (8 games each), `bench/ext_ab.py`. Two runs of 1000 games each, seeds 20261216 and 20261217 (the same opening
sequences as experiment 0145, whose base was also net 11c: the net 11c score there, 606-791-603, and here, 609-776-615,
agree), pooled.

Run 1 (09:32-10:39): net 11c 325-381-294, -19.5 ± 18.1; m19 317-377-306, -20.9 ± 18.0; difference -1.4 ± 25.5 (blocks
-1.39 ± 22.56). Run 2 (10:39-11:48): net 11c 284-395-321, -38.7 ± 17.8; m19 275-387-338, -39.1 ± 17.6; difference -0.4 ±
25.0 (blocks -0.35 ± 22.57).

Pooled (2000 games each): net 11c 609-776-615, **-29.1 ± 12.7**; m19 592-764-644, **-30.0 ± 12.6**; difference
**-0.9 ± 17.9** per game, **-0.87 ± 15.95** by 1000 complete opening blocks (95% about -17 .. +15; the block figure is
the mean of the two runs' differences with their errors combined).
