# External A/B: net 11c against net 11d, 2000 games each against one Stockfish 15.1 anchor (exp 0145)

Acceptance criterion 2 for net 11d (research/README.md, "External A/B"): net 11d (all data banked plus 16.5% Lichess,
experiment 0144, self-play +13.9 ± 8.6) against net 11c, each against Stockfish 15.1 at `UCI_Elo` 2700, same book,
10+0.1, concurrent on bawn (8 games each), `bench/ext_ab.py`. The first run (1000 games each, seed 20261216) gave +8.7
± 25.4, marginal, so a second run (1000 games each, seed 20261217) was added and the two pooled.

Run 1: net 11c 299-391-310, -32.1 ± 17.9; net 11d 315-382-303, -23.3 ± 18.0; difference +8.7 ± 25.4 (blocks +8.74 ±
21.25). Run 2: net 11c 307-400-293, -32.4 ± 18.2; net 11d 311-360-329, -17.0 ± 17.7; difference +15.4 ± 25.3 (blocks
+15.37 ± 22.32).

Pooled (2000 games each): net 11c 606-791-603, **-32.2 ± 12.8**; net 11d 626-742-632, **-20.2 ± 12.6**; difference
**+12.1 ± 17.9** per game, **+12.06 ± 15.40** by 1000 complete opening blocks (95% about -3 .. +27).
