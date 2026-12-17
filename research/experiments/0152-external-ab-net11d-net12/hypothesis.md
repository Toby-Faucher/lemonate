# External A/B: net 11d against net 12, 2000 games each against one Stockfish 15.1 anchor (exp 0152)

Acceptance criterion 2 for net 12 (research/README.md, "External A/B"): net 12 (net 11e's data with 50.7M positions
relabelled by Stockfish, experiment 0151, self-play +25.0 ± 11.8) against net 11d (main 4977c6a), each against
Stockfish 15.1 at `UCI_Elo` 2700, same book, 10+0.1, concurrent on bawn (8 games each), `bench/ext_ab.py`. Two runs of
1000 games each with new seeds (20261218, 20261219; the master asked for both whatever the first showed).

Run 1: net 11d 338-358-304, -6.9 ± 18.0; net 12 363-329-308, +11.8 ± 17.9; difference +18.8 ± 25.4 (blocks +18.77 ±
21.12). Run 2: net 11d 328-372-300, -15.3 ± 18.0; net 12 379-302-319, +26.8 ± 17.8; difference +42.1 ± 25.3 (blocks
+42.10 ± 21.74).

Pooled (2000 games each): net 11d 666-730-604, **-11.1 ± 12.7**; net 12 742-631-627, **+19.3 ± 12.6**; difference
**+30.4 ± 17.9** per game, **+30.4 ± 15.2** by 1000 complete opening blocks (95% about +15 .. +46; the block figure is the
mean of the two runs' differences with their errors combined).
