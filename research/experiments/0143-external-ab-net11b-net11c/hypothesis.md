# External A/B: net 11b against net 11c, each against one Stockfish 15.1 anchor (exp 0143)

Acceptance criterion 2 for net 11c (research/README.md, "External A/B"): net 11c (net 11b's data plus eight Lichess
evaluation shards, experiment 0141, self-play +29.0 ± 12.9) against net 11b, each 1000 games against Stockfish 15.1 at
`UCI_Elo` 2700, same book and opening seed, 10+0.1, run concurrently on bawn (8 games each) with `bench/ext_ab.py`
(a548901-style procedure of experiment 0142). The Lichess data is the one input that does not come from the engine's own
play, so this is the net most likely to show an external gain.

Result: net 11b (e511b62) 287-421-292, score 0.4330, -46.8 ± 18.2 Elo against the anchor; net 11c (54007d6)
292-387-321, score 0.4525, -33.1 ± 17.8. Difference net 11c - net 11b: **+13.7 ± 25.5 Elo** (95% about -12 .. +39).
