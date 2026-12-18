# External A/B: net 14h against net 14v768, 4000 games each against one Stockfish 15.1 anchor (exp 0315)

Gate for a net (night rule): the external A/B, not self-play. Net 14v768 is net 14h's data (net 13's 468,630,325
positions) and recipe (10 epochs, `--arch v4`, from random init) with the feature transformer 768 wide instead of 512.
Main `6f28047` (net 14h) against `fc89b87` (the same code with `HIDDEN = 768` and the net), each against Stockfish 15.1
at `UCI_Elo` 2700, same book, 10+0.1, concurrent on bawn (8 games each), `bench/ext_ab.py`, four seeds of 1000 games
each (20270101-04). The master's order of preference for the next v4 experiment: wider first, then Stockfish binpack
data, then a bigger head.

H0: the wider net is no stronger at equal time. The width costs speed (about 13% CPU per node), so it must win that back.
