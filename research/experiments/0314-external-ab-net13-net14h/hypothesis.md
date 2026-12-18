# External A/B: net 13 against net 14h, 4000 games each against one Stockfish 15.1 anchor (exp 0314)

Gate for a net (night rule, 2026-12-17): the external A/B, not the self-play SPRT. Net 14h is net 13's data (468,630,325
positions, 23 directories) and recipe (10 epochs) with the v4 dense head instead of the single output layer
(`--arch v4`, `nets/net14h.json`). Main `fab293e` (net 13) against `15de1bd` (the same plus net 14h and arch v4), each
against Stockfish 15.1 at `UCI_Elo` 2700, same book, 10+0.1, concurrent on bawn (8 games each), `bench/ext_ab.py`,
four seeds of 1000 games each (20261228-31).

H0: net 14h is no stronger than net 13 at equal time. The head costs speed (about 15-17% CPU per node), so it must
win that back in quality.
