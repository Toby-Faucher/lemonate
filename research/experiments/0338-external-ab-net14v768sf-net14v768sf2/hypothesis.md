# External A/B: net 14v768sf against net 14v768sf2, 4000 games each against one Stockfish 15.1 anchor (exp 0338)

Gate for a net (night rule): the external A/B. Net 14v768sf2 is net 14v768sf's recipe (v4, width 768, 10 epochs, random init;
net 13's data plus Stockfish binpack positions with their scores mapped onto the relabel scale, exp 0332) with 32 binpack
shards (0000-0031, 293.4M positions, 38.5% of 762,071,941) instead of 16 (146.7M, 23.8%). Main `c4e7f05` (net 14v768sf)
against `7871083` (the same plus the net), each against Stockfish 15.1 at `UCI_Elo` 2700, same book, 10+0.1, concurrent on
bawn (8 games each), `bench/ext_ab.py`, four seeds of 1000 games each (20270201-04).

H0: more of the same Stockfish data does not help (the data route has diminishing returns at width 768). A first guess from
seed 1 alone (-1.4) was exactly that.
