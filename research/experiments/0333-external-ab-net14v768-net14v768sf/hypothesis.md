# External A/B: net 14v768 against net 14v768sf, 4000 games each against one Stockfish 15.1 anchor (exp 0333)

Gate for a net (night rule): the external A/B. Net 14v768sf is net 14v768's recipe (v4, width 768, 10 epochs, random
init) on net 13's data (468,630,325 positions) plus 146,713,467 positions (23.8%) of Stockfish's 5000-node binpack data,
their scores first mapped onto the scale of our Stockfish 15.1 relabels (experiment 0332). Main `962d289` (net 14v768)
against `1a85c41` (the same plus the net), each against Stockfish 15.1 at `UCI_Elo` 2700, same book, 10+0.1, concurrent
on bawn (8 games each), `bench/ext_ab.py`, four seeds of 1000 games each (20270105-08).

H0: the Stockfish data does not help a width-768 v4 net. Earlier unmapped mixes (netsfa, netsfb, netsf15) did not help
the 512-wide v3 net; 0332 found their labels about 3x too large, so this is also the test of the scale fix.
