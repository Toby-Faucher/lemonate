# Scale of Stockfish binpack scores against our Stockfish 15.1 relabels (exp 0332)

Question: are the scores of the Stockfish binpack data (`import-binpack`, cp-scale fitted to `result ~ sigmoid(score / 255)`
so 0.8389 for the 5000-node file) on the same scale as the relabels of our own positions (`relabel-stockfish`, Stockfish
15.1, 5000 nodes, x0.94) that the rest of net 13's mix uses? The mixes that put the two together (netsfa, netsfb: about -38 in
self-play for netsfb, netsf15 -8 external) lost; if the units differ, the net sees two sources that disagree about how big a
centipawn is.

Method: relabel the same boards both ways and compare.
