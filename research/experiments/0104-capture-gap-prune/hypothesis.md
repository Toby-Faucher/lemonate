# Capture-gap pruning (exp 0104, #208)

A change to which captures the search prunes. Bench 12 on net 11d's main (4977c6a): 843,520 -> 842,868 nodes (-0.08%), so the search tree barely changes.

Not tested: the SPRT power card for [0, 5], alpha 0.05, beta 0.2 shows ~7400 games at a true +5 Elo and ~8300 at +2.5, more than a 4000-game budget, and the change is unlikely to be larger than that. Dropped on the master's call (comment on #208).
