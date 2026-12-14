# Endgame class map on top of material scaling (#218, exp 0109)

The net score first goes through #217's material scaling, then an endgame class map shrinks thin-ending scores toward 0 by class (no pawns, 1-3 pawns with at most 9 men, opposite-coloured bishops). Constants are tunables (EGC_*). Built to be an additional per-class correction over #217, not instead of it.

Bounds: [0, 10], logistic Elo, pentanomial, 10+0.1, fastchess played on the Proxmox batch slot (machine proxmox), budget 2500 games, base main 0309a92 against 308bf7e.

Result: H0 at 292 games: -29.8 ± 20.9 Elo, LLR -2.95 (bound -2.94), ptnml [6, 35, 84, 20, 1], 58-83-151 W-L-D. Clearly negative; not merged.
