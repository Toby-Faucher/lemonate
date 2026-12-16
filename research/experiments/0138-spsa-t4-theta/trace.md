## Summary

SPSA of all 26 search constants on net 10e's main, then the SPRT of the tuned theta on net 11a2's main: level (+0.3 ± 5.9
at 4000 games), dropped.

## Tried

1. SPSA t4 on Proxmox, 14,000 games, 26 parameters; patch of the rounded theta onto main (`spsa.py patch`).
2. SPRT [0, 5] of that theta against main with net 11a2: no verdict at 4000 games, estimate +0.3.

## Surprises

Run t3 (net 10a) and run t4 (net 10e) moved `MAT_SCALE_BASE` the same way (700 to 630) and everything else little, yet
the t4 theta is level in games (the t3 theta's partial test, 0134, stopped at 282 games with +12.3 ± 24.4, says nothing). The tuning surface of
the search constants looks flat at this budget, while the net and its data moved the engine by tens of Elo.
