## Summary

One extra ply of LMR for late non-PV quiets on lines with at least 3 discrepancies.

## Tried

1. Lib tests: 366 pass.
2. E-core speed gate vs main: nodes -15.2%, CPU/node +0.59%, time to depth -14.3%.
3. SPRT [0, 10]: +14.7 ± 11.1 Elo, H1 at 1370 games.

## Surprises

H1 at elo1 = 10 only says +10 is likelier than 0 (the interval is +3.6 .. +25.8). The match ran on main 0309a92 (net 8); main now has net 9 (output buckets), whose search profile differs slightly, so a confirmation at [0, 5] on the merged main and an SPSA of DISC_LMR_THRESHOLD and DISC_LMR_EXTRA (they are tunables) are the follow-ups.
