# Discrepancy LMR: reduce late quiets more on lines with many discrepancies (#235, exp 0111)

Per ply the search counts how many moves on the current line were not the first move tried at their node (the
line's "discrepancies"). A non-PV late quiet move on a line with at least `DISC_LMR_THRESHOLD` (3) of them gets
`DISC_LMR_EXTRA` (1) more reduction. Both are tunables. Candidate from the master's list of ideas from open-engine
practice; built by a Sonnet worker (the commit says so). Bench 12 nodes 936,463 -> 805,506 on the builder's base.

Speed gate (E-core, vs main 8ac3744): nodes 1,041,062 -> 882,601 (-15.2%), CPU per node +0.59% (CI +0.19 .. +0.99,
inside the 1% tolerance), time to depth -14.3%. 366 lib tests pass.

Bounds: [0, 10] (gain experiment), logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 3000 games,
base main 0309a92 (net 8 and material scaling) against 32c375c (the same change; rebased on main 8ac3744 afterwards
as cb06fb3).

Result: H1 at 1370 games: +14.7 ± 11.1 Elo, LLR 3.05 (bound 2.94), ptnml [14, 152, 307, 186, 26], 378-320-672 W-L-D.
