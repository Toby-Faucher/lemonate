# Capture history in capture ordering (0038 re-run on NNUE)

A [colour][attacker][to][victim] history, rewarded on capture cutoffs and penalised for captures
that failed before a cutoff, adds history/64 to the MVV-LVA score of good captures. Same patch as
0038 (-0.5 +- 8.7 Elo on the hand-crafted eval), rebased onto main bc315b2 (net 6, singular
extensions, hash move first).

Speed gate on main 7396b9d: bench nodes +5.7%, time to depth +8.1%.

Bounds: [0, 5], logistic Elo, pentanomial, budget 4000 games. Branch search/capture-history,
not merged.
