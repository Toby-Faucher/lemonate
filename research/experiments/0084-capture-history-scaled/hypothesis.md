# Capture history scaled below one MVV step: history/256 (#56)

A [color][attacker][to][victim] capture history, bonused on capture cutoffs and penalised for captures
that failed before a cutoff, adds history/256 (±64) to the MVV-LVA score of good captures. 0062 used
history/64 (±256), which let history push captures of big pieces behind pawn grabs; at ±64 it stays
under one victim step (100), so it only reorders captures of the same victim. The failed-capture buffer
is left uninitialized past its live prefix.

Speed gate (PR #170): CPU/node -1.40% (CI -2.17..-0.62), 403 tests pass.

Bounds: [0, 5], logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 6000 games.

Result: no verdict at the budget, -1.3 ± 5.7 Elo, LLR -2.27, ptnml [130, 727, 1309, 703, 131].
No gain; not merged. Branch `wf/issue-56` (3c6f049), base main cbe435b.
