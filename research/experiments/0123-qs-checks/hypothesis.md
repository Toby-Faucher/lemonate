# Quiescence checks: search quiet checking moves at the first quiescence ply (exp 0123)

A review of the engine's lichess games found it let tactical wins slip (3 games): quiescence only searches captures and promotions, so a quiet check that wins material or mates (a fork by check, a back-rank mate) is invisible at the leaves. At the first quiescence ply only (`qs_depth` 0, the node `negamax` hands over) and when not in check, `quiescence` now also searches, after the captures, the quiet moves that give check and whose SEE is not negative (`see_quiet`: the checking piece is not lost on its square). Their replies are ordinary quiescence nodes (in check, so all evasions; no further checks). `quiescence` gets a `qs_depth` argument; `see` is split so `see_quiet` shares its exchange loop (same result for captures).

Hypothesis: the one ply of checks finds mates and forks by check that the leaf evaluation misses, for a gain of at least 0 Elo; the cost is a full legal move generation and a check test at every first-ply quiescence node, so nodes per second drop (the speed gate will show how much).

Known approximation: qs TT entries from the first ply (with checks) and deeper plies (without) share one key, so a probe may use either.

Bounds: [0, 10] (gain experiment), logistic Elo, pentanomial, 10+0.1, fastchess on the Proxmox batch slot (static musl builds), budget 2500 games. Built on main 1f40a9b; the match used main 5eec48e against f87ef50 (the change rebased on it).

bench 12 nodes: 1,032,266 -> 968,787. 371 lib tests pass.

Speed gate (E-core, vs main 5eec48e, run before the match): nodes 882,601 -> 853,152 (-3.3%), CPU per node +7.52% (CI +7.11 .. +7.92), time to depth +3.7% (a tree change: the SPRT decides).

Result: no verdict at the budget: +5.8 ± 7.6 Elo, LLR +0.55 of ±2.94, ptnml [25, 272, 613, 316, 24], 652-610-1238 W-L-D. The estimate is positive and small; the interval does not reach +10. The reading was +4.9 ± 9.7 at 1482 games and +6.7 ± 8.4 at 1976.
