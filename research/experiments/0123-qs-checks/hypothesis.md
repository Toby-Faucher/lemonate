# Quiescence checks: search quiet checking moves at the first quiescence ply (exp 0123)

A review of the engine's lichess games found it let tactical wins slip (3 games): quiescence only searches captures and promotions, so a quiet check that wins material or mates (a fork by check, a back-rank mate) is invisible at the leaves. At the first quiescence ply only (`qs_depth` 0, the node `negamax` hands over) and when not in check, `quiescence` now also searches, after the captures, the quiet moves that give check and whose SEE is not negative (`see_quiet`: the checking piece is not lost on its square). Their replies are ordinary quiescence nodes (in check, so all evasions; no further checks). `quiescence` gets a `qs_depth` argument; `see` is split so `see_quiet` shares its exchange loop (same result for captures).

Hypothesis: the one ply of checks finds mates and forks by check that the leaf evaluation misses, for a gain of at least 0 Elo; the cost is a full legal move generation and a check test at every first-ply quiescence node, so nodes per second drop (the speed gate will show how much).

Known approximation: qs TT entries from the first ply (with checks) and deeper plies (without) share one key, so a probe may use either.

Bounds: [0, 10] (gain experiment), logistic Elo, pentanomial, 10+0.1. Base main 1f40a9b.

bench 12 nodes: 1,032,266 -> 968,787. 371 lib tests pass.
