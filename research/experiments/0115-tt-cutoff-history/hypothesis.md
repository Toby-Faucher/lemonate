# TT cutoff history: train the main history on quiet moves that cause a TT lower-bound cutoff (#239, exp 0115)

On a non-PV, non-verification TT lower-bound cutoff at node depth >= `TT_CUT_HISTORY_MIN_DEPTH` (2) with a non-mate
score, the entry's move gets the main-history cutoff bonus divided by `TT_CUT_HISTORY_DIV` (2). Only a quiet move
that is legal for the side to move is trained (`is_legal_generated`, which also rejects colliding-hash moves);
killers, continuation tables and failed siblings are untouched. Candidate from the master's list of ideas (idea
i-e13), built by a Sonnet worker. Bench 12 nodes 936,463 -> 1,079,360 (+15%) on the builder's base.

Bounds: [0, 10] (gain experiment), logistic Elo, pentanomial, 10+0.1, fastchess on the Proxmox batch slot (static
musl builds), budget 2500 games, base main 5eec48e against c75cd7d (the change rebased on it).

Result: H0 at 688 games: -11.1 ± 14.4 Elo, LLR -2.98 (bound -2.94), ptnml [8, 89, 168, 75, 4], 156-178-354 W-L-D.
