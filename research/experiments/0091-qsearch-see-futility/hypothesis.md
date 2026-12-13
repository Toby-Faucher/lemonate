# Quiescence: keep checking captures, prune on SEE futility

Quiescence delta-pruned a capture on piece value and skipped every capture with SEE < 0, checking captures
included. Now SEE is computed once per capture and used for both tests: a capture is skipped when SEE < 0 or,
unless it promotes, when stand_pat + SEE + QS_DELTA_MARGIN <= alpha (SEE futility); a capture that gives check
is never skipped by either test (gives_check is evaluated only for captures that would otherwise be skipped).
Idea from a free-model research pass (Pi, muse-ember-1.1:free over open-engine practice), built in a Room.

Bench 12 nodes: 1083620 -> 1271322 (+17%).

Bounds: [0, 5], logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 4000 games.

Result: no verdict at the budget, -0.3 ± 6.6 Elo, LLR -1.20, ptnml [73, 473, 909, 474, 71].
No gain; not merged. Branch `exp/0091-qsearch-see-futility` (fd7df45), base main 9a0f45e.
