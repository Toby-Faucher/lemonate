# Correction history re-run on current main (0057 re-run, #56)

0057's pawn-structure correction history, ported unchanged onto current main (815246e: NNUE net 7,
SPSA-tuned constants, ProbCut fix, continuation history). A running average of (search result -
raw static eval), per side to move and pawn structure, is added to the eval used for pruning and
stand pat; the TT keeps the raw eval.

0057 on the net 5 main: +4.7 ± 7.4 at 4000 games (trinomial cap), no verdict. Re-run first in the
#56 ranking because its point estimate was positive and the idea is a standard NNUE-era gain.

Bench: 358 835 -> 356 811 nodes.

Bounds: [0, 5], logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 6000 games.

Result: accepted, H1 after 3018 games: +12.1 ± 7.9 Elo, LLR 2.97, ptnml [52, 325, 674, 382, 76].
