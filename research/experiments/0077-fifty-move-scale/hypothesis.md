# Fifty-move scaling of the static eval

Scale the eval used for pruning and stand pat toward zero as the halfmove clock rises:
`eval = raw * (FIFTY_SCALE_BASE - halfmove) / FIFTY_SCALE_BASE` with
`FIFTY_SCALE_BASE = 200` (halved at halfmove 100, unchanged at 0), added as a tunable row
in `src/search/params.rs` so SPSA can tune it. The transposition table keeps storing the
raw NNUE eval; the scaling is applied after the eval is read, whether it came from a TT
entry or a fresh NNUE evaluation, in negamax's static eval and in quiescence's stand pat
(and in the max-depth leaf returns that use the static eval directly). Mate scores and
the drawn-material 0 are untouched.

Why: nothing currently pulls the eval toward a draw as the 50-move counter grows, so the
engine can shuffle in won-looking but unprogressive positions instead of pressing for
progress (or preferring a genuinely better line at a low halfmove clock). Related to
issue #51 (endgame/draw scaling). Scaling is the common cheap remedy: positions that are
many plies from a pawn move or capture are closer to a drawn 50-move claim, so their
raw advantage is worth less.

Bounds: [0, 5], logistic Elo, pentanomial.

Result: stopped at a 3000-game budget (night time limit): -2.0 ± 8.0 Elo, LLR -1.33, ptnml [72, 342, 691, 321, 74]. No gain shown; not merged (draft PR #155 closed).
