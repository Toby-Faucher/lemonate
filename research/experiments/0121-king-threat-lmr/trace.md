## Summary

Late quiet queen moves and pawn pushes that attack the castled enemy king's zone get one ply less LMR, so king attacks (and the defence against them) are seen earlier.

## Tried

1. First test: the king's eight neighbours only. A pawn then counts only when it reaches the 6th rank, too late for a storm; switched to the eval's king zone (neighbours plus one more rank towards the attacker).
2. Unit test `king_zone_threats_are_quiet_queen_moves_and_pawn_pushes_on_the_kings_wing`.

## Dropped

A tunable for the size of the reduction (kept as a plain one-ply rule until the SPRT says it is worth tuning). Rooks and minor pieces (the lichess losses were queen moves and pawn pushes).

## Surprises

`bench 12` nodes go down, not up.

## Result

SPRT [0, 10] on bawn: H0 at 1528 games, -3.2 ± 10.3 Elo. No gain; the 33 lichess problem positions were not re-run here.
