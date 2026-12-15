## Summary

The first quiescence ply also searches quiet checking moves (SEE >= 0) after the captures, so mates and wins by check are seen at the leaves.

## Tried

1. `qs_depth` argument on `quiescence` (0 from `negamax`, +1 per quiescence ply), checks only at 0 and out of check.
2. `see` split into `see` and `exchange`; `see_quiet` is the exchange with a first gain of 0.
3. Child search factored into `qs_child`, shared by the captures and the checks.
4. Tests: `quiescence_searches_quiet_checks_only_at_its_first_ply` (back-rank mate found at qs depth 0, not at 1), `see_quiet_is_negative_only_when_the_piece_can_be_taken_for_less`.

## Dropped

Checks at deeper quiescence plies (explosion risk; the brief says the first ply only). A cheaper pseudo-legal generation of quiet checks (`generate_legal_moves_into` is used for now; measure the nps cost in the speed gate first).

## Surprises

`bench 12` nodes go down, not up (1,032,266 -> 968,787 on the builder's base).

## Result

SPRT [0, 10] on Proxmox: no verdict at 2500 games, +5.8 ± 7.6 Elo, LLR +0.55. The 33 lichess problem positions were not re-run here.
