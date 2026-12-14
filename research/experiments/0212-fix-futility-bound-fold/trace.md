## Summary

Non-regression guard for #212 (futility bound folded into the node's fail-soft score).

## Tried

1. SPRT [-3, 1] at 3000 games: -4.0 ± 7.6 Elo, LLR -0.81.

## Surprises

The estimate sits just beyond the -3 bound, the first of the fix guards tonight to lean that way (#187/#192/#198 +5.0, #190 -1.9, #191 +2.3). A fail-soft bound can make nodes returns differ from the old rounded ones, which the search then re-uses in the TT; a further 3000 games or a retune of the futility margin with the new bound would show whether the -4 is real.
