## Summary

Stack of two small unproven gains on bawn; rejected (H0) after 496 games.

## Tried

1. Cherry-pick of the 0113 and 0122 commits on main; 373 lib tests pass; bench 12 nodes -8.0% on main 5eec48e.
2. A first start of the match was cancelled at 0 games: it was queued while a rebase conflict (the 0122 record
   directory, which main had gained from the records PR) was still open. The match was started again on the clean
   rebase (3ed8dc4 on d5e70a1).
3. SPRT [0, 10] on bawn: H0 at 496 games, -14.0 ± 15.5 Elo.

## Surprises

The two parts read +4.5 and +4.6 on their own and the stack reads -14.0 at 496 games. With intervals this wide (the
stack's is ±15.5 at 496 games) that does not show an interaction; the parts' own readings were also not significant.
