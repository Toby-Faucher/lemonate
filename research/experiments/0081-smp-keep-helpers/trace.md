## Summary

Keep SMP helper engines (history, continuation history, killers) from move to move.

## Tried

1. `parallel_search_with(board, limits, n, shared, main, helpers) -> (main, helpers, result)`;
   `parallel_search` wraps it with no helpers. The UCI handler stores `helpers` beside `engine`.
2. Test: four threads hand back three helpers; a later two-thread search hands back all three.
3. SPRT at Threads=4: +2.8 ± 8.9 at 2000 games.

## Dropped

Vote-weighted best-move selection (0072 already ~+3.5 ± 13), helper depth-skipping
diversification: queued as the next #54 experiments now that Threads>1 SPRTs work.

## Surprises

Threads=4 matches run at about a quarter of the 1-thread rate (8.5 games/min), so an SMP change
worth under ~10 Elo cannot be decided in one evening.
