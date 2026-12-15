## Summary

The full-depth re-search after a successful reduced scout goes one ply deeper (scout beat the best score by > 58) or one ply shallower (by < 8), as in Stockfish.

## Tried

1. Gap analysis against Stockfish master (research/sf-gap-2026-12-14.md): ranked third by Elo per effort.
2. `lmr_depth_adjustment(score, best_score)` with Stockfish master's margins, as two tunables (`LMR_DEEPER_MARGIN`, `LMR_SHALLOWER_MARGIN`).
3. No re-search when the adjusted depth is no deeper than the scout's depth, as in Stockfish (`if newDepth > d`).
4. Unit test `lmr_re_search_goes_deeper_on_a_big_win_and_shallower_on_a_narrow_one` on the margin boundaries and the no-best-score case.

## Dropped

- Stockfish's post-LMR continuation-history update after the re-search: a separate change.
- Stockfish's `d < newDepth` guard on the deeper search: lemonate's re-search only runs when `reduction > 0`, so the scout is always shallower.

## Surprises

None; `bench 12` nodes move little (+0.9%).

## Result

SPRT [0, 10] on bawn: H0 at 928 games, -8.2 ± 13.0 Elo.
