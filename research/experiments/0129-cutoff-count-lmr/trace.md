## Summary

Stockfish's `cutoffCnt`: per-ply count of move-loop beta cutoffs, cleared two plies down at each node; a non-PV late quiet move whose ply-down count is above 3 is reduced 1 ply more.

## Tried

1. Rank 1 of the SF gap list (research/sf-gap-2026-12-14.md, PR #261): cutoffCnt LMR, small and next to 0126's cut-node LMR.
2. Stockfish master's form first (count > 2, at every node): `bench 12` 939,913 -> 618,550 (-34%). Too large a jump for one SPRT; dropped for the original rule.
3. Stockfish's original rule (2429e162: count > 3, non-PV only): 939,913 -> 885,003 (-5.8%). Kept.
4. Both values are tunables (`CUTOFF_CNT_LMR_THRESHOLD` 0-8, `CUTOFF_CNT_LMR` 0-3) so SPSA can move toward master's form later.
5. Unit test `cutoff_count_restarts_two_plies_down_and_counts_the_childrens_fail_highs`: stale counts are cleared by the root and the nodes below it, slot 1 counts the root children's fail highs from zero, and the back-rank mate in 2 is still found at depth 6.

## Dropped

- Stockfish master's newer increment (`cutoffCnt += (extension < 2) || PvNode`, so a doubly extended fail high does not count): lemonate's double extensions are rare; kept the plain count.
- The all-node term (ba06c480) and master's threshold: follow-ups for SPSA or a second experiment.

## Surprises

Master's form at every node cut a third of the bench tree: in lemonate the count builds up across the ply-1 node's whole subtree (it is cleared only by the grandparent), and PV nodes were reduced too.
