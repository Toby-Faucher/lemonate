## Summary

IIR keyed to 0126's node type: all nodes are never reduced, PV and cut nodes one ply at depth >= 4, cut nodes two plies at depth >= 8.

## Tried

1. Rank 2 of the SF gap list (research/sf-gap-2026-12-14.md, PR #261): IIR only at PV and cut nodes, which needs 0126's flag.
2. That rule alone (all nodes keep their depth): `bench 12` 939,913 -> 1,262,431 (+34%). All nodes are most of the tree, so losing their IIR costs many nodes.
3. Plus Stockfish 15-16's stronger cut-node rule (two plies at depth >= 8): 939,913 -> 1,054,551 (+12%). Kept: the stronger variant the task asked for, and a smaller tree change.
4. `iir_reduction(depth, is_pv, cut_node)` is a pure function; the threshold is a tunable (`IIR_CUT_DEEP_DEPTH`, 5-16).
5. Unit test `iir_spares_all_nodes_and_reduces_deep_cut_nodes_two_plies`: the reduction table for each node type and depth, the old floor (depth stays >= IIR_MIN_DEPTH - 1), and the back-rank mate in 2 is still found at depth 6.

## Dropped

- Master's `depth >= 6` threshold and its `priorReduction <= 3` guard (lemonate keeps no per-ply reduction stack; gap list rank 9).
- IIR when the TT entry is far shallower than the node (an older Stockfish rule): a separate change.

## Surprises

The node count goes up, not down: all nodes keep their full depth, and the two-ply cut-node rule wins back only part of it.
