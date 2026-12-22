# History pruning of quiet moves near the leaves (exp 0351)

**Status: not tested. No SPRT game was played, so its strength is unknown.** Parked on Dec 21, 2026 when work on lemonate wound down.

What it does: in a non-PV node at depth 4 or less, a quiet move that gives no check is skipped when its combined history score (main, continuation and pawn history) is below `-2500 * depth`. The two constants are `HIST_PRUNE_MARGIN` and `HIST_PRUNE_MAX_DEPTH` in `src/search/params.rs`.

Why try it again: exp 0086 tested history pruning and got +4.1 ± 6.4 Elo in 4,000 games with no verdict. That was before exp 0347 (#341), when nearly all history scores were too small to matter. They now have a useful range.

Known so far, on base `9a9c980` (main with #341): the `search::` tests pass (198), and the tree at fixed depth changes by +0.8% ± 1.8, so no node saving was measured.

To test it:

    bench/sprt.py start 0351-history-pruning origin/main exp/0351-history-pruning --max-games 5000
