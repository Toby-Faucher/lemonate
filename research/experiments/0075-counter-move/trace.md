## Summary
Added a counter-move heuristic: a table indexed by the opponent's previous move (PieceTo) storing one quiet move. On quiet beta cutoffs (ply > 0, not after null move), the cutoff move is stored as the counter to the previous move. In quiet move ordering, the counter move scores COUNTER_MOVE (38M), just below killers (39M/40M) and above history-scored quiets. The table is cleared at the start of each search and on `ucinewgame`, and each SMP helper owns its own table.

## Tried
1. Created `src/search/counter_moves.rs` with `CounterMoveTable` (768 entries, one per PieceTo).
2. Added `counters: CounterMoveTable` to `SearchEngine`.
3. In `update_cutoff_heuristics`, store the quiet cutoff move against `self.played[ply-1]` when `ply > 0` and the previous move exists.
4. In move ordering, fetch the counter move via `self.counters.get(self.played[ply-1])` and pass it to `MoveOrderer::with_counter`.
5. Added `COUNTER_MOVE` score constant (38_000_000) between `KILLER_SECONDARY` (39_000_000) and `QUIET_BASE` (0).
6. Updated `MoveOrderer` to check for counter move after killers, before history.
7. Cleared the table in `new_game()`, `search()`, and `search_worker()`.
8. Added unit tests: store/probe, no duplicate with killer, no duplicate with hash move, ordering position (killer > counter > history).

## Dropped
- Using a separate `move_stack` field: the existing `played: [Option<PieceTo>]` already tracks the move at each ply, so I reused it instead of adding a redundant array.
- Per-color indexing: `PieceTo` already encodes color (6 white + 6 black piece types × 64 squares), and the previous move is always the opponent's, so no separate color dimension is needed.
- Aging the counter table: unlike history, counter moves are overwritten on new cutoffs and cleared each search; aging is unnecessary.

## Surprises
- The `PieceTo` tuple struct has a private inner field, so constructing `PieceTo(0)` directly doesn't work. Fixed by using `Option::and_then` to only query when a previous move exists.
- The bench node count dropped from ~388k (main) to ~317k (branch), confirming the heuristic improves move ordering and increases cutoffs.
- The 0037 attempt used a `CounterMoveTable` that already existed but was never wired in; on the current codebase (with NNUE and continuation history) the table had been removed entirely, so I implemented it from scratch.
