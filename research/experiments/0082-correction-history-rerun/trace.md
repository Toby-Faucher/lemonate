## Summary

Cherry-pick of ffac587 (0057) onto current main; conflicts resolved by keeping both sides.

## Tried

1. `git cherry-pick ffac587`: four conflict hunks in `src/search/mod.rs` (imports, struct fields,
   constructor, `new_game`), all "keep both" (continuation history next to correction history).
   No logic changed.
2. `cargo test --release`, clippy: pass. Bench 356 811 nodes.

## Dropped

Stockfish's wider update rule (also learn from lower bounds above the eval): a different
experiment; this run only asks whether 0057 gains on the current engine.

## Surprises

The same code went from +4.7 ± 7.4 (no verdict at 4000) to H1 at 3018 games. The pentanomial
SPRT and the stronger engine both help; on the net 5 main it also grew bench nodes 18%, here
under 1% less.
