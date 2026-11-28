# ProbCut fixes: no allocation, a SEE filter on the captures, and the cutoff stored in the TT

## Change

ProbCut (0040) is kept at the same depth, margin and reduction. Three changes, modelled on the
ProbCut section of Stockfish's `search()` (`src/search.cpp`):

1. **No allocation.** The captures were copied into a `Vec` on every call. The loop now walks this
   ply's move buffer by index; the searches inside only touch deeper plies' buffers. Same tree
   (bench 12: 2 188 384 nodes before and after).
2. **SEE filter.** Only captures with `see >= (beta + margin) - static_eval` are searched, as
   Stockfish's ProbCut move picker does with the threshold `probCutBeta - staticEval`. Before,
   every capture got a reduced-depth search, including ones that lose material.
3. **TT store.** A ProbCut cutoff is stored as a lower bound at depth `pc_depth + 1` with the
   capture as the best move and the static eval, as Stockfish does. Before, nothing was stored,
   so the next visit to the node redid the ProbCut searches and had no hash move.

## Mechanism

ProbCut costs one reduced search per capture it tries. A capture that does not win enough
material to lift the static eval to the ProbCut beta almost never fails high, so filtering by
SEE saves those searches without losing many cutoffs. Storing the cutoff lets a transposition or
the next iteration reuse it: a TT cutoff at shallower depth, or at least the capture as hash move.

## Expected Elo

+3 to +10 at 10+0.1. ProbCut itself measured +14.2 ± 8.8 (0040-probcut-rerun); this makes it
cheaper and more selective. Time to depth on the bench check fell 5.3% at the same time per node.
