## Summary

Ported #104 (0046) onto main aad2f3b: no-allocation ProbCut loop, SEE filter, TT store of cutoffs.

## Tried

1. Step 1 alone (walk the buffer): bench 388 828 nodes, identical to main; bench 15 identical.
2. Steps 2-3 (SEE filter, TT store): bench 358 835 nodes; `cargo test --release` passes.
3. SPRT [0, 5]: H1 at 1196 games, +26.5 ± 12.4 Elo, LLR 2.95.

## Dropped

Stockfish's quiescence pre-check and TT skip, as in 0046 (numbers in 0046's trace).

## Surprises

The same patch was flat on the hand-crafted eval (0046) and clearly positive on NNUE main.
