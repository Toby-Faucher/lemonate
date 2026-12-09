## Summary

Cap the LMR reduction at `depth - 2` so a reduced quiet move keeps at least one ply of full search.

## Tried

1. One clamp at the LMR call site, nothing else: bench 358 835 -> 351 005 nodes; `cargo test --release` passes.

## Dropped

Folding it into 0074 (history LMR): two changes in one SPRT would not say which one helped.

## Surprises

The cap was added by accident in a free model's 0074 patch; on aad2f3b it was worth -18% bench nodes on its own, on 61361e6 (with #104's ProbCut) only -2%.
