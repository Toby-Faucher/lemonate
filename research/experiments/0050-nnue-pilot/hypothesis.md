# NNUE pilot net instead of the hand-crafted evaluation

Replace the search's evaluation with a `(768 -> 256) x 2 -> 1` SCReLU NNUE (`src/nnue`), trained on
CPU (`src/bin/nnue-trainer`) on 8.5M self-play positions from `src/bin/datagen` (5000 nodes per
move, scored by the hand-crafted evaluation before the king attack term). The net should judge
positions better than the hand-crafted terms and is cheaper per node. Plan and phases:
`research/nnue/README.md`.

Bounds: [0, 5], logistic Elo, pentanomial.
