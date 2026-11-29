# NNUE net 5: data scored by net 4

Same architecture (256 hidden per side). Trained for 25 epochs on 54.2M positions from the last two
generations: 30.0M scored by net 4 (bawn batch 5, seed 5; batch-pool job nnue5, seeds 5001-5004,
node2 stopped early for heat) and the 24.2M scored by net 3 that net 4 used. The pilot-scored data is
left out, as the hand-crafted data was for net 4.

Bounds: [0, 5], logistic Elo, pentanomial, budget 4000 games.
