# NNUE net 6: data scored by net 5

Same architecture (256 hidden per side). Trained for 25 epochs on 69.9M positions from the last two
generations: 30.3M scored by net 5 (bawn batch 6, seed 6; batch-pool job nnue6 on node1, node3 and
proxmox, seeds 6001/6003/6004; node2 off for heat) and the 39.6M scored by net 4.

Bounds: [0, 5], logistic Elo, pentanomial, budget 4000 games.
