# NNUE net 7: twice the new data, scored by net 6

Same architecture (256 hidden per side). Trained for 25 epochs on 97.6M positions: 60.9M new ones
scored by net 6 (bawn batch 7, seed 7; batch-pool job nnue7 on node1, node3 and proxmox, seeds
7001/7003/7004), twice the usual 30M, and the 36.8M scored by net 5. Gains per generation were
shrinking (+353, +155, +105, +43); more data per generation may slow that.

Bounds: [0, 5], logistic Elo, pentanomial, budget 4000 games.
