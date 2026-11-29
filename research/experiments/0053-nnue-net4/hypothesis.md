# NNUE net 4: data scored by net 3, no hand-crafted scores

Same architecture as the pilot (0050). Trained for 25 epochs on 50.2M positions, every one scored by
a net: 24.8M from main's engine with net 3 (bawn batch 4, seed 4; batch-pool job nnue4, seeds
4001-4004) and the 25.4M scored by the pilot that net 3 also used. The 29.9M positions scored by
the hand-crafted evaluation are left out. 0052 showed the teacher is what limits the net; net 3 is
a better teacher than the pilot.

Bounds: [0, 5], logistic Elo, pentanomial, budget 4000 games.
