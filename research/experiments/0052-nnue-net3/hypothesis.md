# NNUE net 3: data scored by the pilot net

Same architecture as the pilot (0050). Trained for 25 epochs on 55.3M positions: the 29.9M earlier
positions, scored by the hand-crafted evaluation, plus 25.4M new ones from main's NNUE engine
(bawn batch 3, seed 3; batch-pool job nnue3, seeds 3001-3004), where the pilot net scored them.
0051 showed that more data from the hand-crafted teacher barely helps; a better teacher should.

Bounds: [0, 5], logistic Elo, pentanomial, budget 4000 games.
