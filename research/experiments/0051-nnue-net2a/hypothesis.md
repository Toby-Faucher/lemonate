# NNUE net 2a: more data and more epochs than the pilot

Same architecture as the pilot (0050), trained on 14.9M positions instead of 8.5M and for 40 epochs
instead of 20. All the data is scored by the hand-crafted evaluation (batch 1 and pool job nnue1,
before the king attack term; batch 2 and pool job nnue2, with it). More data and training should
fit the evaluation better.

Bounds: [0, 5], logistic Elo, pentanomial.
