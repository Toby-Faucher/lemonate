# NNUE net 9: 8 output buckets by piece count (PR #185)

The same architecture as net 8 (768 -> 256 x2 SCReLU) with the output layer split into 8 buckets by piece count
(`(pieces - 2) / 4`, at most 7, kings included), a versioned net file header (v2, 401,968 bytes) and a trainer
that writes it (#185). Trained on exactly net 8's 120.94M positions with net 8's recipe (25 epochs, Adam lr 1e-3
x0.3 drops, wdl 0.25, batch 16384) on 16 P-core threads in 1682 s. Every bucket held at least 10.57% of the
positions (`--stats`). Final validation loss 0.008352 (net 8: 0.008428; not comparable across heads, and the
validation split shuffles positions from the same game).

Speed gate (E-core, vs main a4515de): bench nodes +6.2%, CPU per node -3.71% (CI -4.29 .. -3.12), time to depth +2.6%.

Bounds: [0, 10] (gain experiment), logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 3000 games,
base main 0309a92 (net 8 and material scaling, #217) against the same commit with #185 and net 9 (6d338fc).

Result: H1 at 1100 games: +19.3 ± 13.4 Elo, LLR 3.04 (bound 2.94), ptnml [20, 115, 229, 156, 30],
344-283-473 W-L-D.
