# External A/B: 4 king buckets with a factoriser at full epochs, 4000 games each (exp 0352)

Written on 2026-12-28, before the net's training started. Retest of exp 0337, which was not a fair test: its net had 5 epochs
against main's 10 and half of the Stockfish shards, because the CPU trainer is 3.9x slower with a factoriser.

Net 15kb4f is net 14v768sf2's data, validation games and recipe with one change: `--king-buckets 4 --factoriser`
(`research/nnue/gpu/train.py --precision amp`, random start with seed 1). The shared block is summed into every bucket when the net
is written, so the engine does not change. H1: the weights that depend on the king's rank add strength once the common part is
shared. H0: they do not pay for the slower king moves (+1.4% CPU per node in exp 0337).

It is trained if exp 0350's validation mark holds, without waiting for its games. If exp 0350 then fails its games, this result
is not used until the cause is known.

- **Speed**: CPU time per node against main, as in exp 0351. Recorded.
- **Validation loss** on the same 200,052 positions: recorded. Above 0.007082 the training is looked into before any game is played.
- **Games**: as in exp 0351, seeds 20270601-04, all four played.
- **Pass mark**: the difference by opening blocks is at least **+7.0 Elo** (the same odds as in exp 0351).
