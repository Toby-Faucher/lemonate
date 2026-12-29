# External A/B: net 14v768sf2 against the same net trained on a GPU, 4000 games each (exp 0350)

Written on 2026-12-28, before the GPU run had started.

Net 14v768sf2-gpu is net 14v768sf2 trained again by `research/nnue/gpu/train.py` on Kaggle: the same 761,871,889 training
positions, validation games, starting weights and recipe. The order of the positions and the rounding differ
(`research/nnue/gpu/README.md`). The question is whether the GPU trainer can replace the CPU trainer, so "about equal" is the
result hoped for, not a gain.

Pass marks, both needed:

1. **Validation loss** on the run's own 200,052 validation positions: `val` at most 0.007082, 1% above the CPU run's 0.007012.
2. **External A/B**, as in exp 0338: main against main plus the net, each against Stockfish 15.1 at `UCI_Elo` 2700, 10+0.1,
   `bench/ext_ab.py`, four seeds of 1000 games each (20270301-04), all four played whatever the first ones say. The difference by
   opening blocks is at least **-8.0 Elo**. With the ±10.6 (95%) of exp 0338, a net of equal strength passes about 93% of
   the time and one 15 Elo weaker about 10%.

A pass makes the GPU trainer the tool for wider nets. It does not ship this net: the embedded net stays as it is. A fail
on either mark means finding the cause first (precision, then the shard shuffle).
