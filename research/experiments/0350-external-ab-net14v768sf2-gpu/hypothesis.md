# External A/B: net 14v768sf2 against the same net trained on a GPU, 4000 games each (exp 0350)

Written on 2026-12-28, before the full GPU run had started.

Net 14v768sf2-gpu is net 14v768sf2 trained again by `research/nnue/gpu/train.py` on Kaggle: the same 761,871,889 training
positions, validation games, starting weights and recipe. The order of the positions and the rounding differ
(`research/nnue/gpu/README.md`). The question is whether the GPU trainer can replace the CPU trainer, so "about equal" is the
result hoped for, not a gain.

The run trains two nets in one session, one on each GPU, from the same start and in the same order: `--precision amp` (the first
layer's products in 16-bit floats, about 1.6x faster) and `--precision fp32`. The amp net is the one judged by both marks, because
amp is what wider nets would use; it was chosen before the full run, after a 3M-position test in which the two came out alike
(val 0.012543 and 0.012559, CPU trainer 0.012458). The fp32 net is the control: it only tells whether a fail is due to amp.

Pass marks, both needed:

1. **Validation loss** on the run's own 200,052 validation positions: `val` at most 0.007082, 1% above the CPU run's 0.007012.
2. **External A/B**, as in exp 0338: main against main plus the net, each against Stockfish 15.1 at `UCI_Elo` 2700, 10+0.1,
   `bench/ext_ab.py`, four seeds of 1000 games each (20270401-04), all four played whatever the first ones say. The difference by
   opening blocks is at least **-8.0 Elo**. With the ±10.6 (95%) of exp 0338, a net of equal strength passes about 93% of
   the time and one 15 Elo weaker about 10%.

A pass makes the GPU trainer the tool for wider nets. It does not ship this net: the embedded net stays as it is. A fail
on either mark means finding the cause first (precision, then the shard shuffle).
