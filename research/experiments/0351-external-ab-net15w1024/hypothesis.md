# External A/B: width 1024 against main's width 768, 4000 games each (exp 0351)

Written on 2026-12-28, before the net's training started.

Net 15w1024 is net 14v768sf2's data, validation games and recipe with one change: 1024 hidden neurons per side instead of 768
(`--features hidden-1024`, `research/nnue/gpu/train.py --hidden 1024 --precision amp`, random start with seed 1). H1: the wider net
judges better by more than its slower evaluation costs. Exp 0315 is the last such step (512 to 768: it paid for +30% CPU per node
inside an equal-time A/B). H0: at this data size the extra width gives too little to pay for the time.

It is trained if exp 0350's validation mark holds, without waiting for its games. If exp 0350 then fails its games, this result
is not used until the cause is known.

- **Speed**: CPU time per node against main, measured on a quiet bawn (`bench/bench.py compare`) before the games. Recorded; it
  decides nothing by itself, because the games are at equal time.
- **Validation loss** on the same 200,052 positions: recorded. Above 0.007082 the training is looked into before any game is played.
  A good value does not count as evidence of strength.
- **Games**: `bench/ext_ab.py`, main against main plus the net, each against Stockfish 15.1 at `UCI_Elo` 2700, 10+0.1, four
  seeds of 1000 games each (20270501-04), all four played.
- **Pass mark**: the difference by opening blocks is at least **+7.0 Elo**. With an error of about ±10.6 (95%) a net of equal
  strength passes about 10% of the time, one 10 Elo stronger about 71% and one 15 Elo stronger about 93%.
