# Trace

## Summary

Stopped at a fixed budget of about 4000 games: +2.8 ± 9.3 Elo, LLR 0.06. No gain shown over the
pilot net, so the pilot stays on main.

## Match

- `bench/sprt.py start 0051-nnue-net2a origin/main 079a42d` (fastchess 1.8.3, pentanomial,
  logistic, 10+0.1, UHO book, 16 concurrent games on bawn): 8d510d6 (pilot net) → 079a42d.
- 4002 games: 1682 W, 1650 L, 670 D; Elo +2.8 ± 9.3 (normalized +3.2 ± 10.8); LLR 0.06 of ±2.94;
  ptnml [304, 267, 837, 279, 314]. Cancelled by hand at the 4000-game budget (the master's rule for
  tonight's gainers), so `sprt.py record` could not write it; these files were written from the log.

## Net

14.9M positions, 40 epochs, 520 s on 6 threads; validation loss 0.004561 (pilot 0.004591, on its own
validation split). STS at 100 000 nodes: 642/1500, 8348 points (pilot 666, 8494).

## What it says

Nearly doubling the data and the epochs barely moved the loss or the strength. The net is limited
by its teacher, the hand-crafted evaluation, not by the amount of that teacher's data. Next: data
scored by the net itself (batch 3 and pool job nnue3 run main's NNUE engine).

## Tests

All pass. `test_quiescence_finds_quiet_promotion` was rewritten on this branch (the net now rates
the pawn on e7 at +898, almost the queen's +903); it goes to main with this record, since it does not depend on the net.
