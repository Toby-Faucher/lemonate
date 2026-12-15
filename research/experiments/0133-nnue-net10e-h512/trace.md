## Summary

Net 10d's recipe with `HIDDEN = 512`; H1 at 2740 games, +10.4 ± 8.4 Elo (the LLR is just past the bound).

## Tried

1. Trained net10e from scratch with `--arch v3` and the 512-wide trainer (one constant changed).
2. Scored it on the fixed 1M val file: better than net 10d on val (0.5%) and val_result (0.24%); it passes the
   output-row bound.
3. SPRT [0, 10] on bawn against main with net 10d: H1 after 2740 games.
4. One lib test hard-coded 512 as "wider than this build" (`bad_nets_are_rejected`); it now uses `HIDDEN + 128`.

## Surprises

The gain over net 10d is much smaller than net 10d's over net 10a (+10.4 against +36.1), and the result is a
marginal H1: LLR 2.953 against the 2.944 bound. A further widening is not tested here; the interval is +2 .. +19.
