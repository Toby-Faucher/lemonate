## Summary

LMR in 1/1024 ply with the quiet move's history folded in before rounding (one ply per 16384).

## Tried

1. `lmr_cell` returns 1/1024 ply: the old clamped whole plies times 1024 plus the fraction the
   truncation dropped (0 for a clamped cell), so `cell >> 10` is the old table bit for bit.
2. `late_move_reduction` subtracts `stat * 1024 / HIST_LMR_DIV`, then `>> 10`, clamped to
   `[0, max(depth - 1, 1)]`. The `!improving` ply is still added outside, as before.
3. Tune build: the table is `AtomicI32` (1/1024-ply values do not fit a byte).
4. Bench nodes by `HIST_LMR_DIV` (tune build): 8192 352 592, 12288 345 815, 16384 345 891,
   24576 355 253, 49152 351 978. Took 16384 (main history at its cap = one ply) without an SPRT
   per value.

## Dropped

Raising the `depth - 1` cap so bad history can reduce late cells further: 0078 showed `depth - 2`
loses; the other direction is a separate experiment.

## Surprises

The whole-ply version (0074) did not change a single node; the fractional one changes 3.6% of the
tree and gains.
