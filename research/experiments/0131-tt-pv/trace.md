## Summary

A PV bit in the packed TT slot (bit 29, from a 5-bit age) and Stockfish's `ttPv` node flag; late quiet moves of a `tt_pv` node are reduced 1 ply less.

## Tried

1. Rank 3 of the SF gap list (research/sf-gap-2026-12-14.md, PR #261): the largest structural gap, independent of 0126, so built on main.
2. TT: `AGE_BITS` 6 -> 5 and `PV_SHIFT` 29 (a const assert keeps age, PV and score apart). `store_pv` takes the flag; `store` stays as a no-flag shorthand (tests, external callers); `store_qs` keeps a same-position entry's flag, else none. Both the private and the shared table.
3. Layout only (`TT_PV_LMR` = 0): `bench 12` 895,500, identical to main.
4. With `TT_PV_LMR` = 1: 895,500 -> 1,128,332 (+26%).
5. Unit tests: `pv_flag_round_trips_without_touching_the_other_fields` (both tables, oldest age, most negative score, qsearch keeps the flag, a plain store clears it) and `positions_on_the_pv_are_stored_with_the_pv_flag` (the root and the first PV positions are flagged after a depth-6 search; the back-rank mate in 2 is still found).

## Dropped

- Stockfish's replacement bonus for PV entries (`d + 2 * pv > depth8 - 4`): a second change to the TT, kept for later.
- Master's extra LMR terms (more on PV nodes, on `ttValue > alpha`, on deep entries), the ttPv singular margin and ttPv-gated pruning: follow-ups once the flag itself is measured.

## Surprises

None in the TT: the 5-bit age is node-identical on bench.

## Result

SPRT [0, 10] on bawn: H0 at 364 games, -26.8 ± 20.4 Elo (the node count is +26% on the bench; the match shows the extra nodes cost strength at 10+0.1). `TT_PV_LMR` = 1 is the only strength-relevant part; the layout change alone is node-identical, so a smaller reduction (or SPSA of `TT_PV_LMR` as a tunable) is an open follow-up.
