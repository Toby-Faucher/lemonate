## Summary

Gain experiment on the Proxmox batch slot; rejected (H0) after 1428 games.

## Tried

1. The builder's test `pv_tt_extension_is_taken_once_along_a_cached_chain` (one extra node on a cached chain of three
   quiet moves; without the flag guard it gives two) and lib tests; rebased on main 5eec48e by the lead.
2. SPRT [0, 10] on Proxmox: H0 at 1428 games, -2.2 ± 9.6 Elo.

## Surprises

The two bench readings of the node count point in opposite directions (-6.5% on the builder's base, +5.6% after the
rebase); I did not look into why.
