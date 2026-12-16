## Summary

All the data banked plus a 16.5% Lichess share: +13.9 Elo over net 11c in self-play (H1 at 2180 games).

## Tried

1. Snapshots of the five newer v2 sets (`mixd-*`) and Lichess shards 0-16, trained with the older data and net 11b's
   seven sets, the #272 trainer, 10 epochs.
2. Scored it on the fixed 1M val file: 0.9% worse than net 11c on val, 0.4% on val_result.
3. SPRT [0, 5] on bawn against main with net 11c: H1 after 2180 games.

## Surprises

The estimate fell from +21.5 (1004 games) to +10.9 (2000 games) before the SPRT ended at +13.9. The external
A/B (experiment 0145) is the second acceptance criterion.
