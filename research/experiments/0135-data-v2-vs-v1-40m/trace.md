## Summary

The same architecture and recipe trained on 40M v2 positions beats the one trained on 40M older positions by +54.4
Elo (H1 at 650 games).

## Tried

1. Built the two 40M slices as symlink directories (`ab-v1`: `batch8p`; `ab-v2`: the first 2278 chunks of `v2-e`).
2. Trained both at v3, 512 wide, 25 epochs (1131 s and 1358 s on 16 threads).
3. Scored them on the fixed 1M val file: v2-trained better on val (-7.9%) and val_result (-0.46%).
4. SPRT [0, 5] on bawn: v2-trained against v1-trained, H1.

## Surprises

A gap this large from the data source alone: the data was the lever, as the master suspected. What in the v2 data
carries it (the net that labelled it, the soft-node budget, the resign rule) is not separated here. Both nets are
much weaker than the shipped one (121M positions), as expected for a third of the data.
