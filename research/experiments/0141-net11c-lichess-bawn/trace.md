## Summary

Adding 10.7% Lichess evaluation-database positions to net 11b's data: +29.0 Elo over net 11b (H1 at 1068 games).

## Tried

1. Eight shards (32.08M positions) as a symlink directory, trained with net 11b's data directories, the #272 trainer,
   12 epochs.
2. Scored it on the fixed 1M val file: 0.4% worse on val, 0.6% on val_result than net 11b.
3. SPRT [0, 5] on Proxmox, stopped by the guard at 1060 games (+7.9 ± 10.8); redone on bawn: H1 after 1068 games.

## Surprises

The val file has the net slightly worse and the games have it clearly better: the self-play labelled val file cannot
see what score-only data from another engine adds. The external A/B (experiment 0143) is the check that matters for this
net: the Lichess data is the one input that does not come from the engine's own play.
