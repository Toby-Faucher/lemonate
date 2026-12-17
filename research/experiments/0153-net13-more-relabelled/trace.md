## Summary

Raising the Stockfish-relabelled share from 50.7M to 79.9M positions (10.8% to 17.1% of the mix): +16.3 ± 12.3 Elo over
net 12 in self-play (H1 at 1068 games).

## Tried

1. The relabel kept running after net 12 (E-cores, then all CPUs, Proxmox in gaps) to 79.9M positions; same mix, same
   recipe, one run (the trainer of net 12; the faster #299 trainer was not merged yet).
2. Scored it on the fixed val file: 2.8% worse on val, 1.0% on val_result than net 12 (as before: that file's labels are
   lemonate's own).
3. SPRT [0, 10] (beta 0.2) vs main 9241f04 on bawn: H1 after 1068 games.

## Surprises

Another +16 from 29M more relabelled positions (about +5.6 per 10M, against +25 for the first 50.7M): the return per
position is lower but not gone. The sample is 35% of the v2 positions; 83.3M are banked, so the pool is nearly spent and
a bigger sample (a rate above 0.35, built as a disjoint extension) is the next lever. The external A/B is experiment 0154.
