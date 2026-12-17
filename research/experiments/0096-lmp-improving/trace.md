## Summary

Half the late-move-pruning limit when not improving: -5.3 ± 15.7 Elo, H0 after 592 games ([0, 10], beta 0.2). Not merged.

## Tried

1. The worker's commit 28c8102 (on net 11d's main 4977c6a, bench 927,946 -> 1,085,821 nodes in its own message, a
   different position set) rebased as b7d860c on net 12's main 7e80dc7.
2. SPRT on the Proxmox batch slot (about 15 games/min), 23:03-23:47; the first minutes shared the slice with three more
   matches that were started by mistake and cancelled or OOM-killed (0098, 0105, 0097, 0104): at 22 games, not enough to
   matter.

## Surprises

The H0 bound is crossed early because beta 0.2 makes the lower bound only -1.56: a [0, 10] test with 592 games rules out
about +10 but not +3. The record has no `pairs.txt`: the Proxmox runner keeps `games.pgn` on the host, so `record` could not
write it (message "no .../games.pgn: pairs.txt not written").
