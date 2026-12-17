## Summary

Replacing 10.8% of net 11e's rows (50.7M v2 positions) by Stockfish-labelled versions of the same boards: +25.0 ± 11.8
Elo over net 11d in self-play (H1 at 1154 games) and +30.4 ± 17.9 against Stockfish 2700 (experiment 0152).

## Tried

1. Relabelled a 35% sample of the v2 positions with Stockfish 15.1 at 5000 nodes: E-cores (about 400 positions/s), the
   machine's 20 CPUs when free (about 2300/s) and the Proxmox batch slot (about 1180/s); 50.7M positions by 17:58.
2. Built the mix so each relabelled board is seen once, with Stockfish's label (not both), and trained net 12.
3. Scored it on the fixed val file: 1.8% worse on val, 1.2% on val_result than net 11d (the file's labels are lemonate's).
4. SPRT [0, 5] vs main (net 11d) on bawn: H1 after 1154 games.

## Surprises

The step is as big as the first Lichess arm (+29.0, experiment 0141) from changing only the labels of a tenth of the
rows, while 17% more data of the same kind gave +4.4 (net 11e, experiment 0150). The self-play gain also shows up
against an external opponent (0152: +30.4 ± 17.9 against Stockfish, 2000 games each). The val
file gets worse, as for the Lichess arms: it is self-play labelled. About 90M positions are in the 35% sample; this net used
56%.
