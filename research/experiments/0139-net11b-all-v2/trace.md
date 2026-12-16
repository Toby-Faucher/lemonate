## Summary

All the data banked by the datagen run of this night (older 121M plus v2 178M): +30.1 Elo over net 11a2 (H1 at 590
games).

## Tried

1. Snapshots of the seven v2 sets as symlink directories (`mixb-*`), trained with the seven older data directories of
   net 9, 12 epochs, 16 threads.
2. Scored it on the fixed 1M val file: 1.8% better than net 11a2 on val, 0.27% on val_result.
3. SPRT [0, 10] on bawn against main with net 11a2: H1 after 590 games. A first start (16:53) failed because the
   candidate branch did not exist in that worktree; no games were played by it, and the match was redone at 16:59.

## Surprises

A further +30 from 1.55x the positions (298M against 191M) and a larger share of net-10e-labelled ones; the amount of
data, the labeller and the share of P-core positions are mixed here and not separated. The data/gain relation is
steep still: net 10e (121M older) to net 11a2 (191M) was +57.7, net 11a2 to net 11b (298M) is +30.1.
