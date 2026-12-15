## Summary

Net 10e's architecture with 191M training positions (older 121M plus v2 70M): +57.7 Elo over net 10e (H1 at 328 games).

## Tried

1. Snapshots of the five v2 sets as symlink directories (`mix-v2e`, `mix-v2e2`, `mix-v2p`, `mix-n1`, `mix-n3`), trained
   with the seven older data directories of net 9, 16 epochs, 16 threads.
2. Scored it on the fixed 1M val file: 5.1% better than net 10e on val, 0.75% on val_result.
3. SPRT [0, 10] on bawn against main with net 10e: H1 after 328 games.

## Surprises

The gain is far larger than any architecture step of this night (net 10e over net 10d: +10.4). The data amount and the
v2 settings are mixed in this run: 0135 and 0136 say that v2 positions are worth more than older ones per position
and that quantity still dominates, but not how much of the +57.7 each part carries. The labeller of 4.3M of the 70M v2
positions is net 10e, and of the rest net 9; that is not separated either.
