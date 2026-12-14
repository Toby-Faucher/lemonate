## Summary

Gain experiment on the Proxmox batch slot; rejected (H0) after 688 games.

## Tried

1. Lib tests and bench 12 by the builder; rebased on main 5eec48e by the lead before the run.
2. SPRT [0, 10] on Proxmox: H0 at 688 games, -11.1 ± 14.4 Elo.

## Surprises

The bench node count rose 15%, so the change does make the search visit more nodes; the match shows no gain from
them.
