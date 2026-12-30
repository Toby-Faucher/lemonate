## Summary

Rejected: H0 at 1542 games (346-367-829), Elo **-4.7 ± 9.4**, LLR -1.56/2.77, ptnml [12, 190, 388, 169, 12], depth -0.33 ± 0.03 (cand 16.00,
base 16.34), 49 minutes. Measured on top of 0355: the base `32e1898` is the head of its pull request, the same tree as main after the
merge (`1695b71`).

`bench 12` goes from 881,220 to 980,830 nodes (+11.3%). The cut-node flag alone leaves the nodes unchanged and costs about 2% speed.
The result is for the two together.

## Dropped

Cut-node reductions, and a null move gate with a margin at other nodes, were not tried. The flag is not kept.
