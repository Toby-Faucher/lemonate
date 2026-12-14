# Fix #206: SEE counts the en passant victim and the promotion

SEE removes the en passant victim and credits the promotion (a correctness fix, merged as #206 on the strength of this guard). Tested as a non-regression guard.

Bounds: [-3, 1], logistic Elo, pentanomial, 10+0.1, fastchess played on the Proxmox batch slot (machine proxmox), budget 1200 games, base main ba1422c against 5c24bc4.

Result: no verdict at the budget: +10.7 ± 11.3 Elo (95% interval -0.6 .. +22.0), LLR +1.38 of ±2.94 towards H1, ptnml [15, 120, 295, 153, 17], 336-299-565 W-L-D. No regression shown.
