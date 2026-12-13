# Confirmation of 0088 (futility on the LMR-reduced depth) on bawn

0088 reached H1 (+11.9 ± 7.8, 2884 games) on the Proxmox batch slot, the first match played with
`sprt.py --runner batch`. This re-plays main before #179 (db3ace1) against the 0088 change on bawn's own
cores as a guard for the new runner: a non-regression test with bounds [-3, 1], budget 2000 games.

Result: +9.0 ± 9.4 Elo, LLR 1.72 (bounds ±2.94), ptnml [34, 218, 450, 258, 40], 564-512-924 W-L-D, no
verdict at the budget. The estimate agrees with the Proxmox result (+11.9); the lower end of the interval
(-0.4) is above the -3 regression bound. Candidate branch `search/futility-reduced-depth` (785f07f).
