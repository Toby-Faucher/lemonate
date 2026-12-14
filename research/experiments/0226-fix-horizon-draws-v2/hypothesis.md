# Fix #226: horizon draws by rule, cheaply (v2 of #191), no stand pat in K+P stalemate

A cheaper version of #191: the repetition and 50-move draw checks at the horizon with a guard that costs about 0.1%
instead of +4.4% CPU per node; plus no stand-pat in a king-and-pawn stalemate position (F3, F27). E-core gate vs main:
bench nodes -10.5%, CPU per node +1.41%, time to depth -9.1% (a tree change, so the SPRT decides).

Bounds: [-3, 1], logistic Elo, pentanomial, 10+0.1, fastchess played on the Proxmox batch slot (machine proxmox,
static musl builds), budget 2000 games, base main 5b77efb against the change (302c34b).

Result: no verdict at the budget: -5.7 ± 8.8 Elo (95% interval -14.5 .. +3.1), LLR -0.94 of ±2.94 towards H0
(a regression of 3 Elo or more), ptnml [38, 219, 499, 226, 18], 517-550-933 W-L-D. Leaning negative; not merged.
Together with #191 (v1, +2.3 ± 7.8 on bawn over 3000 games) the horizon-draw idea shows no gain at 10+0.1.
