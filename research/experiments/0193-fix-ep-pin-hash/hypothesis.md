# Fix #193: en passant pin hash (F10)

A correctness fix for the position hash when an en passant capture is blocked by a pin (F10; the mechanism is described in PR #193; perft passes). Tested as a non-regression guard.

Bounds: [-3, 1], logistic Elo, pentanomial, 10+0.1, fastchess played on the Proxmox batch slot (machine proxmox, static musl builds), budget 2000 games, base main c8519ac against the fix (410bf64).

Result: no verdict at the budget: +0.9 ± 8.7 Elo (95% interval -7.8 .. +9.6), LLR +0.38 of ±2.94 towards H1, ptnml [24, 224, 501, 225, 26], 555-550-895 W-L-D. Level; no regression shown.
