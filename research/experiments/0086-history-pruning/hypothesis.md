# History pruning of quiet moves at shallow depth

At depth <= 3 in non-PV, not-in-check nodes, a quiet move (never the first, never a check) is skipped when its
combined history score (history table plus the two continuation rows, `quiet_history_score`) is below
`-HIST_PRUNE_MARGIN * depth`. New SPSA rows `HIST_PRUNE_MARGIN` and `HIST_PRUNE_MAX_DEPTH`. Never tried before
(catalog: no history pruning). The margin was measured, not guessed: in a game-like run (40 plies, history kept
between searches) a margin of 192 per ply prunes about 10% of the eligible quiet moves (about 4% at 256, 2% at
330); a bench with cleared history prunes almost nothing at any margin of 256 or more, so the first guess of
256 would have been invisible there.

Bounds: [0, 5], logistic Elo, pentanomial, 10+0.1, fastchess, played on the Proxmox batch slot (machine
proxmox) against main 341fa90 (with 0088), budget 4000 games.

Result: no verdict at the budget, +4.1 ± 6.4 Elo, LLR 0.75 (bounds ±2.94), ptnml [57, 440, 969, 467, 67].
Positive but not proven; not merged. Branch `exp/0086-history-pruning` (87f9b67).
