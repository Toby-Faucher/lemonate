# Deeper/shallower LMR re-search: the full-depth re-search after a reduced scout moves by one ply with the scout's margin (exp 0128)

When a reduced LMR scout beats alpha, lemonate re-searches the move at exactly the full depth. Stockfish adjusts that depth from the scout's result (`doDeeperSearch` and `doShallowerSearch`). If the scout beat the best score so far by more than `LMR_DEEPER_MARGIN` (58, a new tunable), the move is probably the new best and is searched one ply deeper. If it beat it by less than `LMR_SHALLOWER_MARGIN` (8), it is a marginal improvement and is searched one ply shallower. When the adjusted depth is no deeper than the scout, the scout's result stands (in a PV node the full-window search still follows), as in Stockfish. With no scored move before it (every earlier move pruned), the depth is unchanged. The margins are Stockfish master's.

Hypothesis: the deeper search on clear improvements and the saved ply on marginal ones together gain at least 0 Elo. Stockfish's own history (each on top of the earlier ones):
- Smooth out doDeeperSearch (061f98a9, 2021): +1.4 Elo STC.
- Do more deeper LMR searches (a8330d5c, 2021): +1.8 STC, +1.7 LTC.
- Shallower search on a weak scout (219fa2f0, 2022): +1.0 STC, +2.2 LTC.
- doEvenDeeperSearch (98965c13, 2022): +0.8 STC.
- Refine deeper post-LMR searches (65e21505, 2023): +0.9 STC, +1.9 LTC.

The deeper and shallower parts together are worth roughly +3 to +5 in Stockfish.

Bounds: [0, 10] (gain experiment), logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 3000 games; the match used main b4535a4 against ee931b4 (the change rebased on it).

bench 12 nodes: 895,500 -> 903,761.

Result: H0 at 928 games: -8.2 ± 13.0 Elo, LLR -2.98 (bound -2.94), ptnml [11, 125, 213, 105, 10], 223-245-460 W-L-D.
