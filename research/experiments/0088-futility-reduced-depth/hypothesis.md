# Futility pruning on the LMR-reduced depth

Futility pruning of quiet moves used the node's full depth for its margin and its depth limit. It now uses
the depth the move would actually be searched at: node depth less its late-move reduction (computed once per
move and reused for the real LMR). A late move that will be searched shallowly is pruned on a smaller margin;
at reduced depth 0 the margin is 0 (prune when static_eval <= alpha). Nothing else changes (LMP, SEE pruning,
the check exemption). Standard in Stockfish-family engines; idea from a free-model research pass, built and
reviewed in a Room.

Bench (gate bench, depth 12): nodes 1,077,371 -> 891,535 (-17.2%). CPU per node +7.13% (95% CI +6.50 .. +7.76,
E-core gate, 16 pairs): the pruned nodes were cheap ones; time to depth is -11.2%. 312 lib tests pass.

Bounds: [0, 5], logistic Elo, pentanomial, 10+0.1, fastchess. Played on the Proxmox batch slot (machine
proxmox, both engines on it; static musl builds), not on bawn.

Result: H1 at 2884 games, +11.9 ± 7.8 Elo, LLR 2.96 (bound 2.94), ptnml [36, 337, 617, 396, 56].
Branch `exp/0088-futility-reduced-depth` (6ab5dd2), base main 15ff588.
