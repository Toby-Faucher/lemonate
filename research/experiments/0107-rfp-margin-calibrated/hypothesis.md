# Reverse futility margin 100 + 45 * depth (#214, exp 0107)

The reverse futility margin is now 100 + 45 * depth (PR #214, a recalibrated margin). Bench nodes +19% on the builder's base; the E-core gate vs main: nodes +1.4%, CPU per node +1.53%, time to depth +2.4%.

Bounds: [0, 10], logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 3000 games, base main 6254263 against 464db7a.

Result: H0 at 1162 games: -5.1 ± 11.3 Elo, LLR -3.00 (bound -2.94), ptnml [10, 154, 271, 135, 11], 316-333-513 W-L-D. No gain; not merged.
