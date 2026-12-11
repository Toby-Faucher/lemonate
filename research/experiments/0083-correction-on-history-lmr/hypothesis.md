# Confirmation: correction history (0082) on top of history LMR (0080)

0080 (history LMR, #164) and 0082 (correction history, #165) were each measured against the same
main and both touch `src/search/mod.rs`. After #164 merged, #165 was rebased onto it (c411300) and
played against that main to check that the two gains combine.

Bounds: [0, 5], logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 2000 games.

Result: accepted, H1 after 1486 games: +20.1 ± 10.7 Elo, LLR 2.95, ptnml [15, 154, 338, 202, 34].
The correction history gains on top of history LMR as it did alone (0082: +12.1 ± 7.9).
