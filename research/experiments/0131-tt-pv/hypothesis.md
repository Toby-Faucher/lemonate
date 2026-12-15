# ttPv: a PV flag in the TT entry, and less LMR at nodes on or once on the PV (exp 0131)

Lemonate forgets that a position was on the principal variation once the PV moves on: a re-search, a later iteration or a transposition visits it as an ordinary null-window node and reduces its late moves as hard as anywhere else. Stockfish keeps a `ttPv` bit in each TT entry (inside the generation/bound byte). A node's `ttPv` is set when it is a PV node or its entry carries the bit; it is stored with every entry the node writes, a fail-low child of a `ttPv` node is stored with it too, and quiescence keeps the position's own bit. LMR reads it: master reduces `ttPv` nodes about 2.5 plies less, more on PV nodes and good TT entries.

Lemonate's packed slot has no spare bit (move 14, bound 2, depth 8, age 6, score 18, eval 16 = 64), so the age loses one bit (it now wraps at 32 searches, as Stockfish's 5-bit generation does) and bit 29 holds the flag; the slot stays 16 bytes and the entry count is unchanged. With the LMR term off, `bench 12` is node-identical to main (895,500): the narrower age changes nothing a search sees. The search keeps a per-ply `tt_pv` flag with Stockfish's rules above (a verification search keeps its node's flag; ProbCut's store carries it; the root entry written after each iteration is flagged). Late quiet moves of a `tt_pv` node are reduced `TT_PV_LMR` (1, a new tunable) ply less, never below 0.

Hypothesis: lines that were best once are the ones most likely to become best again, and reducing them less buys back accuracy where it decides the move, for a gain of at least 0 Elo. Stockfish's history: 2ead74d1 (ttPv) +0.4 STC / +2.0 LTC; 8a0af100 (more ttPv LMR) +0.3 / +2.1; master uses `ttPv` in three LMR terms, worth several Elo together. The gain grows with time control in Stockfish, so 10+0.1 may show less of it.

Bounds: [0, 10] (gain experiment), logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 3000 games. Built on main 09f2d48 (search identical to 1f94c7f); the match used main b4535a4 against 4099e5e (the change rebased on it).

bench 12 nodes: 895,500 -> 1,128,332.

Result: H0 at 364 games: -26.8 ± 20.4 Elo, LLR -2.96 (bound -2.94), ptnml [8, 50, 87, 36, 1], 80-108-176 W-L-D.
