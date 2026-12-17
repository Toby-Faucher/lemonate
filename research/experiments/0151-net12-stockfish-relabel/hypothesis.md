# net 12: net 11e's data with 50.7M positions relabelled by Stockfish (exp 0151)

Net 11e's data (older 120.9M, all v2 data banked at 2026-12-16 11:56, 18 Lichess shards) and net 11d's recipe (v3,
`HIDDEN` = 512, lr 0.001, wdl 0.25, batch 16384, random init, 10 epochs), except that 50,715,481 of the v2 positions are
relabelled by Stockfish 15.1 (`relabel-stockfish`, #279: `go nodes 5000`, score = round(cp x 0.94), best-move-capture,
check, dead-draw and mate positions dropped; side-to-move-relative boards given to Stockfish as White to move without
castling or en passant). The relabelled rows are score-only (result byte 3), like the Lichess ones, and REPLACE the
originals: `research/nnue/build_mixr.py` writes the v2 chunk files without the rows whose board is in the relabelled set
(52,670,953 rows removed, 3.9% more than were relabelled because a board that repeats inside one file loses every
copy). 469,752,096 positions in all (225.9M v2 kept, 120.9M older, 72.2M Lichess = 15.4%, 50.7M relabelled = 10.8%),
6052 s on 16 threads (2026-12-16 17:58-19:39). The question: does a label from an engine that is not lemonate, on
exactly the positions lemonate searches, beat lemonate's own label (the echo of self-generated data)?

Fixed 1M validation file (self-play labelled, so it cannot reward the Stockfish rows): net 12 0.007786 | val_result
0.074425; net 11d 0.007652 | 0.073524; net 11e 0.007605 | 0.073396.

Bounds [0, 5], logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 3000 games; base main 4977c6a (net 11d), the
candidate the same code with net 12 shipped.

Result: H1 at 1154 games: +25.0 ± 11.8 Elo, LLR 2.95 (bound 2.944), ptnml [15, 101, 264, 180, 17], 344-261-549 W-L-D.
External A/B (experiment 0152): +30.4 ± 17.9 against Stockfish 2700, 2000 games each.
