# net 13: net 12's recipe with 79.9M Stockfish-relabelled positions instead of 50.7M (exp 0153)

Net 12's recipe and mix (experiment 0151: v3, `HIDDEN` = 512, lr 0.001, wdl 0.25, batch 16384, random init, 10 epochs, the
c86a1e3 trainer; older 120.9M, every v2 chunk file, 18 Lichess shards) with every Stockfish-relabelled position banked at
2026-12-17 01:05: 79,917,509 (`relabel-stockfish`, `go nodes 5000`, a 35% sample of the v2 positions; net 12 had 50,715,481).
As for net 12 the original rows of the relabelled boards are removed from the v2 chunk files (`research/nnue/build_mixr.py`:
82,994,752 rows, 3.9% more than were relabelled), so a relabelled board is seen once, with Stockfish's label.
468,630,325 positions in all (195.6M v2 kept, 120.9M older, 72.2M Lichess = 15.4%, 79.9M relabelled = 17.1%), 6756 s on 16
threads (2026-12-17 01:05-02:58). The question: does a larger relabelled share keep paying? (Net 12: +25.0 at 10.8%.)

Fixed 1M validation file (self-play labelled, so it cannot reward the Stockfish rows): net 13 0.008005 | val_result
0.075177; net 12 0.007786 | 0.074425; net 11d 0.007652 | 0.073524.

Bounds [0, 10], alpha 0.05, beta 0.2, logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 3000 games; base main
9241f04 (net 12 with #289, #301, #209), the candidate the same code with net 13 shipped (30f61bc). Both sides carry the
search changes merged since net 12, so the match isolates the net.

Result: H1 at 1068 games: +16.3 ± 12.3 Elo, LLR 2.85 (bound 2.77), ptnml [12, 108, 250, 146, 18], 275-225-568 W-L-D; mean
search depth delta +0.03 ± 0.04 (cand 16.02, base 15.99).
