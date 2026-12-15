# NNUE net 10a: v3 inputs (king mirroring) on net 9's data and recipe (exp 0125)

Net 9's exact 120,944,067 positions and recipe (25 epochs, lr 0.001, wdl 0.25, batch 16384, random init), with the
input feature set changed to v3 (#253, idea i-p16): each perspective's board is mirrored so its king is on files a-d;
one king bucket (K = 1), so the net file is
401,968 bytes like net 9. Trained 2026-12-14 19:15-19:50 on 16 threads (2105 s) with the #253 branch's trainer. The
trained net is `nets/lemonate-1.nnue`; the recipe is `research/nnue/nets/net10a.json`.

Fixed 1M validation file (`val-seed9999-1M.bin`): net10a val 0.008227 | val_result 0.073931; net 9 0.008220 |
0.074301 (same trainer binary, same file).

Bounds: [0, 10] (gain experiment), logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 3000 games, base main
19e3162 (net 9) against e745325 (the #253 branch rebased on 19e3162 with net10a shipped; the trainer file of that
branch was main's, which does not affect the engine). v3 costs about 1% CPU per node (E-core gates +0.91% and
+1.10% on identical nodes, with net 9), and that cost is inside the result.

Result: H1 at 2942 games: +10.0 ± 8.0 Elo (95% interval about +2.0 .. +18.0), LLR 2.99 (bound 2.94), ptnml
[57, 324, 634, 389, 67], 898-813-1231 W-L-D.
