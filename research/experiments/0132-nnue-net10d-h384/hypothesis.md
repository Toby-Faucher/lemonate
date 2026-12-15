# NNUE net 10d: v3 inputs with a 384-wide first layer on net 9's data and recipe (exp 0132)

Net 10a's recipe (net 9's exact 120,944,067 positions, 25 epochs, lr 0.001, wdl 0.25, batch 16384, random init,
`--arch v3`, one king bucket) with the first layer widened from 256 to 384 neurons per side: `HIDDEN = 384`, a
constant in `src/nnue/mod.rs` that the trainer follows. The only earlier width test (net 512a, 54.2M positions,
0056) lost; this one has 121M positions. Trained 2026-12-15 02:33-03:22 on 16 threads (2934 s) as the user unit
`lemonate-net10d`. The trained net is `nets/lemonate-1.nnue` (v3 header, hidden 384, 602,928 bytes); the recipe is
`research/nnue/nets/net10d.json`.

Fixed 1M validation file (`val-seed9999-1M.bin`): net10d val 0.008153 | val_result 0.073733; net 10a 0.008227 |
0.073931 (same method, the matching trainer binary). The trainer's own held-out val is also lower (0.008476 against
0.008514), unlike the 2- and 4-king-bucket nets, which overfit.

Bounds: [0, 10] (gain experiment), logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 3000 games, base main
b4535a4 (net 10a, 256 wide) against 7db4df7 (HIDDEN = 384 and this net). The cost of the wider layer is inside the
result.

Result: H1 at 434 games: +36.1 ± 19.3 Elo (95% interval about +16.8 .. +55.4), LLR 2.99 (bound 2.94), ptnml
[5, 32, 102, 69, 9], 143-98-193 W-L-D.

E-core speed gate (datagen paused, vs main b4535a4, 8 rounds): bench 12 nodes 871,041 -> 783,466 (-10.1%), CPU per
node +3.19% (95% CI +2.32 .. +4.07), time to depth -7.0%. A tree change, so the per-node figure is information and
time to depth and the SPRT decide.
