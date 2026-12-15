# NNUE net 10e: v3 inputs with a 512-wide first layer on net 9's data and recipe (exp 0133)

Net 10d's recipe (net 9's exact 120,944,067 positions, 25 epochs, lr 0.001, wdl 0.25, batch 16384, random init,
`--arch v3`, one king bucket) with the first layer widened once more, from 384 to 512 neurons per side:
`HIDDEN = 512`, a constant in `src/nnue/mod.rs` that the trainer follows. Trained 2026-12-15 03:41-04:47 on 16
threads (3953 s, slowed by builds and tests running on the same cores) as the user unit `lemonate-net10e`. The
trained net is `nets/lemonate-1.nnue` (v3 header, hidden 512, 803,888 bytes); the recipe is
`research/nnue/nets/net10e.json`.

Fixed 1M validation file (`val-seed9999-1M.bin`): net10e val 0.008111 | val_result 0.073555; net 10d 0.008153 |
0.073733 (same method, the matching trainer binary). The trainer's own held-out val is lower as well (0.008451
against 0.008476). Loader check (#267's output-row bound): the worst half-row dot product is 444,836,025 against
2,147,483,647.

Bounds: [0, 10] (gain experiment), logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 3000 games, base main
1ed0a6e (net 10d, 384 wide) against bba7e8d (HIDDEN = 512 and this net). The cost of the wider layer is inside the
result.

Result: H1 at 2740 games: +10.4 ± 8.4 Elo (95% interval about +2.0 .. +18.8), LLR 2.953 (bound 2.944), ptnml
[50, 315, 571, 371, 63], 808-726-1206 W-L-D. The reading was +18.4 ± 16.8 at 718 games, +9.4 ± 10.3 at 1740 and
+8.7 ± 8.8 at 2464, and the LLR crossed the bound by 0.009.
