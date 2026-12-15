# net 11a2: net 10e's architecture trained on the older 121M positions plus 70M v2 positions (exp 0137)

The shipped architecture (v3, `HIDDEN` = 512, net 9's recipe: lr 0.001, wdl 0.25, batch 16384, random init) trained on
more data: net 9's 120,944,067 older positions plus every v2 position banked at 08:25 (70,074,203: the E-core run
`v2-e` 49.88M labelled by net 9, node1 4.14M and node3 11.79M also net 9, and the first chunks of the E-core and P-core
runs `v2-e2` 2.45M and `v2-p` 1.82M, labelled by net 10e), 191,018,270 positions in all. v2 is the datagen setting
`--nodes 20000 --soft-nodes 1700 --resign-score 1000` (experiment 0135: 40M v2 positions beat 40M older ones by +54.4
Elo in this architecture; experiment 0136: 49.7M v2 positions alone lose to the 121M older ones by 65.5). 16 epochs
instead of 25, so that the number of training samples is the same as for net 10e (16 x 191M = 3.06B, 25 x 121M =
3.02B). Trained 2026-12-15 08:25-09:31 (3957 s) as the user unit `lemonate-net11a2`. The trained net is
`nets/lemonate-1.nnue` (v3 header, hidden 512, 803,888 bytes); the recipe is `research/nnue/nets/net11a2.json`.

Fixed 1M validation file (`val-seed9999-1M.bin`, older-style labels): net 11a2 val 0.007696 | val_result 0.073000;
net 10e 0.008111 | 0.073555 (same method). Loader row bound: worst half-row dot product 463,693,275 of 2,147,483,647.

Bounds: [0, 10] (gain experiment), logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 3000 games; both sides
main 0ae0124 (net 10e), the candidate the same code with net 11a2 shipped.

Result: H1 at 328 games: +57.7 ± 24.8 Elo (95% interval about +32.9 .. +82.5), LLR 2.954 (bound 2.944), ptnml
[4, 24, 63, 60, 13], 123-69-136 W-L-D.
