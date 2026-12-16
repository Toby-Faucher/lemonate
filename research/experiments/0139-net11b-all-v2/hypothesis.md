# net 11b: net 11a2's recipe on all the data banked: older 121M plus 178M v2 positions (exp 0139)

The shipped architecture (v3, `HIDDEN` = 512, net 9's recipe: lr 0.001, wdl 0.25, batch 16384, random init) trained on
298,518,619 positions: net 9's 120,944,067 older ones plus 177,574,552 v2 positions (`--nodes 20000 --soft-nodes 1700
--resign-score 1000`) from seven sets: the E-core run `v2-e` (49.9M) and node1/node3 net-9 jobs (15.9M), labelled by
net 9; the E-core run `v2-e2` (26.4M), the P-core run `v2-p` (70.6M) and node1/node3 net-10e jobs (14.8M), labelled by
net 10e. 12 epochs (3.58B samples, 17% above net 11a2's 3.06B). Trained 2026-12-15 15:35-16:53 (4682 s) as the user
unit `lemonate-net11b`. The trained net is `nets/lemonate-1.nnue` (v3 header, hidden 512, 803,888 bytes); the recipe is
`research/nnue/nets/net11b.json`. Net 11a2 (experiment 0137) used 191M positions: this run adds 107M v2 positions
(mostly net-10e-labelled ones, which did not exist then) and drops two epochs.

Fixed 1M validation file (`val-seed9999-1M.bin`, older-style labels): net 11b val 0.007557 | val_result 0.072800;
net 11a2 0.007696 | 0.073000. Loader row bound: worst half-row dot product 475,787,925 of 2,147,483,647.

Bounds: [0, 10] (gain experiment), logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 3000 games; both sides
main c86a1e3 (net 11a2), the candidate the same code with net 11b shipped.

Result: H1 at 590 games: +30.1 ± 17.8 Elo (95% interval about +12.3 .. +47.9), LLR 2.948 (bound 2.944), ptnml
[9, 53, 127, 90, 16], 181-130-279 W-L-D.
