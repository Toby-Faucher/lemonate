# net 11a: the shipped architecture trained on 49.7M v2 positions only, against net 10e (exp 0136)

After the data A/B (0135: 40M v2 positions beat 40M older ones by +54.4), does a net trained on the v2 data alone
beat the shipped net 10e, which was trained on 120.9M older positions (net 9's set)? net 11a: v3, `HIDDEN` = 512, net
9's recipe (25 epochs, lr 0.001, wdl 0.25, batch 16384, random init), data = a snapshot of the E-core v2 run (`v2-e`,
net-9 labeller, `--nodes 20000 --soft-nodes 1700 --resign-score 1000`): 49,724,518 positions in 2829 chunks, trained
2026-12-15 07:39-08:15 (2156 s).

Fixed 1M validation file (`val-seed9999-1M.bin`, older-style labels): net 11a val 0.008221 | val_result 0.073910;
net 10e 0.008111 | 0.073555. Loader row bound: worst half-row dot product 404,845,650.

Bounds: [0, 10] (gain experiment), logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 3000 games; both sides
main 0ae0124 (net 10e) against the same code with net 11a as the shipped net.

Result: H0 at 204 games: -65.5 ± 31.8 Elo, LLR -2.96 (bound -2.94), ptnml [13, 29, 43, 17, 0], 37-75-92 W-L-D.
