# Data A/B: 40M positions of v2 datagen against 40M of the older v1 data, same net and recipe (exp 0135)

Question: are positions made with the v2 datagen settings (`--nodes 20000 --soft-nodes 1700 --resign-score 1000`,
by the net 9 engine, main fb60ab4) worth as much as the older data (5000 nodes, by the net 7 engine)? Two nets of
the shipped architecture (v3, `HIDDEN` = 512, net 9's recipe: 25 epochs, lr 0.001, wdl 0.25, batch 16384, random
init), identical but for the data: 40,012,679 positions of net 8's new data (`batch8p`, the older settings) and
40,008,159 positions, the first chunks of the v2 E-core run (`v2-e`, seed 9201).

Confound: the two sets also differ in the net that produced them (net 7 against net 9), not only in the node
settings; the comparison is "v2 data against the data we had", which is the choice that matters.

Fixed 1M validation file (`val-seed9999-1M.bin`, v1-style labels, which if anything favour the older data): v1-trained
val 0.009167 | val_result 0.074604; v2-trained 0.008440 | 0.074259.

Bounds: [0, 5], logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 4000 games; both sides are main 0ae0124
with the net swapped (`nets/lemonate-1.nnue`), base the v1-trained net, candidate the v2-trained net.

Result: H1 at 650 games: +54.4 ± 17.9 Elo (95% interval about +36.5 .. +72.3), LLR 2.95 (bound 2.94), ptnml
[6, 56, 124, 109, 30], 252-151-247 W-L-D.
