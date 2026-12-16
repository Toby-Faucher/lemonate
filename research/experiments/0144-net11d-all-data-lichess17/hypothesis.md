# net 11d: all the data banked, with a 16.5% Lichess share (exp 0144)

Net 11c's architecture and recipe (v3, `HIDDEN` = 512, net 9's recipe) on more data: net 9's 120,944,067 older
positions, the 177,574,552 v2 positions of net 11b's seven sets, 46,453,666 newer v2 positions labelled by net 11b
(main e511b62: E-core run `v2-e3`, P-core run `v2-p2`, the Proxmox job and the node1/node3 jobs), and 17 Lichess
evaluation shards (68,157,572 score-only positions, 16.5% of the mix against net 11c's 9.7%): 413,129,857 positions,
10 epochs (4.13B samples), 4638 s on 16 threads (2026-12-15 23:00 to 2026-12-16 00:17). The trained net is
`nets/lemonate-1.nnue` (v3 header, hidden 512, 803,888 bytes); the recipe is `research/nnue/nets/net11d.json`.
Two things change at once (newer self-play data, a larger external share), so the result does not say which carries
it; the matched mixes of research/nnue/README.md ("Matched mixes") are the way to separate the share.

Fixed 1M validation file (`val-seed9999-1M.bin`, self-play labelled): net 11d val 0.007652 | val_result 0.073524; net
11c 0.007587 | 0.073247; net 11b 0.007557 | 0.072800 (each step with more score-only data is slightly worse there).
Loader row bound: worst half-row dot product 474,032,250 of 2,147,483,647.

Bounds: [0, 5], logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 3000 games; both sides main 43a04b7 (net 11c),
the candidate the same code with net 11d shipped. A first start (00:20) failed before any game (a stale worktree
blocked the checkout of the candidate branch) and was redone from a clean worktree at 00:22.

Result: H1 at 2180 games: +13.9 ± 8.6 Elo (95% interval about +5 .. +22), LLR 2.949 (bound 2.944), ptnml
[24, 232, 498, 305, 31], 630-543-1007 W-L-D. The reading was +21.5 ± 12.9 at 1004 games and +10.9 ± 9.0 at 2000.
