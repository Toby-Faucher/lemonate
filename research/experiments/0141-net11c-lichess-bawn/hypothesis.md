# net 11c: net 11b's data plus 10.7% Stockfish-scored Lichess positions (exp 0141)

Net 11b's recipe and data (older 120.94M positions plus 177.57M v2 positions; v3, `HIDDEN` = 512, net 9's recipe, 12
epochs) with eight shards of the Lichess evaluation database added: 32,077,107 positions that carry a Stockfish score
(centipawns x 0.94, clamped to +-4000) and no game result. The trainer (PR #272) fits a record with result byte 3 on
sigmoid(score / 400) alone, whatever `--wdl` says. The converter (`import-lichess-evals`, #272) dropped mates,
positions in check and positions whose best move is tactical, and deduped boards; each of its 64 shards is a uniform
random subset, shards 0-7 were used. 330,595,726 positions in all; 5176 s on 16 threads (2026-12-15 17:18-18:44).
The trained net is `nets/lemonate-1.nnue` (v3 header, hidden 512, 803,888 bytes); the recipe is
`research/nnue/nets/net11c.json`. The question: does external, engine-independent evaluation data help the net beyond
what the engine's own games give (the worry behind experiment 0142: self-play gains partly echo).

Fixed 1M validation file (`val-seed9999-1M.bin`, self-play labelled): net 11c val 0.007587 | val_result 0.073247; net 11b
0.007557 | 0.072800 (slightly worse there, which is expected for data that has no game result). Loader row bound: worst
half-row dot product 464,668,650 of 2,147,483,647.

Bounds: [0, 5], logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 3000 games; both sides main e511b62 (net 11b),
the candidate the same code with net 11c shipped. A first run on the Proxmox batch slot (0140) was stopped by the VM 110
guard at 1060 games (+7.9 ± 10.8, LLR 0.88) and redone on bawn as this experiment.

Result: H1 at 1068 games: +29.0 ± 12.9 Elo (95% interval about +16 .. +42), LLR 2.948 (bound 2.944), ptnml
[13, 103, 223, 172, 23], 330-241-497 W-L-D.
