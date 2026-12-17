# net 11e: all the data banked since net 11d, with a 15.3% Lichess share (exp 0150)

Net 11d's recipe (v3, `HIDDEN` = 512, lr 0.001, wdl 0.25, batch 16384, random init, 10 epochs) on every position banked at
2026-12-16 11:56: the older 120.9M, all v2 data (net 9, net 10e and net 11b labelled, including what the E-cores, the
P-cores gated behind the trainer, the Proxmox job and the node1/node3 jobs added since net 11d's snapshot) and 18
Lichess shards (72.2M score-only positions, 15.3%, shards 0-17; net 11d used 0-16): 471,707,568 positions, 6119 s on 16
threads (2026-12-16 11:56-13:38). The question: do the roughly 58M extra v2 positions and one more Lichess shard move
net 11d.

Fixed 1M validation file (self-play labelled): net 11e 0.007605 | val_result 0.073396; net 11d 0.007652 | 0.073524.

Bounds [0, 5], logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 3000 games; base main 4977c6a (net 11d), the
candidate the same code with net 11e shipped.

Result: stopped at the budget, 3000 games: +4.4 ± 7.6 Elo, LLR 0.64 (bounds -2.94 / 2.94), ptnml [43, 357, 672, 375, 53],
805-767-1428 W-L-D. No verdict. No external A/B was run: the self-play result does not pass.
