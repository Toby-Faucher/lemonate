# King-bucket factoriser: net 14v768kb4f against main, external A/B (exp 0337)

Catalog C-31. `nnue-trainer --arch v4 --king-buckets 4 --factoriser` (PR #334): a shared block of 768 inputs under the 4 king buckets, the buckets
starting at zero, the shared block summed into each bucket when the net is written (a plain K=4 v4 file, the engine unchanged). K=2 and K=4 had
overfit on v3-512 (net10b/c); the factoriser is the usual cure. Recipe: net 14v768sf's (net 13 data plus 16 remapped Stockfish shards, v4, width
768, random init) with `--king-buckets 4 --factoriser`. External A/B against main `d870327` (net 14v768sf2: 10 epochs, 32 shards) at
Stockfish 15.1 `UCI_Elo` 2700, 1000 games per side per seed, `bench/ext_ab.py`, seeds 20270301-04 planned.
