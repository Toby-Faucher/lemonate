## Summary

Inconclusive, stopped by hand after seed 1 of 4 (the lemonate ramp-down): seed 1 (20270301) is **-7.7 ± 25.4** (blocks -7.7 ± 22.2): net 14v768sf2
387-310-303 (+26.8 ± 18.0), net 14v768kb4f 373-318-309 (+19.1 ± 17.9). Speed (`bench.py check`, E-cores, base d870327): CPU time per node +1.39% and
+1.47% (the K=4 king-bucket refreshes), time to depth +2.3%.

## What was not a fair test

1. **5 epochs against 10.** The factoriser trainer is **3.9x slower** than a plain 768 net: epoch 1 of the first (10-epoch) run took 4,606 s at
   133k positions/s against about 1,200-1,500 s at 520k, so ten epochs would have taken 12.8 h. That run was stopped after epoch 1 (train 0.008518) and
   restarted with `--epochs 5` (the learning-rate steps scale with the run): 22,343 s, final train 0.007479.
2. Main moved: the net's data is the 16-shard mix of net 14v768sf, main is the 32-shard net 14v768sf2 (exp 0338), so even a full-epoch factoriser net
   would have started a little behind.

## Why it is slow, and what to do

Every position activates the shared block's rows (768 per perspective, one per piece), so all 16 trainer threads write the same gradient rows: the
update of the shared block is the likely hot spot (not profiled), and the active inputs per perspective double. Next steps, neither done: fix the
update (per-thread accumulation of the shared rows, or derive the shared block's gradient from the bucket rows' once per batch) or retest at full
epochs on a GPU trainer (catalog A-02/A-08). Seeds 2-4 were not run: they could not tell a 5-epoch net from a 10-epoch one, and cost 3.5 h of bawn.
