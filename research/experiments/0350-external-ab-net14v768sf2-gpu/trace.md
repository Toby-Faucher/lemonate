## Summary

Net 14v768sf2, trained again on a free Kaggle T4 with the same data and recipe, is as good as the one trained on bawn: **+9.2 ± 11.0**
Elo by 2000 opening blocks (+9.2 ± 13.1 per game) over 4000 games each, with the pass mark at -8.0, and val 0.007050 with the mark
at 0.007082. Both marks pass, so the GPU trainer is the tool for wider nets. The embedded net stays as it is: the interval holds zero.

| net | val, val_result | training | positions/s |
|---|---|---|---|
| net 14v768sf2 (bawn, 16 threads) | 0.007012, 0.068741 | 15,226 s | 500k |
| GPU, amp (the one judged) | 0.007050, 0.068885 | 9,153 s | 835k |
| GPU, fp32 (control) | 0.007038, 0.068808 | 14,323 s | 534k |

## Tried

1. One Kaggle session with two T4s, one net on each; 40 shards in two private datasets, sha256 of every file checked in the job.
2. `bench/ext_ab.py 639e907 001ff7a` with seeds 20270401-04; the candidate is main plus the net file only. Raw results
   `ab-run*-seed*.json`, pooled over the runs in `pooled.json`. By blocks: +13.9, +4.6, +2.7, +15.5 (each about ±22).
3. The net file, scored by the engine on the 200,052 validation positions: 0.007067 (net 14v768sf2: 0.007029).

## Surprises

Both GPU nets end slightly above the CPU run's val (0.5% and 0.4%), fp32 as well as amp, so amp is not the main cause. The order of
the positions differs (shuffled within 40 shards on the GPU); that was not tested apart. The games do not show a loss from it.

Both sides are far above the anchor (+104 and +114): main has gained in search since exp 0338, where net 14v768sf2 was at +44.

## Cost

None in the engine (same architecture). 4.0 hours of a Kaggle session, of the 30 GPU hours a week; the amp net alone took 2.5.
