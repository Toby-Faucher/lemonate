# Transposition table with 3 slots per bucket (exp 0357)

Written on 2026-12-29, before the first game.

The table has one slot per index, so a new position evicts whatever last hashed there, however deep. Group the slots in threes: a
position may be in any slot of its bucket, and a full bucket drops the entry worth least (its depth, less 8 plies for each search
since it was written). A position's own slot is still not overwritten by a shallower result of the same search, and quiescence still
never evicts a deeper entry of the search. The number of slots and the memory are what they were, so the match measures the
bucketing and the replacement rule alone. A bucket is 48 bytes, so half of them straddle two cache lines.

Other engines measured a gain: tcheran +10.6 ± 5.6 (commit 02392380), Renegade +8.9 ± 4.3 (499dc518), PZChessBot +6.4 ± 4.2
(8ecac9f8), icarus +4.5 ± 3.3 (3668992f), cinder +3.1 ± 2.1 (2ee89e79). 0055 tried 4 slots before NNUE: -2.0 ± 7.5. A later branch
(`exp/0348-tt-clusters`, 4 slots and the whole `Hash`) was built and never played.

H1: buckets are a gain. H0: they are not, or too small to pay for their cost.

- **Test**: SPRT [0, 10], alpha 0.05, beta 0.2 (`bench/sprt.py`), bawn, 10+0.1, cap 16,000 games. Base: main when the match starts.
- **Long time control**: if that ends in H1, or ends without it at an estimate of +4 or more, one more SPRT [0, 10] at 60+0.6 (the
  table fills more there), cap 4,000 games. It does not replace the first result.
- **Run once** each. No tuning of the bucket size or the age weight on a failed result.
- **Odds** (`bench/sprt.py power`): it passes 5% of the time if the true gain is 0, 36% at +5 and 80% at +10. About 1 to 1.5 hours;
  the 60+0.6 match about 6 to 13 hours.

## Checks before the first game

Base `8b6d8d8`, candidate `62a2277`. `cargo test --release`, clippy, fmt and caltrop pass. Tests cover the bucket choice and the replacement rule.
`bench 12`: 802,750 -> 810,124 (+0.9%) nodes. `bench/bench.py compare --no-wait` (its own positions to depth 12, 8 interleaved runs each):
824,902 -> 907,138 nodes, medians 405 ms and 457 ms (0.491 and 0.504 us per node).
Outside load during the timing was 2 to 4 CPUs (another VM's builds), so read time differences under a few percent as noise.
