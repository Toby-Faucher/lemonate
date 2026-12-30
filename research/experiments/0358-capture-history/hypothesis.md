# Capture history on the 0347 bonus scale (exp 0358)

Written on 2026-12-29, before the first game.

Captures are ordered by MVV-LVA and SEE alone. Keep a capture history `[colour][piece][to][captured]` with the quiet history's bonus and
penalty (`200 * min(depth, 10)`, saturating at 16384): the cutoff capture earns the bonus, the captures searched before a cutoff that
did not raise alpha take the penalty. Use it twice:

- good captures are ordered by MVV-LVA plus history / 64 (at most +-256, where victims are 100 apart);
- SEE pruning skips a losing capture below `-(71 * depth + history / 96)` instead of `-71 * depth`.

Both divisors are first guesses in the proportion other engines use; neither is tuned.

0038 (-0.5 ± 8.7), 0062 (-14.4 ± 10.4) and 0084 (-1.3 ± 5.7) tried ordering only, before 0347 found that the history bonus was too
small for its scale to matter. Other engines measured: tcheran +7.2 ± 4.6 for capture history in SEE pruning (commit 86bdcad3) and
+14.0 ± 6.8 when picking moves; Arasan +12.5 ± 10.5 (1a42fa34).

H1: the two uses together are a gain. H0: they are not.

- **Test**: SPRT [0, 10], alpha 0.05, beta 0.2 (`bench/sprt.py`), bawn, 10+0.1, cap 16,000 games. Base: main when the match starts.
- **Run once.** H0 or the cap ends this form. No tuning of the divisors on a failed result.
- **Odds** (`bench/sprt.py power`): it passes 5% of the time if the true gain is 0, 36% at +5 and 80% at +10. About 1 to 1.5 hours.

## Checks before the first game

Base `8b6d8d8`, candidate `3712953`. `cargo test --release`, clippy, fmt and caltrop pass. Tests cover the bonus, the penalty, the ordering and the SEE threshold.
`bench 12`: 802,750 -> 1,032,580 (+28.6%) nodes. `bench/bench.py compare --no-wait` (its own positions to depth 12, 8 interleaved runs each):
824,902 -> 1,022,371 nodes, medians 403 ms and 489 ms (0.489 and 0.478 us per node).
Outside load during the timing was 2 to 4 CPUs (another VM's builds), so read time differences under a few percent as noise.
