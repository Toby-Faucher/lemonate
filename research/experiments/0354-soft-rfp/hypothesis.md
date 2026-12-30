# Softer reverse futility: return halfway between the eval and beta (exp 0354)

Written on 2026-12-29, before the first game.

When the static eval is far above beta at depth 1 to 6, reverse futility pruning cuts the node and returns the eval less the margin
(`static_eval - margin`). Nothing was searched, so that number is a guess, and at low margins (depth 1, improving: 35 cp) it is close
to the eval itself. Return `(static_eval + beta) / 2` instead. Which nodes are cut does not change; only the value the parent gets.

Other engines measured a gain for the same change: PZChessBot, from the same `eval - margin` form, +10.0 ± 5.7 (commit 7788f897);
Renegade, from the raw eval, +6.7 ± 3.4 (c49f3897). Experiments 0064, 0065 and 0107 changed the margin here, never the value.

H1: the change is at least a small gain. H0: it is not.

- **Test**: SPRT [0, 10], alpha 0.05, beta 0.2 (`bench/sprt.py`), bawn, 10+0.1, cap 16,000 games. Base: main when the match starts.
- **Run once.** H0 or the cap ends this form. No tuning of the blend on a failed result.
- **Scope**: reverse futility only. Quiescence stand pat and the main search's fail high are separate experiments.
- **Odds** (`bench/sprt.py power`): it passes 5% of the time if the true gain is 0, 36% at +5 and 80% at +10. About 1 to 1.5 hours.

## Checks before the first game

Base `8b6d8d8`, candidate `6159304`. `cargo test --release`, clippy, fmt and caltrop pass; a test asserts the returned value.
`bench 12`: 802,750 -> 1,009,963 nodes (+25.8%). `bench/bench.py compare` (its own positions to depth 12, 8 interleaved runs each):
824,902 -> 1,005,071 nodes (+21.8%) at the same time per node (377 ms and 454 ms).
