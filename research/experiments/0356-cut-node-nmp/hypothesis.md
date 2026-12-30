# Null move pruning only at expected cut nodes (exp 0356)

Written on 2026-12-29, before the first game.

Null move pruning is tried at every non-PV node whose eval is at least beta. The search now tells apart the null-window nodes
expected to fail high (cut nodes) from those expected to fail low, with the usual assignment (the reduced scouts are cut nodes, a
full-depth scout flips the type, the first child of a PV node is PV). Try the null move at cut nodes only. The flag itself is a separate
commit that leaves `bench 12` unchanged.

Other engines measured a gain: tcheran +8.6 ± 5.0 (commit 8ee996bc), cinder +5.0 ± 3.0 (fdd96fb6), PZChessBot +4.0 ± 3.6 at 40+0.4
(f59d205f), icarus +2.6 ± 2.0 (5971a67b). 0126 used the same flag for reductions (-0.0 ± 8.0, before 0347); the gate was never tried.

H1: the gate is a gain of about 5 Elo. H0: it is not.

- **Test**: SPRT [0, 5], alpha 0.05, beta 0.2 (`bench/sprt.py`), bawn, 10+0.1, cap 16,000 games. Base: main when the match starts.
  [0, 5] because the published figures are +3 to +9, which [0, 10] usually rejects.
- **Run once.** H0 or the cap ends this. Cut-node reductions are a separate experiment.
- **Odds** (`bench/sprt.py power`): it passes 5% of the time if the true gain is 0, 36% at +2.5 and 80% at +5. About 7,400 to 8,300
  games, 4 to 4.5 hours; the cap is about 9 hours.

## Checks before the first game

0355 passed first, so this is measured on top of it (main plus 0355). Base `32e1898`, candidate `e6b4193`. `cargo test --release`, clippy,
fmt and caltrop pass. Tests show the null move is tried at a cut node and not at an all node.
`bench 12`: 881,220 -> 980,830 nodes (+11.3%). The flag commit alone (`92655d8`) keeps 881,220.
`bench/bench.py compare --no-wait` on a quiet machine (its own positions to depth 12): 879,508 -> 962,589 nodes, medians 398 ms and
444 ms (0.453 and 0.461 us per node). The flag commit alone, 16 runs each: the same nodes, 401 ms and 409 ms, about 2% slower
(ratio 95% CI 0.971 .. 0.995); the match carries that cost too.
