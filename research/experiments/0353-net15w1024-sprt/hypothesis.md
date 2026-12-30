# Self-play SPRT: width 1024 against main's width 768 (exp 0353)

Written on 2026-12-29, before the first game.

This is a second look at the same net. Exp 0351 played net 15w1024 against an outside opponent and it missed its mark: +6.8 ± 10.9
Elo by opening blocks where +7.0 was asked. That result stands and none of its games count here.

H1: main with width 1024 and net 15w1024 is stronger than main (width 768, net 14v768sf2) in games between the two. H0: it is not, or
by too little to pay for +8.5% CPU per node.

- **Test**: SPRT [0, 10], alpha 0.05, beta 0.2, the default gain test (`bench/sprt.py`), bawn, 10+0.1, cap 16,000 games.
- **Base** `639e907`, **candidate** `7f054ac` (`HIDDEN` 1024 and the net file, nothing else), the pair of exp 0351.
- **Run once.** H0 or the cap ends width 1024 at this data size (762M positions). H1 allows a pull request that makes it the default.
- **Odds** (`bench/sprt.py power`): it passes 5% of the time if the true gain is 0, 36% at +5 and 80% at +10. A gain near +7, which is
  what exp 0351 measured, passes a bit more than half the time.
- It is played after exp 0352's games. If exp 0352 passes, whether the two are combined is decided first.
