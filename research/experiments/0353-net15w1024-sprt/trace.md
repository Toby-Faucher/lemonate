## Summary

H0 after 322 games: 74-88-160, **-15.1 ± 22.1** Elo, LLR -1.57 (bound -1.56). As set down before the games, this ends width 1024 at this
data size (762M positions). The embedded net stays.

## Tried

`bench/sprt.py start 0353-net15w1024 639e907 7f054ac`, SPRT [0, 10], alpha 0.05, beta 0.2, bawn, 10+0.1, run once. This was the second
look at net 15w1024, after exp 0351 missed its mark with +6.8 ± 10.9 against an outside opponent.

## Surprises

The SPRT was short, and beta is 0.2: a net that is truly 10 Elo stronger is turned down one time in five, and one 5 Elo stronger about
two times in three. So this says "not shown to be worth its cost", not "weaker". The estimate of a test that stopped early at a bound
is also too far from zero as a rule.

The wider net searches 0.17 ± 0.07 ply less deep at equal time, which is its +8.5% CPU per node.

## Next

More width needs more data first, or a cheaper first layer. Neither has been tried.
