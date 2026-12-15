## Summary

net 10a's recipe with `HIDDEN = 384`; H1 at 434 games, +36.1 ± 19.3 Elo.

## Tried

1. Trained net10d from scratch with `--arch v3` and the 384-wide trainer (one constant changed).
2. Scored it on the fixed 1M val file: better than net 10a on val (0.9%) and val_result (0.27%).
3. SPRT [0, 10] on bawn against main with net 10a: H1 after 434 games.
4. The lib tests that build headerless v1 nets or use the v1 fixture now say `V1_HIDDEN` where they meant the v1
   width (the fixture is 256 wide); the golden hashes of the default trainer run were regenerated (the width is part
   of every file).

## Surprises

The 2-bucket and 4-bucket nets overfit this data and the wider layer does not, at the same position count; why is
not established here. The 95% interval (+16.8 .. +55.4) is wide, and 434 games is a short match: a longer
confirmation is the follow-up.
