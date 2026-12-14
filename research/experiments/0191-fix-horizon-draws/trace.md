## Summary

Non-regression guard for #191, a correctness fix that adds 4.7% nodes and about 9% time to depth.

## Tried

1. E-core speed gate against main: nodes +4.7%, CPU/node +4.38% (CI +3.91..+4.84), time to depth +9.0%.
2. SPRT [-3, 1] at 3000 games: +2.3 ± 7.8 Elo, LLR +0.84.

## Surprises

Despite the 9% time-to-depth cost the match is level to slightly positive, so the fix does not hurt at 10+0.1; a longer game would hide the cost even more. More games (about 2000) would be needed to reach the bound.
