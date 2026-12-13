## Summary

LMR reduction minus one in PV nodes and plus one when the hash move is a capture, clamped at 0.

## Tried

1. Lib tests: 312 pass; Codex review found no bug.
2. SPRT at 3000 games: -0.2 ± 7.8 Elo, LLR -0.86 (neither bound near).

## Surprises

Bench nodes rose 27%, yet the match is level. Bawn's load was 25-32 for part of the match (rooms building), which adds noise but does not bias a same-machine A/B.
