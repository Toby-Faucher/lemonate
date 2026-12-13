## Summary

History pruning of quiets at depth <= 3, margin 192 per ply, chosen from a measured score distribution.

## Tried

1. Lib tests: 312 pass; a Codex review of the first version found only that the mate-score guard mirrors LMP (intended).
2. Margin measurement: histogram of the pruning score at depths 1-3 in a game-like run (see hypothesis.md).
3. SPRT at 4000 games on the Proxmox slot: +4.1 ± 6.4 Elo, LLR 0.75.

## Surprises

The running estimate stayed between +1 and +9 the whole match and LLR never passed +1.5, so more games (about 8000 at this effect) or a retuned margin (128 or 256, since the effect is small and the prune rate is the main knob) would be the next steps. Not run: SPSA of HIST_PRUNE_MARGIN.
