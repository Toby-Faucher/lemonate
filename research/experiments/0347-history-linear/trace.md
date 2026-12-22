## Summary

Accepted: **H1 at 218 games** (74-29-115), Elo **+72.8 ± 24.1**, LLR 2.78/2.77, ptnml [1, 8, 48, 49, 3], depth +0.12 ± 0.08 (cand 16.33, base 16.21), 7 minutes. One SPRT stopped at a very early crossing, so the estimate leans high.

Checked because the gain is so large: no forfeits, crashes or illegal moves in the 219 games, every opening played with both colours, the same clock use per move on both sides, and the diff between the two commits is the bonus, the penalty and the divisor only. `bench 12` goes from 1,019,616 to 802,750 nodes; the tree to depth 12 over 160 book positions is +5.6% ± 5.8. The 200, 10 and 8192 are first guesses, not tuned.
