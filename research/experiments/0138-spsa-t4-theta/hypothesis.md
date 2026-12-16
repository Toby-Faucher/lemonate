# SPSA t4: the tuned search constants on net 10e's main (exp 0138)

SPSA run t4 (`bench/spsa.py`, OpenBench schedule): all 26 tunables of `src/search/params.rs`, 14,000 games at 5+0.05
(7,000 iterations), 8 workers x 4 pairs, hash 16, the 20k-line book, seed 20261215, on a static `--features tune` build
of main a548901 (net 10e, 512 wide), played on the Proxmox batch slot (about 1,970 games/h, 0 time forfeits, 0 failed
batches). The theta moved little: plus against minus +0.4 Elo over the run; the largest moves were `MAT_SCALE_BASE`
700 to 630 (-1.74 c_end; the same move as in run t3, tuned on net 10a and 256 wide), `REVERSE_FUTILITY_MARGIN` 87 to 79
(-0.97), `PROBCUT_MARGIN` 211 to 217, `HISTORY_MALUS_MUL` 31 to 33 and `LMR_BASE` 11 to 14; the rest within 0.6 c_end. The
rounded theta (14 changes) was written into `params.rs` on main 2734b8b (net 11a2): branch `tune/spsa-t4`, ed23a23.

Bounds: [0, 5], logistic Elo, pentanomial, 10+0.1, fastchess on the Proxmox batch slot (static musl builds), budget
4000 games, base main 2734b8b against ed23a23.

Result: no verdict at the budget: +0.3 ± 5.9 Elo (95% interval -5.6 .. +6.2), LLR -1.22 of ±2.94, ptnml
[34, 460, 1020, 441, 45], 960-957-2083 W-L-D. The theta is level with the untuned constants and is not merged.
