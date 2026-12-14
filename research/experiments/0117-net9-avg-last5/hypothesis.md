# NNUE net 9 recipe with --avg-last 5 (trainer flag, #228)

Net 9 (8 output buckets, 120.94M positions of net 8's set, 25 epochs) trained again with `--avg-last 5`: the exported weights are the mean of the last 5 epochs' float weights (checkpoint averaging before quantisation). Everything else as net 9. Trained on 16 P-core threads in about 22 min.

Bounds: [0, 10], logistic Elo, pentanomial, 10+0.1, fastchess played on the Proxmox batch slot (machine proxmox), budget 2500 games, base main a595eaf (net 9) against 8a84572 (same engine, this net).

Result: H0 at 528 games: -16.5 ± 16.7 Elo, LLR -2.95 (bound -2.94), ptnml [9, 67, 131, 54, 3], 123-148-257 W-L-D. Not merged.
