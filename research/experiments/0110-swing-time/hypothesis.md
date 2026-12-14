# Soft time limit scaled by the root score swing (#233, exp 0110)

More time after a root score swing of at least SWING_CP (50 cp) from the previous move (soft limit x1.3), less after 3 calm moves (x0.9); the base budget is untouched. Tunables SWING_*/CALM_*. Bench nodes equal main (time management only).

Bounds: [0, 10], logistic Elo, pentanomial, 10+0.1, fastchess played on the Proxmox batch slot (machine proxmox), budget 2500 games, base main 8ac3744 against e77f6c8.

Result: H0 at 914 games: -7.6 ± 12.8 Elo, LLR -2.96 (bound -2.94), ptnml [14, 112, 216, 110, 5], 206-226-482 W-L-D. No gain; not merged.
