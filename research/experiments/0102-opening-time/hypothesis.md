# Opening-time budget (#207, exp 0102)

The soft time budget for a move is cut by about 2.4x at a full clock (10+5: soft limit 32.7 s -> 13 s from
move 13; 10+0.1: 0.55 s -> 0.23 s), to spend time where a game is decided (middlegame, endgame) instead of the
opening. A large change to every game's time use; head e2a095d on main 3dd0471.

Bounds: [0, 10] (gain experiment), logistic Elo, pentanomial, 10+0.1, fastchess on bawn, budget 3000 games.

Result: H0 at 270 games: -74.5 ± 29.1 Elo, LLR -2.95 (bound -2.94), ptnml [16, 49, 50, 16, 4],
53-110-107 W-L-D. The engine is much weaker with the smaller budget at 10+0.1; not merged. A middle
variant (about rem/25 with the same opening ramp) and a longer TC (60+0.6) were not run.
