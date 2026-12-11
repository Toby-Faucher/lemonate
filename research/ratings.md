# Absolute ratings

Main against Stockfish 15.1 at fixed `UCI_Elo` (`bench/elo.py`, rows in `bench/elo.jsonl`): 100 games per
anchor at 10+0.1 on the research book, fastchess on bawn. The scale is Stockfish's `UCI_Elo`, not
CCRL or FIDE; one 400-game gauntlet is good to about ±45, so only differences above ~50 mean anything.

| date (UTC) | main | rating | anchors (W-L-D per 100 games) | since the last row |
|---|---|---|---|---|
| 2026-11-29 | f625e7b (net 5) | 2328 ± 40 | 1800 99-1-0, 2100 71-18-11, 2400 17-59-24, 2700 9-69-22 | |
| 2026-11-30 | c619c4c (net 7) | 2338 ± 43 | 1800 98-2-0, 2100 73-22-5, 2400 24-49-27, 2700 10-77-13 | nets 6 and 7 (+43, +38 in self-play) |
| 2026-12-10 | ff5ab6b | 2382 ± 45 | 1800 95-5-0, 2100 74-16-10, 2400 34-47-19, 2700 10-62-28 | SPSA search tune (+39), ProbCut fix (+26.5), speed work, SMP stop |
| 2026-12-11 | 3988a37 | **2371 ± 43** | 1800 96-4-0, 2100 75-14-11, 2400 28-51-21, 2700 12-66-22 | history LMR in 1/1024 ply (+13.0), correction history (+12.1; +20.1 combined) |

2026-12-10: no game lost on time (360 adjudicated, 40 played out). +45 over the net 7 row and +54
over the net 5 row, inside one error bar of each; the 2400 anchor moved most (24 to 34 wins). As
before, self-play gains (+65 together since net 7) show up smaller against Stockfish.

2026-12-11: no game lost on time (359 adjudicated, 41 played out). -11 against ff5ab6b although
history LMR (+13.0) and correction history (+12.1, +20.1 on top of it) passed SPRTs in between:
well inside the ±45 noise of either gauntlet (the 2700 anchor went 10 to 12 wins, 2400 went 34 to
28). Two 400-game gauntlets cannot resolve a ~30-point change; self-play SPRTs are the measure of
that. +33 over the net 7 row.
