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
| 2026-12-14 | 1f94c7f (net 10a) | **2515 ± 42** | 2100 84-6-10, 2400 34-44-22, 2700 17-54-29, 2850 18-57-25 | net 8 (+13.6), futility on the reduced depth (+11.9), material scaling, discrepancy LMR (+14.7), net 9 buckets (+19.3), net 10a v3 inputs (+10.0), movegen speed work |
| 2026-12-15 | 1ed0a6e (net 10d) | **2634 ± 45** | 2700 26-56-18, 2850 11-55-34 (200 games, not 400) | net 10d: 384-wide first layer (+36.1 in self-play), SIMD NNUE kernels (nps-neutral on native), PEXT slider lookups and i16 continuation history (-0.9% CPU per node) |
| 2026-12-15 | 0ae0124 (net 10e) | **2593 ± 42** | 2100 87-6-7, 2400 47-30-23, 2700 24-42-34, 2850 24-57-19 | net 10e: 512-wide first layer (+10.4 in self-play) |
| 2026-12-15 | 589763a (net 11a2) | **2606 ± 41** | 2100 91-4-5, 2400 44-29-27, 2700 20-49-31, 2850 28-45-27 | net 11a2: net 10e's architecture trained on 191M positions, 70M of them from the v2 datagen (+57.7 in self-play) |
| 2026-12-15 | e511b62 (net 11b) | **2610 ± 41** | 2100 87-6-7, 2400 49-24-27, 2700 29-46-25, 2850 20-50-30 | net 11b: all banked data, older 121M + v2 178M positions (+30.1 in self-play) |
| 2026-12-17 | 82383cc (net 13) | **2703 ± 42** | 2100 93-3-4, 2400 58-22-20, 2700 37-39-24, 2850 35-34-31 | net 13: 79.9M Stockfish-relabelled positions (net 12: +25.0 in self-play, net 13 +16.3 over it), pawn history (#289 +10.2), capture margin (#209 +8.4), faster NNUE output layer (#301), the F27 + F3 correctness fixes (#305) |
| 2026-12-18 | 6f28047 (net 14h) | **2690 ± 39** | 2100 94-2-4, 2400 62-16-22, 2700 27-36-37, 2850 28-41-31 | net 14h: net 13's data with the v4 dense head (external A/B +5.0 ± 12.6, 4 seeds); the only engine change since the net 13 row (the rest is tooling and records) |

2026-12-10: no game lost on time (360 adjudicated, 40 played out). +45 over the net 7 row and +54
over the net 5 row, inside one error bar of each; the 2400 anchor moved most (24 to 34 wins). As
before, self-play gains (+65 together since net 7) show up smaller against Stockfish.

2026-12-11: no game lost on time (359 adjudicated, 41 played out). -11 against ff5ab6b although
history LMR (+13.0) and correction history (+12.1, +20.1 on top of it) passed SPRTs in between:
well inside the ±45 noise of either gauntlet (the 2700 anchor went 10 to 12 wins, 2400 went 34 to
28). Two 400-game gauntlets cannot resolve a ~30-point change; self-play SPRTs are the measure of
that. +33 over the net 7 row.

2026-12-14: +144 over the 3988a37 row (error of the difference about ±60), the first row with net 10a and the
first against the 2850 anchor (the top of Stockfish 15.1's `UCI_Elo` range), which replaces the 1800 anchor that
had stopped telling anything (96-4-0). Anchors 2100, 2400, 2700 and 2850, 100 games each at 10+0.1, fastchess on
bawn; 60 commits since the last row. The gauntlet is the yardstick for the goal of reaching Magnus level: at 2700 the engine scores 17-54-29 and at 2850
18-57-25, so the fit puts it about 335 points below the 2850 anchor.

2026-12-15: +119 over the 1f94c7f row (error of the difference about ±62), the first row with net 10d. Only the two
top anchors (2700 and 2850), 100 games each at 10+0.1, 200 games in all, because the 2100 and 2400 anchors had stopped
telling much; the error bar is the same as a 400-game run's since the high anchors carry the information, but the
anchor set differs from every earlier row, so differences between rows carry that caveat as well. At 2700 the engine
scores 26 wins, 18 draws and 56 losses (35 of 100 points) and at 2850 11 wins, 34 draws and 55 losses (28 of 100); the
fit puts it about 216 points below the 2850 anchor.

2026-12-15 (later): two 400-game gauntlets with the four-anchor set of the 12-14 row (100 games each at 10+0.1, fastchess
on bawn): net 10e (0ae0124) **2593 ± 42**, +78 over the net 10a row; net 11a2 (589763a) **2606 ± 41**, +13 over net 10e
(error of the difference about ±59). Self-play SPRTs measured +10.4 (net 10e over net 10d) and +57.7 (net 11a2 over net
10e); against Stockfish the steps are smaller and, at this size, not resolvable, as for earlier rows. The net 10d row
above has 200 games and two anchors, so it is not directly comparable. Against the 2850 anchor net 11a2 scores 28 wins,
27 draws and 45 losses (41.5 of 100 points); the fit puts it about 244 points below that anchor.

2026-12-15 (evening): net 11b (e511b62) **2610 ± 41**, +4 over net 11a2 and +17 over net 10e (error of those differences
about ±59), on the same four anchors and 400 games. The self-play SPRTs of the three nets sum to about +88 over net 10e;
the gauntlet cannot resolve steps of this size, so a dedicated external A/B was run (experiment 0142, 1000 games each
against the 2700 anchor): net 11b is +43.2 ± 26.0 over net 10e against Stockfish. The same differences measured with
STS (full suite, 100,000 nodes): 74.3%, 74.8%, 75.7%.

2026-12-17 (morning): main 82383cc (net 13) **2703 ± 42**, +93 over net 11b's 2610 (the error of the difference is about ±59,
so the size is uncertain; it is the first rating above the 2700 anchor's own level). The self-play steps since net 11b add up
to more than that (net 11c +29.0, net 11d +13.9, net 12 +25.0, net 13 +16.3, plus the search changes), as in the earlier
gauntlets: self-play gains transfer to Stockfish only in part, though the external A/Bs of net 12 (+30.4 ± 17.9) and net 13
(+15.1 ± 17.9) each showed most of their self-play step. 2100 anchor: 93-3-4 (it no longer informs); 2850: 35-34-31, level.

2026-12-18 (morning): main 6f28047 (net 14h, the v4 dense head) **2690 ± 39**, -13 against net 13's 2703 (the error of the
difference is about ±57, so the two ratings are the same). That fits the dedicated external A/B (+5.0 ± 12.6 over 4000
games each against the 2700 anchor): the head's quality gain and its 15-17% CPU cost per node roughly cancel on the
gauntlet's scale, and the gauntlet cannot resolve steps this small. 2700 anchor: 27-36-37; 2850: 28-41-31.
