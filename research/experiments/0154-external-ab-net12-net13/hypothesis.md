# External A/B: main 9241f04 against net 13, 2000 games each against one Stockfish 15.1 anchor (exp 0154)

Acceptance criterion 2 for net 13 (research/README.md, "External A/B"): net 13 (net 12's recipe with 79.9M relabelled
positions, experiment 0153, self-play +16.3 ± 12.3) against main 9241f04 (net 12 with #289, #301 and #209), each against
Stockfish 15.1 at `UCI_Elo` 2700, same book, 10+0.1, concurrent on bawn (8 games each), `bench/ext_ab.py`. Two runs of
1000 games each with new seeds (20261220, 20261221).

Run 1: main 351-339-310, +4.2 ± 17.9; net 13 376-319-305, +19.8 ± 18.0; difference +15.7 ± 25.4 (blocks +15.66 ± 21.56).
Run 2: main 322-352-326, -10.4 ± 17.7; net 13 354-342-304, +4.2 ± 18.0; difference +14.6 ± 25.2 (blocks +14.60 ± 21.09).

Pooled (2000 games each): main 673-691-636, **-3.1 ± 12.6**; net 13 730-661-609, **+12.0 ± 12.7**; difference **+15.1 ± 17.9**
per game, **+15.1 ± 15.1** by 1000 complete opening blocks (95% about 0 .. +30; the block figure is the mean of the two
runs' differences with their errors combined).
