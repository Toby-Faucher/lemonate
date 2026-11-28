# Strategic Test Suite (STS)

`sts.epd` is STS 1-15: 1500 positions in 15 themes of 100 (undermining, open files, knight
outposts, square vacancy, bishop vs knight, recapturing, simplification, advancing a/b/c pawns, king
activity, centre control, pawn play in the centre, 7th rank and others). Each position lists up to
five good moves with points; the best is worth 10.

## Source and licence

- Suite: the Strategic Test Suite by Dann Corbit and Swaminathan Natarajan (2008-2012), handed out
  freely by its authors for engine testing. It has no formal licence of its own; positions and their
  scores are published test data used by many engine projects.
- File: `STS1-STS15_LAN_v3.epd` ("positions with original points") from
  [fsmosca/STS-Rating](https://github.com/fsmosca/STS-Rating), commit
  `ebb09a29089a74ca04d4f856799a50c332087fdc`, MIT licence (Copyright (c) 2019 fsmosca). Its
  `c9` field gives the scored moves in UCI notation and `c8` their points, so no SAN parser is needed.
- Download sha256: `d7a33ae6cf2fb5f3f18ef1b904cca07dce2cd0458edcf60644f59d4d9e28c07b`. The only
  change here: CRLF line endings turned into LF, plus a final newline.

## Why STS and not WAC

Win At Chess has 300 positions scored right or wrong, with answers in SAN only. STS has 1500, each
scored 0-10 (partial credit for the second-best moves), and main scores about half the points at
100 000 nodes, so a change can move the number either way. Its answers also come in UCI notation,
which keeps the test free of a SAN parser.

## How it is used

- `tests/sts.rs` (CI): every 10th position (150, ten per theme) at 30 000 nodes, with a floor.
- `bench/bench.py sts` (bawn): the full 1500 at the budgets in `bench/config.json`, stored per
  commit in `refs/notes/sts`. See `bench/README.md`.

Fixed nodes, a fresh game and a 16 MB hash per position: the same binary always plays the same
moves, on any machine. It is a fast smoke signal before an SPRT, not a replacement for one: STS
rewards positional judgement in quiet positions, not game results.
