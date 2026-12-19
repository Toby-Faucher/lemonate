# endgames-advantage-67.epd

6,000 6- and 7-piece endgame positions in which one side (not always the side to move) has a clear but not trivial
advantage: stored score between 250 and 900 binpack units, about 80 to 300 cp (2,328 with six pieces, 3,672 with seven;
kings included). The side to move is White in every line. For tests where winning chances matter (Syzygy tablebases):
the balanced book `endgames-balanced-67.epd` is drawn nearly every time (0334: 106 of 108 games drawn). Built with:

```bash
python3 bench/endgame_book.py bench/endgames-advantage-67.epd \
    ~/data/lemonate-nnue/sf-binpack/data/shard-00{24,25,26,27}.bin --count 6000 --min-score 250 --max-score 900 --pieces 6,7 --seed 2
```

Source, filters and licence: as `endgames-balanced-67.md` (Stockfish binpack data, ODbL 1.0; this file is a Derivative
Database offered under the same licence). All 6,000 lines parse and play in the engine.
