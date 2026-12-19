# endgames-balanced-67.epd

6,000 balanced 6- and 7-piece endgame positions (3,426 with six pieces, 2,574 with seven; kings included), for
`bench/sprt.py start ... --book bench/endgames-balanced-67.epd` tests that only matter in endgames (Syzygy tablebases).
The side to move is White in every line (the records are side-to-move relative). Built with:

```bash
python3 bench/endgame_book.py bench/endgames-balanced-67.epd \
    ~/data/lemonate-nnue/sf-binpack/data/shard-00{20,21,22,23}.bin --count 6000 --max-score 150 --pieces 6,7 --seed 1
```

The shards are `import-binpack` output of Stockfish's `data_pv-2_diff-100_nodes-5000.binpack` (`--target-positions 600000000
--seed 1`); a position is kept when its stored score is within 150 binpack units (about 50 cp; binpack units are about 3x
Stockfish 15.1 centipawns, research/experiments/0332-sf-binpack-scale) of zero and its board is new. All 6,000 lines were
checked to parse and play in the engine (`position fen`, `go depth 1`).

The positions come from the Stockfish project's training data
(<https://huggingface.co/datasets/official-stockfish/master-binpacks>), made available under the Open Database License
(ODbL) 1.0, <https://opendatacommons.org/licenses/odbl/1-0/>; this file is a Derivative Database (ODbL 4.4) offered under
the same licence. The converter and the recipe are in this repository.
