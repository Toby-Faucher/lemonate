# Notice for `lemonate-1.nnue`

This net was trained on positions from the Stockfish project's training data
(<https://huggingface.co/datasets/official-stockfish/master-binpacks>), made available under the Open Database License
(ODbL) 1.0, <https://opendatacommons.org/licenses/odbl/1-0/>. Converter and recipe: `src/bin/import-binpack.rs`, the
score map `research/nnue/sf_remap.py` and the "Stockfish binpack data" section of `research/nnue/README.md` in
<https://github.com/Toby-Faucher/lemonate>; the net's recipe is `research/nnue/nets/net14v768sf2.json`.

The net is a Produced Work (ODbL 4.3) and is offered under the licence of this repository. Net 14v768sf used 16 of its 32 shards;
net 14v768 and the nets before it did not use this data.
