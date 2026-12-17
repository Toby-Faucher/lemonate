# binpack-slice

`slice.binpack` (10,304 bytes, sha256 `6750fbd0fd812560f3370d5e0917569ed83d3483ea4746afcb099d043d0c59c1`) is 93 whole chains
(3,125 entries) cut from `test77-jan2022-2tb7p.high-simple-eval-1k.min-v2.binpack` of
<https://huggingface.co/datasets/official-stockfish/master-smallnet-binpacks> (62,742,754 bytes, sha256
`71401e20bac4113353c7ee983b74ae30877af529cdc48dd59669912f9530ecdd`), repacked into one block. It is the first chain of
the file, then chains of the first 12 MB that add something (a castling, an en passant capture, promotions, a position in check, a
`VALUE_NONE` score, a capture as the best move, Black to move, a draw) and short ones to fill up to about 10 KB.

The data is licensed under the Open Database License 1.0 (<https://opendatacommons.org/licenses/odbl/1-0/>); see
"Stockfish binpack data" in `research/nnue/README.md` for the notice.

`pinned-ep.binpack` (1,278 bytes) is seven whole chains (516 entries) of `data_pv-2_diff-100_nodes-5000.binpack` of
<https://huggingface.co/datasets/official-stockfish/master-binpacks> (31,580,023,731 bytes), the first seven chains
a decoder that offered a pinned pawn the en passant square failed on (blocks 113, 140, 195, 300, 349, 396 and 397 of
the file); see `tests/binpack_fixture.rs`. Same licence and notice.
