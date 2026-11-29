# NNUE 512 hidden neurons per side

Double the hidden layer from 256 to 512 (`HIDDEN` in `src/nnue/mod.rs`) and train on net 4's data
(50.2M net-scored positions, plus about 4M pool positions collected after net 4 was trained: 54.2M),
25 epochs, as net 4 was. Now that the data comes from nets, a wider layer may fit it better than
256 neurons; it costs about twice the accumulator work per move.

Bounds: [0, 5], logistic Elo, pentanomial, budget 4000 games.
