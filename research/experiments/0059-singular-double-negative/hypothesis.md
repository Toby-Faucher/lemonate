# Singular extensions: double and negative extensions, multi-cut

The singular verification search (hash move excluded, half depth, beta = hash score - 2 * depth)
had one outcome: extend the hash move one ply when the rest fail low. Now:

- fails low by more than 20 in a non-PV node: extend two plies (at most 6 double extensions per line);
- does not fail low and the verification beta already beats beta: return it (multi-cut);
- does not fail low and the hash score is at least beta: search the hash move one ply shallower.

Speed gate (bench.py check, 6afe848 -> earlier commit): CPU per node +1.95% (95% CI +1.62 .. +2.28),
bench nodes -10.3%, so time to depth about -8.6%. The gate read about +1% for an unchanged engine
that night (see the PR).

Bounds: [0, 5], logistic Elo, pentanomial, budget 4000 games.
