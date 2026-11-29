# Bucketed transposition table: 4 slots per cache line

SharedTT (and the private table, which now wraps it) becomes an array of 64-byte buckets of four
lockless 16-byte slots. A probe scans the bucket; a store updates the position's own slot or
replaces the slot least worth keeping (depth minus 8 plies per search of age, empty first).
Quiescence stores still never evict a deeper entry of this search. Slot count unchanged.

Speed gate: CPU per node +0.80% (95% CI +0.59 .. +1.00), bench nodes -2.0%.

Bounds: [0, 5], logistic Elo, pentanomial, budget 4000 games. Branch search/tt-buckets (f2919fd),
not merged. A follow-up that uses the whole Hash (a power-of-two Hash uses half today) sits on
top of it as search/tt-full-hash, untested.
