# Lazy SMP: keep the helper engines across searches (#54)

Helper threads were rebuilt for every search, so their history, continuation history and killers
started empty on every move while worker 0's carried over. `parallel_search_with` takes the
helpers and hands them back; the UCI handler keeps them next to the main engine, calls `new_game`
on them at `ucinewgame` and drops extra ones when `Threads` shrinks. Threads=1 is unchanged
(bench 358 835 nodes).

Bounds: [0, 5], logistic Elo, pentanomial, 10+0.1, fastchess on bawn, **both engines at Threads=4**
(`bench/sprt.py --threads 4`, #162: 4 games at once on the 16 P-core threads; the `sprt.json` below
predates a threads field). Budget 4000 games, cut to 2000 at 60 games (8.5 games/min).

Result: no verdict at the budget, +2.8 ± 8.9 Elo, LLR 0.07, ptnml [26, 233, 465, 251, 25]. Not merged.
Branch `exp/0081-smp-keep-helpers` (5fb8844).
