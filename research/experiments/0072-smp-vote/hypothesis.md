# Lazy SMP: helpers start at depth 1 or 2, and the played move is voted

Backlog item #10. Measured first (main c619c4c): Threads=4 vs Threads=1 is +125.0 +- 21.5 Elo over
400 games at 10+0.1 (184-46-170), and bench/smp.py gives 3.56x nps at 4 threads and 6.6x at 8,
with CPU per node 606 -> 608 ns (4T) -> 634 ns (8T): Lazy SMP works and the shared table does
not contend.

The change (branch search/smp-vote, 41d18ad on main ce7f50d):
- helper i started at depth 1+i; now even and odd workers start at depth 1 and 2;
- the deepest worker's result was played; now each best move collects
  (score - lowest score + 14) * depth from the workers that chose it (Stockfish's thread vote).

Match: both engines at Threads=4, Hash 64, 10+0.1, concurrency 2, [0, 5], fastchess run by hand
(sprt.py has no engine options). Stopped at 1000 games by the master: +3.5 +- 13.3, LLR 0.11. No
measurable gain at 4 threads; the depth stagger may matter more at 16+ threads, which this did not
test. Not merged.
