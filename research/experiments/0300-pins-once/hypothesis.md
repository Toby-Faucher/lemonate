# Pins once per node (exp 0300, #300)

A speed refactor: checkers and pinned pieces computed once per node, pin moves by line test, pins by ray. The search tree is identical (bench 12 873,100 and bench 14 2,164,778 nodes, perft exact).

Speed gate (`bench.py check --cores efficiency`, E-cores, base f32314e, candidate e73703c, run twice with the E-core relabel paused): 949,642 nodes in both; 1150 vs 1150 ms and 1140 vs 1140 ms; CPU time per node +0.47% (95% CI -0.04..+0.99 and +0.00..+0.95). Passes the 1.0% tolerance, shows no speedup.
