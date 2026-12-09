# ProbCut: SEE filter and TT store on NNUE main (0046 re-run)

ProbCut walks this ply's move buffer instead of collecting a `Vec` (same tree), skips captures whose
SEE cannot cover `pc_beta - static_eval` (Stockfish's filter), and stores a cutoff as a lower bound
at `pc_depth + 1` with the capture as the hash move. 0046 tried the same three steps on the
hand-crafted eval (+3.5 ± 8.0, 4064 games, inconclusive); main has since moved to NNUE and
SPSA-tuned constants (0073), which may make the cheaper, better-informed ProbCut pay off.

Speed gate on aad2f3b: bench nodes 388 828 -> 358 835 (-7.7%); CPU per node +1.08% at load ~30.

Bounds: [0, 5], logistic Elo, pentanomial, 10+0.1, fastchess on bawn.
