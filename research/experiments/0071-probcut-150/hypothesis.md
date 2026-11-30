# ProbCut margin 200 -> 150 (margin retune for the NNUE eval)

Last margin of the retune (after reverse futility 0064/0065, futility 0066/0067, SEE 0069/0070):
ProbCut tries a reduced capture search against beta + margin and cuts when it holds. A smaller
margin cuts more often. On main c619c4c (net 7).

Bounds: [0, 5], logistic Elo, pentanomial, budget 4000 games. Branch tune/probcut-150, not merged.
