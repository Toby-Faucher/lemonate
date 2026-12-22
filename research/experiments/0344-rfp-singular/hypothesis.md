# No reverse futility pruning in singular verification searches (exp 0344)

A singular verification asks whether any move but the hash move holds the score. Reverse futility pruning answers from the static eval, which includes the excluded move's prospects, so it can fake a "yes" (no extension, or a multi-cut). Switch it off there, as null move pruning already is.

Base `104ad52`. SPRT [0, 10], alpha 0.05, beta 0.2, bawn, 10+0.1.
