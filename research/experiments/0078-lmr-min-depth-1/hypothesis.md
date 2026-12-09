# LMR keeps at least one ply: never reduce a quiet move straight into quiescence

The late-move reduction (table value plus one when not improving) is capped at `depth - 2`, so the
reduced scout searches at depth >= 1. Today the table allows `depth - 1` and the `!improving` ply can
add one more, so at shallow depth a late quiet move can go straight to quiescence, which only
looks at captures and can miss a quiet threat the move creates.

Found while reviewing 0074-history-lmr (#80): a version of that patch that added this cap cut bench
nodes by 18% on aad2f3b; on main 61361e6 the cap alone gives 358 835 -> 351 005 nodes.

Bounds: [0, 5], logistic Elo, pentanomial, 10+0.1, fastchess on bawn.

Result: rejected, H0 after 1946 games: -12.5 ± 9.8 Elo, LLR -2.95, ptnml [41, 272, 411, 214, 35]. Reducing late quiet moves all the way into quiescence is worth keeping; not merged (draft PR #156 closed).
