# History bonus linear in depth, on a scale the reductions can feel (exp 0347)

The bonus for a quiet cutoff was `29 * depth^2 / 32` on a scale that saturates at 16384, and the late move reductions subtract one ply per 16384 of the summed history. Over `bench 11`, 98% of the summed scores lay between -149 and +211: the history term moved a reduction by at most about 0.013 ply, so history LMR (exp 0080) hardly acted, and history only ordered moves.

Make the bonus and the penalty `200 * min(depth, 10)` and the divisor 8192. The same percentiles become about -6100 and +6400, up to 0.8 ply either way.

Base `cf48a3a`, candidate `6f43463`. SPRT [0, 10], alpha 0.05, beta 0.2, bawn, 10+0.1.
