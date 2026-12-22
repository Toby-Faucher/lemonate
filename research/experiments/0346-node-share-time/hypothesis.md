# Think longer when the best move is contested, shorter when it is clear (exp 0346)

After each finished iteration from depth 8, scale the soft limit by `2.0 - 1.35 * share`, `share` being the part of the root nodes spent under the best move. The hard limit goes from 1 to 2 times the move's budget (still at most a quarter of the clock): it was 1.67 times the soft limit, so it cut every longer think short.

An earlier try (#311, closed after 242 games) used `1.6 - share` with the old hard limit. Measured on 160 book positions, that thinks 13% less per move than main, so it tested a shorter think as much as a better placed one. These constants were set so that the average stays level (+4% on 160 positions, against main).

Base `cf48a3a`, candidate `bbb622a`. SPRT [0, 10], alpha 0.05, beta 0.2, bawn, 10+0.1.
