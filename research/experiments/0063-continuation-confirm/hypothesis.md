# Confirmation: continuation history (#128) on current main

0060 accepted continuation history (+9.0 +- 6.5 Elo) against main daf0bb5, before singular
extensions (#126) and net 6 (#127) landed. This non-regression run plays main with #128 (5c8da42)
against main without it (20f60d9). The plan agreed with the master: revert #128 on H0, keep it
otherwise.

Bounds: [-4, 1] (non-regression), logistic Elo, pentanomial, capped at 2000 games. Result: no H0,
so #128 stays.
