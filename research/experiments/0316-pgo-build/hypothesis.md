# PGO build (catalog item D-05)

A profile-guided release build (`-C profile-generate`, then `-C profile-use`) of the `lemonate` binary, for the lichess bot and releases. Catalog guess: 5 to 10 % nps for no search risk. Build: `scripts/pgo-build.sh [--cpu native|x86-64-v2]`; the profile comes from `bench` plus a fixed-node self-play (20000 nodes a move, one game from each `bench/suite.epd` position), made by a binary of the same CPU level.

Measured 2026-12-18 on bawn's E-cores 16-19 (an SPRT kept the P-cores busy), net 14v768, main 962d289: normal build against PGO build, interleaved in pairs (the order flips every pair, each pair on one core), 30 pairs each, speed as nodes per CPU second (the E-cores are shared with other jobs, so wall time was noise: a first wall-clock native run gave +0.7%, CI ±5%).

| level | PGO against normal | 95% CI |
|---|---|---|
| native (`+bmi2,+popcnt`) | -1.0% | -3.5% to +1.5% |
| x86-64-v2, profile and run on the SSE4.1 kernels (`LEMONATE_SIMD=sse41`, node1's case) | -1.9% | -4.2% to +0.6% |
| x86-64-v2, AVX2 kernels picked at run time (first run) | -1.9% | -3.9% to +0.2% |

Nodes unchanged: `bench` gives 329,953 nodes for the normal, instrumented and PGO builds, and `bench 12` gives 1,071,704 in every run of both binaries. The profile was real (498 functions, hottest `Network::output`, `MoveOrderer::next`, `nnue::update`). The hot code is hand-written NNUE kernels and a tight search loop that fat LTO already lays out well, so there is nothing for the profile to improve. No lab change (the bot's `lemonate.nix`).
