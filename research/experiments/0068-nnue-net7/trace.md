# Trace

## Summary

Accepted: +37.8 ± 15.1 Elo, LLR 2.95, H1 after 1108 games (31 min on bawn), against main f2c367f
(net 6 plus the backlog's merged search changes since).

## Match

- `bench/sprt.py start 0068-nnue-net7 origin/main 5b43a45 --max-games 4000` (fastchess 1.8.3,
  pentanomial, logistic, 10+0.1, UHO book, 16 concurrent games on bawn): f2c367f → 5b43a45.
- 1108 games: 435 W, 315 L, 358 D; Elo +37.8 ± 15.1 (normalized +51.7 ± 20.5); LLR 2.95 of ±2.94;
  ptnml [27, 98, 224, 138, 67].
- No game lost on time, no crash.
- Adjudication (one-sided resign at -4.00 for 3 moves): in 705 of 750 decisive adjudicated games the
  winner's own last score was +4.00 or more.

## Net

`nets/lemonate-1.nnue` from 97.6M positions (bawn batches 6 and 7, pool jobs nnue6 and nnue7), 25
epochs, 3299 s on 4 threads at `nice 19` (1.36M positions/s), run as a systemd user unit
(`lemonate-train7`). Validation loss 0.00815 (different split: not comparable).

Data generation: 60.9M positions in about 9 hours at ~6.5M/h (bawn 4 threads, node1, node3,
proxmox). Bawn's generator died once at 15:09 when the agent session restarted (it lived in the
session's systemd unit); restarted as its own user unit (`lemonate-datagen7`), resuming from its
finished chunks. Pool temperatures were checked every 10 minutes against crit - 5 C; none crossed.

## Speed and STS

- `bench.py check` vs f2c367f: CPU time per node +2.1% (95% CI +1.8 .. +2.3, REGRESS at 1%), nodes
  to depth -12.2%, time to depth -10.4%. Pushed with `LEMONATE_BENCH=skip`.
- STS at 100 000 nodes: 886/1500 solved, 10705 points; main: 917, 10874. Lower on STS and still
  +38 in games.

## Tests

`cargo test --release` with AVX2: all pass. `cargo clippy --all-targets -D warnings`: clean.
