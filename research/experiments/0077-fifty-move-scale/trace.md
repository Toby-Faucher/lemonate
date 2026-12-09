# Fifty-move scaling of the static eval

## Summary

Pull the eval toward zero as the halfmove clock rises
(`eval = raw * (FIFTY_SCALE_BASE - halfmove) / FIFTY_SCALE_BASE`,
`FIFTY_SCALE_BASE = 200`, tunable in `src/search/params.rs`), applied to the
static eval in negamax and the stand-pat eval in quiescence after the raw eval
is read, so the TT keeps storing the raw NNUE eval. Expected to help by not
shuffling in won-looking but unprogressive positions as the 50-move counter
grows (issue #51).

## Tried

- Wrote `hypothesis.md` and committed it before editing code.
- Added `FIFTY_SCALE_BASE = 200, 100, 400, 20.0;` to `src/search/params.rs`
  (SPSA bounds are the tunable range; `c_end` 20).
- Added `scale_eval_for_halfmove(raw, halfmove, base)` in
  `src/search/mod.rs`: factor `(base - halfmove)` clamped to `[0, base]`
  (at/past the base the eval is 0, never sign-flipped; a non-positive base,
  unreachable through the SPSA bounds, returns the raw eval), product computed
  in `i64` so it cannot overflow, result fits `i32` because its magnitude
  never exceeds the raw eval's.
- Negamax: split the reused/fresh eval into `raw_eval` (what the TT stores)
  and `static_eval` (scaled, used for improving, reverse futility, null-move
  and futility decisions). The max-ply leaf return uses the scaled eval.
- Quiescence: same split for `raw_stand_pat` vs the scaled `stand_pat` (used
  for the beta cutoff, alpha update and delta pruning); the TT store in
  quiescence passes the raw eval. The max-ply quiescence return uses the
  scaled eval.
- Mate scores and the drawn-material 0 are untouched: scaling is only applied
  to the non-check static/stand-pat eval, and 0 scales to 0.
- Unit tests: halfmove 0 returns the raw eval exactly (both signs) and
  halfmove 100 with base 200 halves it; a board-level test through
  `scaled_static_eval`; a search at halfmove 80 (scaled is 60% of raw) whose
  root TT entry still reports the raw eval via `static_eval()`.
- Verification: `cargo test --release` passes (299 lib tests, 0 failed);
  `cargo build --release --features tune` builds, and the tune build's `spsa`
  output carries the new row
  (`FIFTY_SCALE_BASE, int, 200.0, 100.0, 400.0, 20, 0.002`).
- Bench (`printf 'bench\nquit\n' | ./target/release/lemonate`): origin/main
  388828 nodes, this branch 349281 nodes (-10.2%), deterministic across
  repeats on both. The bench FENs start at halfmove 0-4, but the clock grows
  by a ply on every quiet move inside the search, so the scaling factor
  shrinks steadily along quiet lines and changes the pruning/stand-pat
  thresholds from the early plies onward; that, not the root clock, is what
  moves the node count. No timing runs were made (machine loaded).

## Dropped

- Scaling inside `SearchEngine::static_eval` itself: that value is what gets
  stored in the TT, and the same hash can be reached with a different
  halfmove clock, so a stored scaled eval would be wrong for the next visit.
  Scaling is therefore applied after each read (TT or fresh NNUE), with the
  two max-depth leaf returns scaled directly.
- Using the unclamped `(base - halfmove)` factor: for a clock at or past the
  base it would flip the eval's sign. In negamax the 50-move draw at 100
  mostly masks this, but the root and quiescence have no such guard, so the
  factor is clamped to `[0, base]`.
- Pure `i32` multiplication: the `i64` intermediate keeps
  `raw * factor / base` overflow-proof for any `i32` raw eval while the
  result still fits `i32`.

## Surprises

- The bench node count moved a lot (-10.2%) despite the bench positions
  starting near halfmove 0: the in-search growth of the clock along quiet
  lines dominates.
- Calling `static_eval` on a fresh `SearchEngine` in a unit test panics
  inside the NNUE stack (no accumulator seeded); tests must call
  `engine.nnue.reset(&board)` first, as `search` does. The new tests do.
- `cargo build --release` immediately after a `--features tune` build did
  not rebuild (the tune binary stayed in place, still showing the
  `FIFTY_SCALE_BASE` UCI option); touching the search sources forced the
  normal build, whose bench count matched the tune build's exactly (same
  defaults), confirming the node count is feature-independent.
