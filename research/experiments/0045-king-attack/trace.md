## Summary
Added an Ethereal-style king attack term (attackers, zone attacks, weak squares, safe checks,
quadratic MG penalty) to `king_safety.rs`, with its 24 weights in `EvalWeights`. Ethereal's
published values are kept; a Texel run on them lowered the error a little but scored lower on STS.

## Tried
1. `AttackInfo` per side, filled inside the mobility loops (no extra attack lookups), seeded with
   king and pawn attacks; `KING_ZONE` table as Ethereal's `KingAreaMasks`; `king_danger` as
   Ethereal's `evaluateKings` minus its pawn-king (shelter/storm) part, which here stays the
   existing linear shield and open-file terms.
2. Tests: zone shape, attack maps, the gate (two attackers, or one plus a queen), danger growing
   with attackers, the evaluator path, and two attacked positions added to the colour-symmetry test.
3. Speed (`bench.py check` vs d74e0d8, bawn, load ~40 with an SPRT running): +6.66% CPU time per
   node. Seeding both sides' maps in one pass: +5.96%. Skipping slider check lookups the attacker
   cannot use: +6.23% (noise; kept). Accepted as the cost of the term.
4. STS, 100 000 nodes, full suite: main d74e0d8 596/1500 solved, 7838 points; this branch
   (Ethereal values) 657/1500, 8385 points (+61 solved, +547 points).
5. Tuning: `tuner data/quiet-labeled.v7.epd 40 --only king-attack --step 4` (zurichess
   quiet-labeled v7, 1 428 000 positions; 4 threads on cores 16-19, about 90 minutes).
   K = 0.738; error 0.085451 after sweep 1, 0.085223 after sweep 40, still falling slowly.
   STS with the tuned values: 654/1500, 8341 points, below Ethereal's values, so they were dropped.

6. SPRT (`bench/sprt.py`, fastchess, pentanomial, 10+0.1, bounds [0, 5]) against main bc8c91a:
   H1 after 594 games, 298-141-155, +94.1 ± 23.3 Elo, LLR 2.95, ptnml [13, 33, 104, 78, 69],
   16 minutes. Candidate f5bee4e (same `src/` as the PR head; only a backlog conflict was resolved
   after it was queued).

## Dropped
- Tuned weights (below). Several are implausible (negative MG bishop and queen attacker weights,
  EG terms tripled), which looks like the 24 weights trading off against each other and the old
  PeSTO-based terms on a dataset from another engine's games:
  attacker MG [60, -24, 80, -38], EG [157, 75, -40, 142]; attack value 41/138; weak squares 34/109;
  no queen -365/-351; safe checks MG [144, 103, 114, 41], EG [229, 211, 66, 243]; adjust -2/78.
- Ethereal's pawn-king safety inside the danger sum, its `KingDefenders` term, and its slider
  x-rays (bishops through bishops, rooks through rooks): left for later experiments.

## Surprises
- The first tuner run used a stale binary (`cargo test` does not rebuild `target/release/tuner`)
  and tuned all 958 weights; it was killed and rerun.
- None of the pinned eval values in the tests changed: those positions never pass the gate.
