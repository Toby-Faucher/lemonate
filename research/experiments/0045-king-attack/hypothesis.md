# King attack: attackers, zone attacks, weak squares and safe checks (after Ethereal)

## Change

`king_safety.rs` scored only the pawn shield and open files next to the king. It now also scores
how hard the enemy pieces hit the king, following Ethereal's `evaluateKings`
(`src/evaluate.c`, github.com/AndyGrant/Ethereal at 0e47e9b, GPL-3; the idea and the starting
values are borrowed, the code is new):

1. **King zone** (Ethereal's `KingAreaMasks`): the king's square and its neighbours, one more rank
   towards the enemy, and one more file when the king is on the a- or h-file (9 to 12 squares).
2. **Attack maps.** While mobility walks each knight, bishop, rook and queen, it records the
   squares it attacks (per piece type, all, attacked twice) in an `AttackInfo` per side, seeded
   with the king's and the pawns' attacks. A piece whose attacks hit the enemy zone (minus squares
   the enemy defends with two pawns) counts as an attacker, adds its per-type weight, and adds its
   number of zone squares hit. No extra magic lookups: mobility already computed these sets.
3. **Danger sum** per side, per phase, when at least two pieces attack the zone or one does and the
   attacker has a queen: attacker weights + attack value × zone hits scaled to 9 squares + weak
   zone squares (attacked, defended at most once and only by queen or king) + a no-queen term +
   safe checks per piece type (a checking square not occupied by the attacker, undefended or weak
   and attacked twice) + a constant.
4. **Non-linear score.** Middlegame penalty `-s * max(s, 0) / 720` (quadratic), endgame
   `-max(s, 0) / 20`, added to the king-safety mg/eg sums before tapering.

The 24 weights live in `EvalWeights` (last in `to_vec`, at `KING_ATTACK_RANGE`), so the tuner
reaches them; `tuner --only king-attack --step N` tunes just those.

## Mechanism

A shelter-and-files term cannot see an attack building: three pieces aimed at the king score the
same as none. Search finds the mate only once it is within the horizon, so the engine walks into
attacks and misses its own. The danger score grows faster than linearly with the number and kind
of attackers, which is how attacks behave: one attacker is rarely dangerous, three usually are.

## Expected Elo

+15 to +40 Elo at 10+0.1. King danger is one of the larger hand-crafted eval terms in engines of
this kind; the cost is about 6% time per node.
