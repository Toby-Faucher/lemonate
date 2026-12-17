use crate::dataset::LabeledPosition;
use lemonate::{EvalWeights, Evaluator};

/// Formats every tunable value in `weights` as ready-to-paste Rust
/// `pub const` blocks, using the same names and shapes as the
/// originals in `pst.rs`/`pawn_structure.rs`/`king_safety.rs`/
/// `mobility.rs`.
pub fn format_weights(weights: &EvalWeights) -> String {
    let mut out = String::new();

    let pst_tables: [(&str, &[i32; 64]); 12] = [
        ("MG_PAWN_TABLE", &weights.pst_mg[0]),
        ("MG_KNIGHT_TABLE", &weights.pst_mg[1]),
        ("MG_BISHOP_TABLE", &weights.pst_mg[2]),
        ("MG_ROOK_TABLE", &weights.pst_mg[3]),
        ("MG_QUEEN_TABLE", &weights.pst_mg[4]),
        ("MG_KING_TABLE", &weights.pst_mg[5]),
        ("EG_PAWN_TABLE", &weights.pst_eg[0]),
        ("EG_KNIGHT_TABLE", &weights.pst_eg[1]),
        ("EG_BISHOP_TABLE", &weights.pst_eg[2]),
        ("EG_ROOK_TABLE", &weights.pst_eg[3]),
        ("EG_QUEEN_TABLE", &weights.pst_eg[4]),
        ("EG_KING_TABLE", &weights.pst_eg[5]),
    ];
    for (name, table) in pst_tables {
        out.push_str(&format_array(name, table));
    }

    out.push_str(&format_scalar("DOUBLED_PAWN_MG", weights.doubled_pawn_mg));
    out.push_str(&format_scalar("DOUBLED_PAWN_EG", weights.doubled_pawn_eg));
    out.push_str(&format_scalar("ISOLATED_PAWN_MG", weights.isolated_pawn_mg));
    out.push_str(&format_scalar("ISOLATED_PAWN_EG", weights.isolated_pawn_eg));
    out.push_str(&format_scalar("BACKWARD_PAWN_MG", weights.backward_pawn_mg));
    out.push_str(&format_scalar("BACKWARD_PAWN_EG", weights.backward_pawn_eg));
    out.push_str(&format_array("PASSED_PAWN_MG", &weights.passed_pawn_mg));
    out.push_str(&format_array("PASSED_PAWN_EG", &weights.passed_pawn_eg));
    out.push_str(&format_scalar(
        "CONNECTED_PAWN_MG",
        weights.connected_pawn_mg,
    ));
    out.push_str(&format_scalar(
        "CONNECTED_PAWN_EG",
        weights.connected_pawn_eg,
    ));

    out.push_str(&format_scalar(
        "PAWN_SHIELD_CLOSE_MG",
        weights.pawn_shield_close_mg,
    ));
    out.push_str(&format_scalar(
        "PAWN_SHIELD_CLOSE_EG",
        weights.pawn_shield_close_eg,
    ));
    out.push_str(&format_scalar(
        "PAWN_SHIELD_FAR_MG",
        weights.pawn_shield_far_mg,
    ));
    out.push_str(&format_scalar(
        "PAWN_SHIELD_FAR_EG",
        weights.pawn_shield_far_eg,
    ));
    out.push_str(&format_scalar(
        "OPEN_FILE_NEAR_KING_MG",
        weights.open_file_near_king_mg,
    ));
    out.push_str(&format_scalar(
        "OPEN_FILE_NEAR_KING_EG",
        weights.open_file_near_king_eg,
    ));
    out.push_str(&format_scalar(
        "SEMI_OPEN_FILE_NEAR_KING_MG",
        weights.semi_open_file_near_king_mg,
    ));
    out.push_str(&format_scalar(
        "SEMI_OPEN_FILE_NEAR_KING_EG",
        weights.semi_open_file_near_king_eg,
    ));

    out.push_str(&format_array(
        "KNIGHT_MOBILITY_MG",
        &weights.knight_mobility_mg,
    ));
    out.push_str(&format_array(
        "KNIGHT_MOBILITY_EG",
        &weights.knight_mobility_eg,
    ));
    out.push_str(&format_array(
        "BISHOP_MOBILITY_MG",
        &weights.bishop_mobility_mg,
    ));
    out.push_str(&format_array(
        "BISHOP_MOBILITY_EG",
        &weights.bishop_mobility_eg,
    ));
    out.push_str(&format_array("ROOK_MOBILITY_MG", &weights.rook_mobility_mg));
    out.push_str(&format_array("ROOK_MOBILITY_EG", &weights.rook_mobility_eg));
    out.push_str(&format_array(
        "QUEEN_MOBILITY_MG",
        &weights.queen_mobility_mg,
    ));
    out.push_str(&format_array(
        "QUEEN_MOBILITY_EG",
        &weights.queen_mobility_eg,
    ));
    out.push_str(&format_scalar("BISHOP_PAIR_MG", weights.bishop_pair_mg));
    out.push_str(&format_scalar("BISHOP_PAIR_EG", weights.bishop_pair_eg));

    out.push_str(&format_array(
        "KING_ATTACKER_WEIGHT_MG",
        &weights.king_attacker_weight_mg,
    ));
    out.push_str(&format_array(
        "KING_ATTACKER_WEIGHT_EG",
        &weights.king_attacker_weight_eg,
    ));
    out.push_str(&format_scalar(
        "KING_ATTACK_VALUE_MG",
        weights.king_attack_value_mg,
    ));
    out.push_str(&format_scalar(
        "KING_ATTACK_VALUE_EG",
        weights.king_attack_value_eg,
    ));
    out.push_str(&format_scalar(
        "KING_WEAK_SQUARES_MG",
        weights.king_weak_squares_mg,
    ));
    out.push_str(&format_scalar(
        "KING_WEAK_SQUARES_EG",
        weights.king_weak_squares_eg,
    ));
    out.push_str(&format_scalar(
        "KING_NO_ENEMY_QUEEN_MG",
        weights.king_no_enemy_queen_mg,
    ));
    out.push_str(&format_scalar(
        "KING_NO_ENEMY_QUEEN_EG",
        weights.king_no_enemy_queen_eg,
    ));
    out.push_str(&format_array(
        "KING_SAFE_CHECK_MG",
        &weights.king_safe_check_mg,
    ));
    out.push_str(&format_array(
        "KING_SAFE_CHECK_EG",
        &weights.king_safe_check_eg,
    ));
    out.push_str(&format_scalar(
        "KING_SAFETY_ADJUST_MG",
        weights.king_safety_adjust_mg,
    ));
    out.push_str(&format_scalar(
        "KING_SAFETY_ADJUST_EG",
        weights.king_safety_adjust_eg,
    ));

    out
}

fn format_scalar(name: &str, value: i32) -> String {
    format!("pub const {name}: i32 = {value};\n")
}

fn format_array(name: &str, values: &[i32]) -> String {
    let body = values
        .iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    format!("pub const {name}: [i32; {}] = [{body}];\n", values.len())
}

pub fn sigmoid(eval: f64, k: f64) -> f64 {
    1.0 / (1.0 + 10f64.powf(-k * eval / 400.0))
}

/// Mean squared error between `sigmoid(k * eval)` and each position's
/// game result, scoring every position with `weights`.
///
/// The sum is accumulated sequentially, in dataset order, on one
/// thread. The previous implementation split the dataset across
/// `available_parallelism()` threads (spawning them on every call) and
/// summed chunk partials, so the last bits of the result depended on
/// how many cores the machine reported. Sequential summation is
/// deterministic: the same input always produces the same bits, on any
/// machine. The optimizer below goes further and never re-evaluates
/// positions at all (see [`Features`]); this function remains as the
/// simple reference implementation (and is what the tests compare
/// against).
#[allow(dead_code)] // used by the tests (reference implementation)
pub fn mean_squared_error(positions: &[LabeledPosition], weights: &EvalWeights, k: f64) -> f64 {
    if positions.is_empty() {
        return 0.0;
    }
    let evaluator = Evaluator::new();
    let mut total = 0.0;
    for pos in positions {
        let eval = evaluator.static_eval_white_pov(&pos.board, weights) as f64;
        let predicted = sigmoid(eval, k);
        let diff = pos.result - predicted;
        total += diff * diff;
    }
    total / positions.len() as f64
}

fn mean_squared_error_from_evals(evals: &[i32], results: &[f64], k: f64) -> f64 {
    let mut total = 0.0;
    for (eval, result) in evals.iter().zip(results) {
        let diff = result - sigmoid(*eval as f64, k);
        total += diff * diff;
    }
    total / evals.len() as f64
}

/// Coarse-to-fine grid search for the sigmoid scaling constant `K`
/// that best fits `weights` to the dataset's game results. The search
/// only varies `k`, so the per-position evals are computed once (via
/// [`Features`]) and reused for every candidate instead of being
/// re-evaluated ~126 times.
pub fn fit_k(positions: &[LabeledPosition], weights: &EvalWeights) -> f64 {
    let features = Features::build(positions, weights);
    let evals: Vec<i32> = features.eval.clone();
    let mse = |k: f64| mean_squared_error_from_evals(&evals, &features.result, k);

    let mut best_k = 1.0;
    let mut best_error = mse(best_k);

    let initial_low = 0.1;
    let initial_high = 4.0;
    let mut low = initial_low;
    let mut high = initial_high;
    for round in 0..6 {
        let step = (high - low) / 20.0;
        let mut k = low;
        while k <= high {
            let error = mse(k);
            if error < best_error {
                best_error = error;
                best_k = k;
            }
            k += step;
        }
        if round == 0 {
            let initial_step = (initial_high - initial_low) / 20.0;
            if (best_k - initial_low).abs() <= initial_step
                || (initial_high - best_k).abs() <= initial_step
            {
                eprintln!(
                    "warning: fit_k's first pass found its best K ({best_k:.4}) at the edge of the initial search bracket [{initial_low}, {initial_high}] — the true optimum may lie outside this range"
                );
            }
        }
        low = (best_k - step * 2.0).max(0.001);
        high = best_k + step * 2.0;
    }

    best_k
}

// ---------------------------------------------------------------------
// Precomputed sparse features.
//
// The old optimizer called `Evaluator::static_eval_white_pov` on every
// position for every trial weight (+step and -step for each of the 958
// weights, per sweep), rebuilding all attack maps each time. The eval
// is, however, a *fixed* function of the 958 tunable weights for a
// fixed position, and almost all of it is linear in the weights:
//
//   white_pov = pst_tapered + pawn_tapered + mobility_tapered
//             + king_safety_tapered + rook_tapered
//
// Each tapered component is `(mg * phase + eg * (24 - phase)) / 24`
// (integer division, truncating toward zero, exactly as
// `GamePhase::taper`). The mg/eg scores of the PST, pawn, mobility and
// king-shield/open-file terms are integer linear combinations of the
// weights with small signed integer coefficients (piece/square
// incidence, feature counts). The only non-linear part is king
// danger: given per-side integer feature counts, the danger sums
// `s_mg`/`s_eg` are again linear, and the penalties are
// `-s_mg * max(s_mg, 0) / 720` and `-max(s_eg, 0) / 20`. The rook term
// does not depend on the tunable weights at all, so it is folded into
// a per-position constant.
//
// `Features` extracts, once per position, the exact integer
// coefficients above and stores them inverted: for each weight, the
// list of (position, coefficient) pairs it touches, in position
// order. A coordinate-descent trial on one weight then only
// recomputes the tapered component for positions whose coefficient is
// non-zero. All arithmetic that reproduces the eval is performed on
// the same i32 mg/eg/numerator values the evaluator computes, so the
// resulting evals - and therefore every MSE comparison and every
// accepted step - are bit-identical to scoring with
// `static_eval_white_pov`. The tests pin this against the evaluator
// on random weight sets and pin the tuned output on a fixed dataset.
//
// Because the features are tied to the structure of
// `src/eval`, check `feature_evals_match_evaluator` (below) after
// changing the evaluation: if the eval's mg/eg terms change shape,
// that test fails instead of the tuner silently training on wrong
// scores.
// ---------------------------------------------------------------------

/// Taper denominator (`GamePhase`'s `MAX_PHASE`, `src/eval/phase.rs`).
const MAX_PHASE: i32 = 24;

/// Material values (`MG_VALUE`/`EG_VALUE` in `src/eval/pst.rs`). The
/// `pst` module is private to the library, so the tuner carries its
/// own copy; `feature_evals_match_evaluator` guards it against drift.
const MG_VALUE: [i32; 6] = [82, 337, 365, 477, 1025, 0];
const EG_VALUE: [i32; 6] = [94, 281, 297, 512, 936, 0];

const COMP_PST: usize = 0;
const COMP_PAWN: usize = 1;
const COMP_MOBILITY: usize = 2;
const COMP_KING_SAFETY: usize = 3;

/// Index separating the linear weights (`0..LINEAR_WEIGHTS`, components
/// PST/pawn/mobility/king-shield) from the king-attack weights, which
/// enter through the non-linear danger function.
const LINEAR_WEIGHTS: usize = 934;
const KING_ATTACK_WEIGHTS: usize = 24;

/// Which tapered component a weight feeds. King-attack weights feed
/// the king-safety component too, but are handled specially.
fn component_of(i: usize) -> usize {
    match i {
        0..768 => COMP_PST,
        768..792 => COMP_PAWN,
        792..800 => COMP_KING_SAFETY,
        800..934 => COMP_MOBILITY,
        _ => COMP_KING_SAFETY,
    }
}

/// Whether weight `i` (in `EvalWeights::to_vec` order) is a middlegame
/// weight. Eg weights contribute multiplied by `24 - phase`, mg
/// weights by `phase`.
fn weight_is_mg(i: usize) -> bool {
    matches!(i,
        0..384
        | 768 | 770 | 772
        | 774..782
        | 790
        | 792 | 794 | 796 | 798
        | 800..809
        | 818..832
        | 846..861
        | 876..904
        | 932
        | 934..938
        | 942 | 944 | 946
        | 948..952
        | 956)
}

/// Whether king-attack weight offset `o` (0..24, from index 934) feeds
/// the middlegame danger sum.
fn attack_is_mg(o: usize) -> bool {
    weight_is_mg(934 + o)
}

fn taper_from_numerator(numerator: i32) -> i32 {
    numerator / MAX_PHASE
}

fn danger_mg(s: i32) -> i32 {
    -s * s.max(0) / 720
}

fn danger_eg(s: i32) -> i32 {
    -s.max(0) / 20
}

const fn king_attacks_u64(sq: usize) -> u64 {
    let b = 1u64 << sq;
    let not_a = !lemonate::FILE_A.0;
    let not_h = !lemonate::FILE_H.0;
    (b << 8)
        | (b >> 8)
        | (((b << 1) | (b << 9) | (b >> 7)) & not_a)
        | (((b >> 1) | (b >> 9) | (b << 7)) & not_h)
}

/// The king zone for a king of `color` on `sq`, replicating
/// `KING_ZONE` in `src/eval/king_safety.rs`: the king's square and
/// neighbours, one more rank towards the enemy, and one more file when
/// the king is on the a- or h-file.
fn king_zone(color: lemonate::Color, sq: usize) -> lemonate::Bitboard {
    use lemonate::{Bitboard, Color};
    let k = king_attacks_u64(sq);
    let base = k | (1u64 << sq);
    let mut zone = if color == Color::White {
        base | (k << 8)
    } else {
        base | (k >> 8)
    };
    if sq.is_multiple_of(8) {
        zone |= zone << 1;
    }
    if sq % 8 == 7 {
        zone |= zone >> 1;
    }
    Bitboard(zone)
}

/// Pawn attacks of `color`, as `(squares attacked, attacked twice)`,
/// mirroring `king_safety.rs`.
fn pawn_attacks_pair(
    pawns: lemonate::Bitboard,
    color: lemonate::Color,
) -> (lemonate::Bitboard, lemonate::Bitboard) {
    use lemonate::{Bitboard, Color, FILE_A, FILE_H};
    let (west, east) = match color {
        Color::White => ((pawns.0 << 7) & !FILE_H.0, (pawns.0 << 9) & !FILE_A.0),
        Color::Black => ((pawns.0 >> 9) & !FILE_H.0, (pawns.0 >> 7) & !FILE_A.0),
    };
    (Bitboard(west | east), Bitboard(west & east))
}

/// Per-side attack maps, mirroring `AttackInfo` but also recording, for
/// each non-pawn piece type, how many pieces hit the enemy king zone
/// (that is what the king-attack weights multiply).
#[derive(Clone, Copy)]
struct AttackWalk {
    all: lemonate::Bitboard,
    twice: lemonate::Bitboard,
    by: [lemonate::Bitboard; 6],
    target_zone: lemonate::Bitboard,
    zone_attackers: i32,
    zone_attacks: i32,
    zone_attacker_counts: [i16; 4],
}

impl AttackWalk {
    fn add_piece(&mut self, piece_idx: usize, attacks: lemonate::Bitboard) {
        self.twice |= self.all & attacks;
        self.all |= attacks;
        self.by[piece_idx] |= attacks;
        let hits = attacks & self.target_zone;
        if hits.is_not_empty() {
            self.zone_attacks += hits.count_pieces() as i32;
            self.zone_attackers += 1;
            self.zone_attacker_counts[piece_idx - 1] += 1;
        }
    }
}

/// Per-position danger features for one side's king (`us`).
#[derive(Clone, Copy, Default)]
struct DangerSide {
    active: bool,
    scaled_attacks: i32,
    weak_in_zone: i32,
    no_enemy_queen: i32,
    checks: [i32; 4],
}

struct Features {
    result: Vec<f64>,
    phase: Vec<i32>,
    /// Current tapered-component numerators, per position.
    comp_num: Vec<[i32; 4]>,
    comp_tapered: Vec<[i32; 4]>,
    rook_const: Vec<i32>,
    eval: Vec<i32>,
    /// Current per-position squared errors at the descent's `k`.
    contrib: Vec<f64>,
    /// Linear (shield/open-file) part of the king-safety numerator.
    ks_lin_num: Vec<i32>,
    /// Danger sums `[s_mg_white, s_eg_white, s_mg_black, s_eg_black]`.
    danger_s: Vec<[i32; 4]>,
    /// Danger outputs `[d_mg_white, d_eg_white, d_mg_black, d_eg_black]`.
    danger_out: Vec<[i32; 4]>,
    /// Inverted linear features: per weight, `(position, numerator coefficient)`.
    linear: Vec<Vec<(u32, i32)>>,
    /// Inverted king-attack features: per weight offset (index 934+),
    /// `(position, [coefficient for White's danger sum, for Black's])`.
    /// A coefficient is the feature count for that side's sum (zero when
    /// that side's danger is inactive).
    attack: Vec<Vec<(u32, [i16; 2])>>,
}

impl Features {
    fn build(positions: &[LabeledPosition], initial: &EvalWeights) -> Self {
        use lemonate::{ATTACK_TABLE, Bitboard, Color};
        let weights = initial.to_vec();
        let n = positions.len();
        let evaluator = Evaluator::new();
        let phase_calc = lemonate::GamePhase::new();
        let pawn_eval = lemonate::PawnStructureEval::new();

        // Zero-pawn-weights template for probing untapered pawn counts
        // through the public `terms` API (exact mg/eg counts, no taper).
        let mut pawn_probe = EvalWeights::DEFAULT;
        for f in [
            &mut pawn_probe.doubled_pawn_mg,
            &mut pawn_probe.doubled_pawn_eg,
            &mut pawn_probe.isolated_pawn_mg,
            &mut pawn_probe.isolated_pawn_eg,
            &mut pawn_probe.backward_pawn_mg,
            &mut pawn_probe.backward_pawn_eg,
            &mut pawn_probe.connected_pawn_mg,
            &mut pawn_probe.connected_pawn_eg,
        ] {
            *f = 0;
        }
        pawn_probe.passed_pawn_mg = [0; 8];
        pawn_probe.passed_pawn_eg = [0; 8];

        let mut features = Features {
            result: Vec::with_capacity(n),
            phase: Vec::with_capacity(n),
            comp_num: Vec::with_capacity(n),
            comp_tapered: Vec::with_capacity(n),
            rook_const: Vec::with_capacity(n),
            eval: Vec::with_capacity(n),
            contrib: Vec::with_capacity(n),
            ks_lin_num: Vec::with_capacity(n),
            danger_s: Vec::with_capacity(n),
            danger_out: Vec::with_capacity(n),
            linear: vec![Vec::new(); LINEAR_WEIGHTS],
            attack: vec![Vec::new(); KING_ATTACK_WEIGHTS],
        };

        // Mobility weight bases (in `to_vec` order) per piece index
        // 1..=4 (knight, bishop, rook, queen), with table lengths.
        const MOB_MG_BASE: [usize; 4] = [800, 818, 846, 876];
        const MOB_LEN: [usize; 4] = [9, 14, 15, 28];

        for (pos_idx, pos) in positions.iter().enumerate() {
            let board = &pos.board;
            let phase = phase_calc.calculate(board);
            let eg_phase = MAX_PHASE - phase;
            let pos32 = pos_idx as u32;

            // ---- PST counts and fixed material -----------------------
            let mut pst_mg_counts = [0i32; 384];
            let mut pst_eg_counts = [0i32; 384];
            let mut fixed_mg = 0i32;
            let mut fixed_eg = 0i32;
            for piece_idx in 0..6 {
                let piece_type = match piece_idx {
                    0 => lemonate::PieceType::Pawn,
                    1 => lemonate::PieceType::Knight,
                    2 => lemonate::PieceType::Bishop,
                    3 => lemonate::PieceType::Rook,
                    4 => lemonate::PieceType::Queen,
                    _ => lemonate::PieceType::King,
                };
                // The tables list rank 8 first: White reads them rank-flipped, Black as is
                // (as `PieceSquareTableEval` does).
                let mut bb = board.piece_bitboard(Color::White, piece_type);
                while bb.0 != 0 {
                    let sq = bb.pop_lsb().unwrap().index() ^ 56;
                    pst_mg_counts[piece_idx * 64 + sq] += 1;
                    pst_eg_counts[piece_idx * 64 + sq] += 1;
                    fixed_mg += MG_VALUE[piece_idx];
                    fixed_eg += EG_VALUE[piece_idx];
                }
                let mut bb = board.piece_bitboard(Color::Black, piece_type);
                while bb.0 != 0 {
                    let sq = bb.pop_lsb().unwrap().index();
                    pst_mg_counts[piece_idx * 64 + sq] -= 1;
                    pst_eg_counts[piece_idx * 64 + sq] -= 1;
                    fixed_mg -= MG_VALUE[piece_idx];
                    fixed_eg -= EG_VALUE[piece_idx];
                }
            }

            // ---- Pawn-structure counts (probed, untapered) -----------
            let mut pawn_counts = [0i32; 24];
            {
                let wp = board.piece_bitboard(Color::White, lemonate::PieceType::Pawn);
                let bp = board.piece_bitboard(Color::Black, lemonate::PieceType::Pawn);
                // Each probe sets one feature's mg and eg weights to 1;
                // `terms` then returns that feature's signed counts.
                // Probes 0..=3 are doubled/isolated/backward/connected,
                // probes 4..12 are passed pawns by rank.
                for probe_id in 0..12usize {
                    pawn_probe.doubled_pawn_mg = 0;
                    pawn_probe.doubled_pawn_eg = 0;
                    pawn_probe.isolated_pawn_mg = 0;
                    pawn_probe.isolated_pawn_eg = 0;
                    pawn_probe.backward_pawn_mg = 0;
                    pawn_probe.backward_pawn_eg = 0;
                    pawn_probe.connected_pawn_mg = 0;
                    pawn_probe.connected_pawn_eg = 0;
                    pawn_probe.passed_pawn_mg = [0; 8];
                    pawn_probe.passed_pawn_eg = [0; 8];
                    match probe_id {
                        0 => {
                            pawn_probe.doubled_pawn_mg = 1;
                            pawn_probe.doubled_pawn_eg = 1;
                        }
                        1 => {
                            pawn_probe.isolated_pawn_mg = 1;
                            pawn_probe.isolated_pawn_eg = 1;
                        }
                        2 => {
                            pawn_probe.backward_pawn_mg = 1;
                            pawn_probe.backward_pawn_eg = 1;
                        }
                        3 => {
                            pawn_probe.connected_pawn_mg = 1;
                            pawn_probe.connected_pawn_eg = 1;
                        }
                        _ => {
                            pawn_probe.passed_pawn_mg[probe_id - 4] = 1;
                            pawn_probe.passed_pawn_eg[probe_id - 4] = 1;
                        }
                    }
                    let (mg, eg) = pawn_eval.terms(wp, bp, &pawn_probe);
                    match probe_id {
                        0 => {
                            pawn_counts[0] = mg;
                            pawn_counts[1] = eg;
                        }
                        1 => {
                            pawn_counts[2] = mg;
                            pawn_counts[3] = eg;
                        }
                        2 => {
                            pawn_counts[4] = mg;
                            pawn_counts[5] = eg;
                        }
                        3 => {
                            pawn_counts[22] = mg;
                            pawn_counts[23] = eg;
                        }
                        _ => {
                            pawn_counts[6 + probe_id - 4] = mg;
                            pawn_counts[14 + probe_id - 4] = eg;
                        }
                    }
                }
            }

            // ---- Mobility counts and attack maps (one walk) ----------
            let kings = [
                board
                    .piece_bitboard(Color::White, lemonate::PieceType::King)
                    .0
                    .trailing_zeros() as usize,
                board
                    .piece_bitboard(Color::Black, lemonate::PieceType::King)
                    .0
                    .trailing_zeros() as usize,
            ];
            let colors = [Color::White, Color::Black];
            let pawn_atk: [(Bitboard, Bitboard); 2] = [
                pawn_attacks_pair(
                    board.piece_bitboard(Color::White, lemonate::PieceType::Pawn),
                    Color::White,
                ),
                pawn_attacks_pair(
                    board.piece_bitboard(Color::Black, lemonate::PieceType::Pawn),
                    Color::Black,
                ),
            ];
            let mut attacks: [AttackWalk; 2] = [
                AttackWalk {
                    all: Bitboard(0),
                    twice: Bitboard(0),
                    by: [Bitboard(0); 6],
                    target_zone: Bitboard(0),
                    zone_attackers: 0,
                    zone_attacks: 0,
                    zone_attacker_counts: [0; 4],
                },
                AttackWalk {
                    all: Bitboard(0),
                    twice: Bitboard(0),
                    by: [Bitboard(0); 6],
                    target_zone: Bitboard(0),
                    zone_attackers: 0,
                    zone_attacks: 0,
                    zone_attacker_counts: [0; 4],
                },
            ];
            for ci in 0..2 {
                let them = 1 - ci;
                let king_atk = ATTACK_TABLE.king_attacks(lemonate::Square::from_index(kings[ci]));
                let (pawn_any, _) = pawn_atk[ci];
                let zone = king_zone(colors[them], kings[them]);
                let mut by = [Bitboard(0); 6];
                by[lemonate::PieceType::Pawn as usize] = pawn_any;
                by[lemonate::PieceType::King as usize] = king_atk;
                attacks[ci] = AttackWalk {
                    all: king_atk | pawn_any,
                    twice: king_atk & pawn_any,
                    by,
                    target_zone: zone & !pawn_atk[them].1,
                    zone_attackers: 0,
                    zone_attacks: (pawn_any & zone).count_pieces() as i32,
                    zone_attacker_counts: [0; 4],
                };
            }

            let mut mobility_counts = [0i32; 134];
            let blockers = board.all_pieces();
            // piece indices 1..=4: knight, bishop, rook, queen
            for (ci, color) in colors.iter().enumerate() {
                let sign = if ci == 0 { 1 } else { -1 };
                let friendly = board.color_bitboard(*color);
                let piece_types = [
                    lemonate::PieceType::Knight,
                    lemonate::PieceType::Bishop,
                    lemonate::PieceType::Rook,
                    lemonate::PieceType::Queen,
                ];
                for (pi, piece_type) in piece_types.iter().enumerate() {
                    let piece_idx = pi + 1;
                    let mut bb = board.piece_bitboard(*color, *piece_type);
                    while bb.0 != 0 {
                        let sq = bb.pop_lsb().unwrap();
                        let atk = match piece_idx {
                            1 => ATTACK_TABLE.knight_attacks(sq),
                            2 => ATTACK_TABLE.bishop_attacks(sq, blockers),
                            3 => ATTACK_TABLE.rook_attacks(sq, blockers),
                            _ => ATTACK_TABLE.queen_attacks(sq, blockers),
                        };
                        attacks[ci].add_piece(piece_idx, atk);
                        let mob = ((atk & !friendly).count_pieces() as usize).min(MOB_LEN[pi] - 1);
                        mobility_counts[MOB_MG_BASE[pi] - 800 + mob] += sign;
                        mobility_counts[MOB_MG_BASE[pi] - 800 + MOB_LEN[pi] + mob] += sign;
                    }
                }
                if board
                    .piece_bitboard(*color, lemonate::PieceType::Bishop)
                    .count_pieces()
                    >= 2
                {
                    mobility_counts[132] += sign; // bishop_pair_mg
                    mobility_counts[133] += sign; // bishop_pair_eg
                }
            }

            // ---- King shield / open-file counts ----------------------
            let mut ks_counts = [0i32; 8];
            for (ci, color) in colors.iter().enumerate() {
                let sign = if ci == 0 { 1 } else { -1 };
                let king_sq = lemonate::Square::from_index(kings[ci]);
                let king_file = king_sq.file() as usize;
                let king_rank = king_sq.rank() as i32;
                let our_pawns = board.piece_bitboard(*color, lemonate::PieceType::Pawn);
                let enemy_pawns = board.piece_bitboard(colors[1 - ci], lemonate::PieceType::Pawn);

                let shield_files = lemonate::FILES[king_file] | lemonate::ADJACENT_FILES[king_file];
                let mut shield = our_pawns & shield_files;
                while shield.0 != 0 {
                    let pawn_sq = shield.pop_lsb().unwrap();
                    let rank_diff = if ci == 0 {
                        pawn_sq.rank() as i32 - king_rank
                    } else {
                        king_rank - pawn_sq.rank() as i32
                    };
                    if rank_diff == 1 {
                        ks_counts[0] += sign;
                        ks_counts[1] += sign;
                    } else if rank_diff == 2 {
                        ks_counts[2] += sign;
                        ks_counts[3] += sign;
                    }
                }

                // As `KingSafetyEval`: two files for a king on the a- or h-file.
                for &file_mask in
                    &lemonate::FILES[king_file.saturating_sub(1)..=(king_file + 1).min(7)]
                {
                    let our_on_file = (our_pawns & file_mask).is_not_empty();
                    let enemy_on_file = (enemy_pawns & file_mask).is_not_empty();
                    if !our_on_file && !enemy_on_file {
                        ks_counts[4] += sign;
                        ks_counts[5] += sign;
                    } else if !our_on_file {
                        ks_counts[6] += sign;
                        ks_counts[7] += sign;
                    }
                }
            }

            // ---- King danger features, per side ----------------------
            let mut danger_sides = [DangerSide::default(); 2];
            for (us, color) in colors.iter().enumerate() {
                let them = 1 - us;
                let theirs = &attacks[them];
                let ours = &attacks[us];
                let enemy_queens = board
                    .piece_bitboard(colors[them], lemonate::PieceType::Queen)
                    .count_pieces() as i32;
                if theirs.zone_attackers <= 1 - enemy_queens {
                    continue;
                }
                let king_sq_idx = kings[us];
                let zone = king_zone(*color, king_sq_idx);
                let weak = theirs.all
                    & !ours.twice
                    & (!ours.all
                        | ours.by[lemonate::PieceType::Queen as usize]
                        | ours.by[lemonate::PieceType::King as usize]);
                let scaled_attacks = 9 * theirs.zone_attacks / zone.count_pieces() as i32;
                let safe =
                    !board.color_bitboard(colors[them]) & (!ours.all | (weak & theirs.twice));
                let occupied = blockers;
                let king_sq = lemonate::Square::from_index(king_sq_idx);
                let knight_threats = ATTACK_TABLE.knight_attacks(king_sq);
                let bishop_threats = if (theirs.by[lemonate::PieceType::Bishop as usize]
                    | theirs.by[lemonate::PieceType::Queen as usize])
                    .is_not_empty()
                {
                    ATTACK_TABLE.bishop_attacks(king_sq, occupied)
                } else {
                    Bitboard(0)
                };
                let rook_threats = if (theirs.by[lemonate::PieceType::Rook as usize]
                    | theirs.by[lemonate::PieceType::Queen as usize])
                    .is_not_empty()
                {
                    ATTACK_TABLE.rook_attacks(king_sq, occupied)
                } else {
                    Bitboard(0)
                };
                let by_idx = |p: lemonate::PieceType| theirs.by[p as usize];
                let checks = [
                    (knight_threats & safe & by_idx(lemonate::PieceType::Knight)).count_pieces()
                        as i32,
                    (bishop_threats & safe & by_idx(lemonate::PieceType::Bishop)).count_pieces()
                        as i32,
                    (rook_threats & safe & by_idx(lemonate::PieceType::Rook)).count_pieces() as i32,
                    ((bishop_threats | rook_threats) & safe & by_idx(lemonate::PieceType::Queen))
                        .count_pieces() as i32,
                ];
                danger_sides[us] = DangerSide {
                    active: true,
                    scaled_attacks,
                    weak_in_zone: (weak & zone).count_pieces() as i32,
                    no_enemy_queen: (enemy_queens == 0) as i32,
                    checks,
                };
            }

            // Danger sums and outputs at the initial weights.
            let mut s_vals = [0i32; 4];
            let mut out_vals = [0i32; 4];
            for us in 0..2 {
                let d = &danger_sides[us];
                if !d.active {
                    continue;
                }
                let counts = &attacks[1 - us].zone_attacker_counts;
                let mut s_mg = weights[934 + 8] * d.scaled_attacks
                    + weights[934 + 10] * d.weak_in_zone
                    + weights[934 + 12] * d.no_enemy_queen
                    + weights[934 + 22];
                let mut s_eg = weights[934 + 9] * d.scaled_attacks
                    + weights[934 + 11] * d.weak_in_zone
                    + weights[934 + 13] * d.no_enemy_queen
                    + weights[934 + 23];
                for t in 0..4 {
                    s_mg += counts[t] as i32 * weights[934 + t];
                    s_eg += counts[t] as i32 * weights[934 + 4 + t];
                    s_mg += d.checks[t] * weights[934 + 14 + t];
                    s_eg += d.checks[t] * weights[934 + 18 + t];
                }
                s_vals[us * 2] = s_mg;
                s_vals[us * 2 + 1] = s_eg;
                out_vals[us * 2] = danger_mg(s_mg);
                out_vals[us * 2 + 1] = danger_eg(s_eg);
            }
            let danger_num =
                phase * (out_vals[0] - out_vals[2]) + eg_phase * (out_vals[1] - out_vals[3]);

            // ---- Push inverted linear features; accumulate numerators
            let mut comp_num = [0i32; 4];
            // PST (fixed material numerator included here).
            comp_num[COMP_PST] = phase * fixed_mg + eg_phase * fixed_eg;
            for idx in 0..384 {
                if pst_mg_counts[idx] != 0 {
                    let coeff = pst_mg_counts[idx] * phase;
                    if coeff != 0 {
                        features.linear[idx].push((pos32, coeff));
                        comp_num[COMP_PST] += coeff * weights[idx];
                    }
                }
                if pst_eg_counts[idx] != 0 {
                    let coeff = pst_eg_counts[idx] * eg_phase;
                    let widx = 384 + idx;
                    if coeff != 0 {
                        features.linear[widx].push((pos32, coeff));
                        comp_num[COMP_PST] += coeff * weights[widx];
                    }
                }
            }
            // Pawn structure.
            for (rel, &count) in pawn_counts.iter().enumerate() {
                if count == 0 {
                    continue;
                }
                let widx = 768 + rel;
                let coeff = count * if weight_is_mg(widx) { phase } else { eg_phase };
                if coeff == 0 {
                    continue;
                }
                features.linear[widx].push((pos32, coeff));
                comp_num[COMP_PAWN] += coeff * weights[widx];
            }
            // King shield/open (linear part of king safety).
            let mut ks_lin_num = 0i32;
            for (rel, &count) in ks_counts.iter().enumerate() {
                if count == 0 {
                    continue;
                }
                let widx = 792 + rel;
                let coeff = count * if weight_is_mg(widx) { phase } else { eg_phase };
                if coeff == 0 {
                    continue;
                }
                features.linear[widx].push((pos32, coeff));
                ks_lin_num += coeff * weights[widx];
            }
            comp_num[COMP_KING_SAFETY] = ks_lin_num + danger_num;
            // Mobility.
            for (rel, &count) in mobility_counts.iter().enumerate() {
                if count == 0 {
                    continue;
                }
                let widx = 800 + rel;
                let coeff = count * if weight_is_mg(widx) { phase } else { eg_phase };
                if coeff == 0 {
                    continue;
                }
                features.linear[widx].push((pos32, coeff));
                comp_num[COMP_MOBILITY] += coeff * weights[widx];
            }

            // ---- Push inverted king-attack features ------------------
            // Coefficient for a side is its feature count when active.
            let feat = |offset: usize, us: usize| -> i16 {
                let d = &danger_sides[us];
                if !d.active {
                    return 0;
                }
                let counts = &attacks[1 - us].zone_attacker_counts;
                match offset {
                    0..=3 => counts[offset],
                    4..=7 => counts[offset - 4],
                    8 | 9 => d.scaled_attacks as i16,
                    10 | 11 => d.weak_in_zone as i16,
                    12 | 13 => d.no_enemy_queen as i16,
                    14..=17 => d.checks[offset - 14] as i16,
                    18..=21 => d.checks[offset - 18] as i16,
                    _ => 1,
                }
            };
            for offset in 0..KING_ATTACK_WEIGHTS {
                let cw = feat(offset, 0);
                let cb = feat(offset, 1);
                if cw != 0 || cb != 0 {
                    features.attack[offset].push((pos32, [cw, cb]));
                }
            }

            // ---- Component tapered values, eval, rook constant -------
            let tapered = [
                taper_from_numerator(comp_num[COMP_PST]),
                taper_from_numerator(comp_num[COMP_PAWN]),
                taper_from_numerator(comp_num[COMP_MOBILITY]),
                taper_from_numerator(comp_num[COMP_KING_SAFETY]),
            ];
            let direct = evaluator.static_eval_white_pov(board, initial);
            let rook_const = direct - tapered.iter().sum::<i32>();
            let eval = tapered.iter().sum::<i32>() + rook_const;

            debug_assert_eq!(eval, direct, "feature eval mismatch at position {pos_idx}");

            features.result.push(pos.result);
            features.phase.push(phase);
            features.comp_num.push(comp_num);
            features.comp_tapered.push(tapered);
            features.rook_const.push(rook_const);
            features.eval.push(eval);
            features.contrib.push(0.0);
            features.ks_lin_num.push(ks_lin_num);
            features.danger_s.push(s_vals);
            features.danger_out.push(out_vals);
        }

        features
    }

    fn refresh_contrib(&mut self, k: f64) {
        for p in 0..self.eval.len() {
            let diff = self.result[p] - sigmoid(self.eval[p] as f64, k);
            self.contrib[p] = diff * diff;
        }
    }

    fn total_sse(&self) -> f64 {
        let mut total = 0.0;
        for c in &self.contrib {
            total += c;
        }
        total
    }
}

struct LinearTrial {
    pos: u32,
    new_num: i32,
    new_eval: i32,
    contrib: f64,
}

struct AttackTrial {
    pos: u32,
    new_s: [i32; 4],
    new_out: [i32; 4],
    new_ks_num: i32,
    new_eval: i32,
    contrib: f64,
}

/// Classic Texel-style local search: for each tunable scalar, try +1
/// then -1, keeping whichever (if any) reduces the dataset's mean
/// squared error. Repeats full sweeps over every parameter until a
/// sweep makes no improvement, or `max_sweeps` is reached.
#[cfg(test)]
pub fn coordinate_descent(
    positions: &[LabeledPosition],
    initial: &EvalWeights,
    k: f64,
    max_sweeps: usize,
) -> (EvalWeights, f64) {
    coordinate_descent_range(
        positions,
        initial,
        k,
        max_sweeps,
        0..lemonate::WEIGHT_COUNT,
        1,
    )
}

/// [`coordinate_descent`] over only the parameters at `range` in `EvalWeights::to_vec`,
/// trying `+step` and `-step` on each.
///
/// Trials are scored from the precomputed [`Features`]: changing one
/// weight only alters positions whose sparse coefficient for that
/// weight is non-zero. Error sums are accumulated sequentially in
/// dataset order (unaffected positions contribute their cached
/// squared error), so results are bit-identical between runs and
/// machines - at most one thread is used.
pub fn coordinate_descent_range(
    positions: &[LabeledPosition],
    initial: &EvalWeights,
    k: f64,
    max_sweeps: usize,
    range: std::ops::Range<usize>,
    step: i32,
) -> (EvalWeights, f64) {
    let mut params = initial.to_vec();
    let mut features = Features::build(positions, initial);
    let n = positions.len();
    if n == 0 {
        return (EvalWeights::from_vec(&params), 0.0);
    }
    features.refresh_contrib(k);
    let mut best_sse = features.total_sse();
    let mut best_error = best_sse / n as f64;

    let mut linear_scratch: Vec<LinearTrial> = Vec::new();
    let mut attack_scratch: Vec<AttackTrial> = Vec::new();

    for sweep in 0..max_sweeps {
        let mut improved_this_sweep = false;

        for i in range.clone() {
            let original = params[i];
            for delta in [step, -step] {
                let trial_sse = if i < LINEAR_WEIGHTS {
                    trial_linear(&mut features, i, delta, k, &mut linear_scratch)
                } else {
                    trial_attack(
                        &mut features,
                        i - LINEAR_WEIGHTS,
                        delta,
                        k,
                        &mut attack_scratch,
                    )
                };
                if trial_sse / n as f64 >= best_error {
                    continue;
                }
                // Accept: apply the scratch updates.
                if i < LINEAR_WEIGHTS {
                    apply_linear(&mut features, component_of(i), &linear_scratch);
                } else {
                    apply_attack(&mut features, &attack_scratch);
                }
                params[i] = original + delta;
                best_sse = trial_sse;
                best_error = best_sse / n as f64;
                improved_this_sweep = true;
                break;
            }
        }

        eprintln!("sweep {}: error = {:.6}", sweep + 1, best_error);
        if !improved_this_sweep {
            break;
        }
    }

    (EvalWeights::from_vec(&params), best_error)
}

/// Score a trial change of one linear weight by `delta`, filling
/// `scratch` with the per-position updates to apply on acceptance.
/// Returns the exact sequential SSE of the trial weights.
fn trial_linear(
    features: &mut Features,
    weight_idx: usize,
    delta: i32,
    k: f64,
    scratch: &mut Vec<LinearTrial>,
) -> f64 {
    scratch.clear();
    let comp = component_of(weight_idx);
    let affected = &features.linear[weight_idx];
    let mut total = 0.0;
    let mut ai = 0usize;
    for p in 0..features.eval.len() {
        if ai < affected.len() && affected[ai].0 as usize == p {
            let coeff = affected[ai].1;
            let new_num = features.comp_num[p][comp] + coeff * delta;
            let new_tapered = taper_from_numerator(new_num);
            let new_eval = features.eval[p] - features.comp_tapered[p][comp] + new_tapered;
            let diff = features.result[p] - sigmoid(new_eval as f64, k);
            let contrib = diff * diff;
            scratch.push(LinearTrial {
                pos: p as u32,
                new_num,
                new_eval,
                contrib,
            });
            total += contrib;
            ai += 1;
        } else {
            total += features.contrib[p];
        }
    }
    total
}

fn apply_linear(features: &mut Features, comp: usize, scratch: &[LinearTrial]) {
    for t in scratch {
        let p = t.pos as usize;
        if comp == COMP_KING_SAFETY {
            // Keep the linear part of the king-safety numerator in
            // sync, so later king-attack trials (which rebuild the
            // numerator from it) do not lose shield/open-file steps.
            features.ks_lin_num[p] += t.new_num - features.comp_num[p][comp];
        }
        features.comp_num[p][comp] = t.new_num;
        features.comp_tapered[p][comp] = taper_from_numerator(t.new_num);
        features.eval[p] = t.new_eval;
        features.contrib[p] = t.contrib;
    }
}

fn trial_attack(
    features: &mut Features,
    offset: usize,
    delta: i32,
    k: f64,
    scratch: &mut Vec<AttackTrial>,
) -> f64 {
    scratch.clear();
    let is_mg = attack_is_mg(offset);
    let affected = &features.attack[offset];
    let mut total = 0.0;
    let mut ai = 0usize;
    for p in 0..features.eval.len() {
        if ai < affected.len() && affected[ai].0 as usize == p {
            let [cw, cb] = affected[ai].1;
            let mut new_s = features.danger_s[p];
            let mut new_out = features.danger_out[p];
            if is_mg {
                new_s[0] += cw as i32 * delta;
                new_s[2] += cb as i32 * delta;
                new_out[0] = danger_mg(new_s[0]);
                new_out[2] = danger_mg(new_s[2]);
            } else {
                new_s[1] += cw as i32 * delta;
                new_s[3] += cb as i32 * delta;
                new_out[1] = danger_eg(new_s[1]);
                new_out[3] = danger_eg(new_s[3]);
            }
            let phase = features.phase[p];
            let danger_num =
                phase * (new_out[0] - new_out[2]) + (MAX_PHASE - phase) * (new_out[1] - new_out[3]);
            let new_ks_num = features.ks_lin_num[p] + danger_num;
            let new_tapered = taper_from_numerator(new_ks_num);
            let new_eval =
                features.eval[p] - features.comp_tapered[p][COMP_KING_SAFETY] + new_tapered;
            let diff = features.result[p] - sigmoid(new_eval as f64, k);
            let contrib = diff * diff;
            scratch.push(AttackTrial {
                pos: p as u32,
                new_s,
                new_out,
                new_ks_num,
                new_eval,
                contrib,
            });
            total += contrib;
            ai += 1;
        } else {
            total += features.contrib[p];
        }
    }
    total
}

fn apply_attack(features: &mut Features, scratch: &[AttackTrial]) {
    for t in scratch {
        let p = t.pos as usize;
        features.danger_s[p] = t.new_s;
        features.danger_out[p] = t.new_out;
        features.comp_num[p][COMP_KING_SAFETY] = t.new_ks_num;
        features.comp_tapered[p][COMP_KING_SAFETY] = taper_from_numerator(t.new_ks_num);
        features.eval[p] = t.new_eval;
        features.contrib[p] = t.contrib;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lemonate::Board;

    #[test]
    fn mse_is_near_zero_for_drawn_symmetric_position() {
        // Starting position evaluates to 0 (symmetric), so
        // sigmoid(0, k) = 0.5 for any k - matching a labeled draw
        // (result = 0.5) exactly.
        let board = Board::starting_position();
        let positions = vec![
            LabeledPosition {
                board: board.clone(),
                result: 0.5,
            },
            LabeledPosition { board, result: 0.5 },
        ];
        let error = mean_squared_error(&positions, &EvalWeights::DEFAULT, 1.0);
        assert!(error < 1e-9, "expected ~0 error, got {error}");
    }

    #[test]
    fn mse_is_positive_for_mismatched_predictions() {
        // Starting position (eval 0, predicted 0.5) labeled as a White
        // win (result 1.0) - a deliberate mismatch, so error must be
        // clearly positive.
        let board = Board::starting_position();
        let positions = vec![LabeledPosition { board, result: 1.0 }];
        let error = mean_squared_error(&positions, &EvalWeights::DEFAULT, 1.0);
        assert!(error > 0.2, "expected clearly positive error, got {error}");
    }

    #[test]
    fn fit_k_stays_in_search_range() {
        let board = Board::starting_position();
        let positions = vec![LabeledPosition { board, result: 0.5 }];
        let k = fit_k(&positions, &EvalWeights::DEFAULT);
        assert!(k > 0.0 && k < 3.0, "k out of expected range: {k}");
    }

    #[test]
    fn coordinate_descent_never_increases_error() {
        let board = Board::starting_position();
        let mut positions = Vec::new();
        for i in 0..10 {
            let result = if i % 2 == 0 { 0.5 } else { 0.6 };
            positions.push(LabeledPosition {
                board: board.clone(),
                result,
            });
        }

        let k = fit_k(&positions, &EvalWeights::DEFAULT);
        let initial_error = mean_squared_error(&positions, &EvalWeights::DEFAULT, k);
        let (_tuned, final_error) = coordinate_descent(&positions, &EvalWeights::DEFAULT, k, 3);

        assert!(
            final_error <= initial_error,
            "error increased: {initial_error} -> {final_error}"
        );
    }

    #[test]
    fn coordinate_descent_with_zero_sweeps_is_a_no_op() {
        let board = Board::starting_position();
        let positions = vec![LabeledPosition { board, result: 0.5 }];
        let k = 1.0;
        let initial_error = mean_squared_error(&positions, &EvalWeights::DEFAULT, k);

        let (tuned, final_error) = coordinate_descent(&positions, &EvalWeights::DEFAULT, k, 0);

        assert_eq!(final_error, initial_error);
        assert_eq!(tuned.to_vec(), EvalWeights::DEFAULT.to_vec());
    }

    #[test]
    fn parallel_mse_matches_sequential_reference() {
        let board = Board::starting_position();
        let mut positions = Vec::new();
        for i in 0..50 {
            let result = match i % 3 {
                0 => 1.0,
                1 => 0.0,
                _ => 0.5,
            };
            positions.push(LabeledPosition {
                board: board.clone(),
                result,
            });
        }

        let evaluator = Evaluator::new();
        let mut sequential_total = 0.0;
        for pos in &positions {
            let eval = evaluator.static_eval_white_pov(&pos.board, &EvalWeights::DEFAULT) as f64;
            let predicted = sigmoid(eval, 1.0);
            let diff = pos.result - predicted;
            sequential_total += diff * diff;
        }
        let sequential_mse = sequential_total / positions.len() as f64;

        let parallel_mse = mean_squared_error(&positions, &EvalWeights::DEFAULT, 1.0);
        assert!(
            (sequential_mse - parallel_mse).abs() < 1e-12,
            "sequential {sequential_mse} vs parallel {parallel_mse}"
        );
    }

    #[test]
    fn range_descent_leaves_other_weights_alone() {
        let positions: Vec<_> = (0..6)
            .map(|i| LabeledPosition {
                board: Board::from_fen("6k1/5ppp/8/6NQ/8/8/5PPP/6K1 w - - 0 1").unwrap(),
                result: if i % 2 == 0 { 0.0 } else { 0.5 },
            })
            .collect();
        let range = lemonate::KING_ATTACK_RANGE;
        let (tuned, _) =
            coordinate_descent_range(&positions, &EvalWeights::DEFAULT, 1.0, 2, range.clone(), 4);
        let (a, b) = (tuned.to_vec(), EvalWeights::DEFAULT.to_vec());
        for i in 0..a.len() {
            if !range.contains(&i) {
                assert_eq!(a[i], b[i], "weight {i} outside the range moved");
            }
        }
    }

    #[test]
    fn format_weights_contains_all_const_names() {
        let output = format_weights(&EvalWeights::DEFAULT);
        for name in [
            "MG_PAWN_TABLE",
            "EG_KING_TABLE",
            "DOUBLED_PAWN_MG",
            "PASSED_PAWN_EG",
            "PAWN_SHIELD_CLOSE_MG",
            "SEMI_OPEN_FILE_NEAR_KING_EG",
            "KNIGHT_MOBILITY_MG",
            "QUEEN_MOBILITY_EG",
        ] {
            assert!(output.contains(name), "missing {name} in output:\n{output}");
        }
    }

    #[test]
    fn format_weights_has_expected_line_count() {
        // 12 PST arrays + 10 pawn-structure consts + 8 king-safety
        // scalars + 8 mobility arrays + 2 bishop-pair scalars
        // + 12 king-attack lines = 52 lines.
        let output = format_weights(&EvalWeights::DEFAULT);
        assert_eq!(output.lines().count(), 52);
    }

    #[test]
    fn format_array_round_trips_through_rust_syntax() {
        let formatted = format_array("TEST_ARRAY", &[1, -2, 3]);
        assert_eq!(formatted, "pub const TEST_ARRAY: [i32; 3] = [1, -2, 3];\n");
    }

    /// Diverse positions exercising every eval component (king danger
    /// included) shared by the exactness tests below.
    const POOL_FENS: [&str; 20] = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
        "rnbqkb1r/pppp1ppp/5n2/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 1",
        "r3k2r/ppp2ppp/8/8/8/8/PPP2PPP/R3K2R w KQkq - 0 1",
        "6k1/5ppp/8/6NQ/8/8/5PPP/6K1 w - - 0 1",
        "6k1/5ppp/8/6N1/8/8/5PPP/6K1 w - - 0 1",
        "8/8/8/8/8/4k3/8/4K3 w - - 0 1",
        "8/2p5/3p4/4P3/8/8/5PPP/4K2k w - - 0 1",
        "4k3/pp1bpp2/8/2Q5/3P4/8/PPP2PPP/R3K2R w KQ - 0 1",
        "r2q1rk1/ppp1bppp/2np1n2/6B1/3PP3/2N2N2/PPP2PPP/R2QK2R w KQ - 0 1",
        "8/5kp1/3p3p/2pP4/8/5P2/5KPP/8 w - - 0 1",
        "1q6/8/2k5/8/8/2K5/8/Q7 w - - 0 1",
        "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
        "8/pp3k2/1p1p4/3Pp3/3PP3/8/PP3PPP/6K1 w - - 0 1",
        "6k1/5ppp/7p/8/8/8/5PPP/6K1 w - - 0 1",
        "3r2k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
        "8/8/4k3/8/8/3NK3/8/8 w - - 0 1",
        "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 1",
        "4k3/8/8/3pP3/8/8/8/4K3 w - - 0 1",
    ];

    fn pool_positions() -> Vec<LabeledPosition> {
        POOL_FENS
            .iter()
            .enumerate()
            .map(|(i, fen)| LabeledPosition {
                board: Board::from_fen(fen).unwrap(),
                result: [1.0, 0.0, 0.5][i % 3],
            })
            .collect()
    }

    #[test]
    fn feature_evals_match_evaluator_on_random_weights() {
        // The sparse features must reproduce `static_eval_white_pov`
        // exactly for arbitrary weights, not just the defaults.
        let positions = pool_positions();
        let evaluator = Evaluator::new();
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as i32
        };
        for trial in 0..16 {
            let mut v = Vec::with_capacity(lemonate::WEIGHT_COUNT);
            for i in 0..lemonate::WEIGHT_COUNT {
                let span = if i < 768 {
                    501
                } else if i < 934 {
                    161
                } else {
                    241
                };
                v.push(next().rem_euclid(span) - span / 2);
            }
            let weights = EvalWeights::from_vec(&v);
            let features = Features::build(&positions, &weights);
            for (p, pos) in positions.iter().enumerate() {
                let direct = evaluator.static_eval_white_pov(&pos.board, &weights);
                assert_eq!(
                    features.eval[p], direct,
                    "trial {trial} position {p} ({})",
                    POOL_FENS[p]
                );
            }
        }
    }

    #[test]
    fn feature_descent_matches_reference_evaluator_descent() {
        // The feature-based descent must make exactly the same
        // accept/reject decisions as scoring every trial with the
        // evaluator (the pre-feature algorithm), trial by trial.
        let mut positions = pool_positions();
        positions.extend(pool_positions());
        let k = 1.7;
        let (tuned, final_error) = coordinate_descent(&positions, &EvalWeights::DEFAULT, k, 2);

        // Reference implementation: full evaluator per trial.
        let mut params = EvalWeights::DEFAULT.to_vec();
        let mut best = mean_squared_error(&positions, &EvalWeights::from_vec(&params), k);
        for _sweep in 0..2 {
            let mut improved = false;
            for i in 0..lemonate::WEIGHT_COUNT {
                let original = params[i];
                params[i] = original + 1;
                let mut error = mean_squared_error(&positions, &EvalWeights::from_vec(&params), k);
                if error < best {
                    best = error;
                    improved = true;
                    continue;
                }
                params[i] = original - 1;
                error = mean_squared_error(&positions, &EvalWeights::from_vec(&params), k);
                if error < best {
                    best = error;
                    improved = true;
                    continue;
                }
                params[i] = original;
            }
            if !improved {
                break;
            }
        }
        assert_eq!(
            tuned.to_vec(),
            params,
            "feature descent diverged from reference descent"
        );
        assert!(
            (final_error - best).abs() < 1e-12,
            "{final_error} vs {best}"
        );
    }

    #[test]
    fn golden_dataset_tuned_weights_are_pinned() {
        // Fixed dataset (same generator as the pre-change golden
        // run): 120 positions drawn from POOL_FENS with an LCG.
        // `fit_k` + 3 sweeps must produce exactly the weights the
        // original evaluator-based tuner produced; pinned as the
        // FNV-1a hash of `format_weights` output.
        let mut state = 12345u64;
        let mut positions = Vec::new();
        for _ in 0..120 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let fen = POOL_FENS[((state >> 33) as usize) % POOL_FENS.len()];
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let result = [1.0, 0.0, 0.5][((state >> 33) as usize) % 3];
            positions.push(LabeledPosition {
                board: Board::from_fen(fen).unwrap(),
                result,
            });
        }
        let k = fit_k(&positions, &EvalWeights::DEFAULT);
        let (tuned, _error) = coordinate_descent(&positions, &EvalWeights::DEFAULT, k, 3);
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for b in format_weights(&tuned).as_bytes() {
            hash ^= *b as u64;
            hash = hash.wrapping_mul(0x100_0000_01b3);
        }
        assert_eq!(
            hash, 0x5f8b_3a3c_0ce4_b29e,
            "golden tuned weights changed (k={k})"
        );
    }

    /// Only White has the bishop pair and doubled pawns: in the pool these all cancel out or
    /// are missing.
    fn imbalanced_position() -> LabeledPosition {
        LabeledPosition {
            board: Board::from_fen("4k3/8/8/8/8/2P5/2P5/2B1KB2 w - - 0 1").unwrap(),
            result: 0.5,
        }
    }

    #[test]
    fn incremental_steps_track_evaluator_for_every_weight() {
        // `Features::build` folds whatever it does not model into a per-position constant
        // fixed at the build weights, so checking evals at build time proves nothing. Instead
        // step every weight in turn through trial/apply and compare each position's eval with
        // the evaluator at the stepped weights: a feature that is missing or has the wrong
        // coefficient shows up as a mismatch.
        let mut positions = pool_positions();
        positions.push(imbalanced_position());
        let evaluator = Evaluator::new();
        let mut state = 0x0bad_5eed_1234_5678u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as i32
        };
        let k = 1.3;
        let mut linear_scratch = Vec::new();
        let mut attack_scratch = Vec::new();
        for round in 0..3 {
            let mut params: Vec<i32> = if round == 0 {
                EvalWeights::DEFAULT.to_vec()
            } else {
                (0..lemonate::WEIGHT_COUNT)
                    .map(|i| {
                        let span = if i < 768 {
                            501
                        } else if i < 934 {
                            161
                        } else {
                            241
                        };
                        next().rem_euclid(span) - span / 2
                    })
                    .collect()
            };
            let mut features = Features::build(&positions, &EvalWeights::from_vec(&params));
            features.refresh_contrib(k);
            for i in 0..lemonate::WEIGHT_COUNT {
                let delta = next().rem_euclid(15) - 7;
                if i < LINEAR_WEIGHTS {
                    trial_linear(&mut features, i, delta, k, &mut linear_scratch);
                    apply_linear(&mut features, component_of(i), &linear_scratch);
                } else {
                    trial_attack(
                        &mut features,
                        i - LINEAR_WEIGHTS,
                        delta,
                        k,
                        &mut attack_scratch,
                    );
                    apply_attack(&mut features, &attack_scratch);
                }
                params[i] += delta;
                let weights = EvalWeights::from_vec(&params);
                for (p, pos) in positions.iter().enumerate() {
                    let direct = evaluator.static_eval_white_pov(&pos.board, &weights);
                    assert_eq!(
                        features.eval[p], direct,
                        "round {round}, after stepping weight {i} by {delta}: position {p}"
                    );
                }
            }
        }
    }

    #[test]
    fn every_weight_has_a_feature_in_the_pool() {
        // The step test above only checks weights that some pool position uses; make sure the
        // pool covers the feature classes (one weight per class is enough).
        let mut positions = pool_positions();
        positions.push(imbalanced_position());
        let features = Features::build(&positions, &EvalWeights::DEFAULT);
        // Doubled pawns, a pawn-shield term, each piece's mobility table, the bishop pair.
        let classes = [
            768..770,
            792..794,
            800..818,
            818..846,
            846..876,
            876..932,
            932..933,
            933..934,
        ];
        for range in classes {
            assert!(
                range.clone().any(|w| !features.linear[w].is_empty()),
                "no feature in the pool for weights {range:?}"
            );
        }
        for o in [0, 4, 8, 9, 22, 23] {
            assert!(
                !features.attack[o].is_empty(),
                "king-attack weight {o} has no feature"
            );
        }
    }
}
