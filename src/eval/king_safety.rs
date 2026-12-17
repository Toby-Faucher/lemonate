use crate::Board;
use crate::bitboard::{ADJACENT_FILES, Bitboard, FILE_A, FILE_H, FILES};
use crate::magic::ATTACK_TABLE;
use crate::types::{Color, PieceType, Square};

use super::phase::GamePhase;

// Pawn shield bonuses (centipawns).
pub const PAWN_SHIELD_CLOSE_MG: i32 = 15;
pub const PAWN_SHIELD_CLOSE_EG: i32 = 5;
pub const PAWN_SHIELD_FAR_MG: i32 = 8;
pub const PAWN_SHIELD_FAR_EG: i32 = 2;

// Open file penalties near king.
pub const OPEN_FILE_NEAR_KING_MG: i32 = -25;
pub const OPEN_FILE_NEAR_KING_EG: i32 = -5;
pub const SEMI_OPEN_FILE_NEAR_KING_MG: i32 = -10;
pub const SEMI_OPEN_FILE_NEAR_KING_EG: i32 = -2;

// King attack ("king danger"), after Ethereal's evaluateKings (src/evaluate.c, GPL-3,
// github.com/AndyGrant/Ethereal at 0e47e9b). Starting values are Ethereal's published
// Safety* terms. The danger sum `s` is per phase; the penalty is -s*max(s,0)/720 in the
// middlegame (quadratic) and -max(s,0)/20 in the endgame.

/// Added to the danger sum once per enemy piece that hits the king zone: knight, bishop,
/// rook, queen.
pub const KING_ATTACKER_WEIGHT_MG: [i32; 4] = [48, 24, 36, 30];
pub const KING_ATTACKER_WEIGHT_EG: [i32; 4] = [41, 35, 8, 6];
/// Per enemy attack on the zone, scaled to a 9-square zone.
pub const KING_ATTACK_VALUE_MG: i32 = 45;
pub const KING_ATTACK_VALUE_EG: i32 = 34;
/// Per weak zone square: attacked by the enemy, defended at most once and only by queen or king.
pub const KING_WEAK_SQUARES_MG: i32 = 42;
pub const KING_WEAK_SQUARES_EG: i32 = 41;
/// When the attacker has no queen.
pub const KING_NO_ENEMY_QUEEN_MG: i32 = -237;
pub const KING_NO_ENEMY_QUEEN_EG: i32 = -259;
/// Per safe checking square: knight, bishop, rook, queen.
pub const KING_SAFE_CHECK_MG: [i32; 4] = [112, 59, 90, 93];
pub const KING_SAFE_CHECK_EG: [i32; 4] = [117, 59, 98, 83];
/// Constant offset of the danger sum.
pub const KING_SAFETY_ADJUST_MG: i32 = -74;
pub const KING_SAFETY_ADJUST_EG: i32 = -26;

const fn king_attacks_u64(sq: usize) -> u64 {
    let b = 1u64 << sq;
    let not_a = !FILE_A.0;
    let not_h = !FILE_H.0;
    (b << 8)
        | (b >> 8)
        | (((b << 1) | (b << 9) | (b >> 7)) & not_a)
        | (((b >> 1) | (b >> 9) | (b << 7)) & not_h)
}

/// The king zone, as Ethereal's `KingAreaMasks`: the king's square and its neighbours, one
/// more rank towards the enemy, and one more file when the king is on the a- or h-file.
const KING_ZONE: [[Bitboard; 64]; 2] = {
    let mut t = [[Bitboard(0); 64]; 2];
    let mut sq = 0;
    while sq < 64 {
        let k = king_attacks_u64(sq);
        let base = k | (1u64 << sq);
        let mut w = base | (k << 8);
        let mut b = base | (k >> 8);
        if sq % 8 == 0 {
            w |= w << 1;
            b |= b << 1;
        }
        if sq % 8 == 7 {
            w |= w >> 1;
            b |= b >> 1;
        }
        t[0][sq] = Bitboard(w);
        t[1][sq] = Bitboard(b);
        sq += 1;
    }
    t
};

/// Pawn attacks of `color`: (squares attacked, squares attacked by two pawns).
fn pawn_attacks(pawns: Bitboard, color: Color) -> (Bitboard, Bitboard) {
    let (west, east) = match color {
        Color::White => ((pawns.0 << 7) & !FILE_H.0, (pawns.0 << 9) & !FILE_A.0),
        Color::Black => ((pawns.0 >> 9) & !FILE_H.0, (pawns.0 >> 7) & !FILE_A.0),
    };
    (Bitboard(west | east), Bitboard(west & east))
}

fn king_square(board: &Board, color: Color) -> Square {
    Square::from_index(
        board
            .piece_bitboard(color, PieceType::King)
            .0
            .trailing_zeros() as usize,
    )
}

/// What one side attacks, filled while mobility walks its pieces, and how hard it hits the
/// enemy king zone (Ethereal's `attacked`, `attackedBy2`, `attackedBy` and `kingAttack*`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AttackInfo {
    /// Squares this side attacks.
    pub all: Bitboard,
    /// Squares this side attacks at least twice.
    pub twice: Bitboard,
    /// Squares attacked per piece type (indexed by `PieceType as usize`).
    pub by: [Bitboard; 6],
    /// The enemy king zone minus squares the enemy defends with two pawns.
    target_zone: Bitboard,
    /// Pieces (not pawns) that hit `target_zone`.
    pub zone_attackers: i32,
    /// Attacks on the enemy king zone, counted per piece and square.
    pub zone_attacks: i32,
    pub attacker_weight_mg: i32,
    pub attacker_weight_eg: i32,
}

impl AttackInfo {
    /// Both sides' maps (`[white, black]`), seeded with the kings' and pawns' attacks; pieces
    /// are added by `add_piece`.
    pub fn pair(board: &Board) -> [Self; 2] {
        let kings = [
            king_square(board, Color::White),
            king_square(board, Color::Black),
        ];
        let pawns = [
            pawn_attacks(
                board.piece_bitboard(Color::White, PieceType::Pawn),
                Color::White,
            ),
            pawn_attacks(
                board.piece_bitboard(Color::Black, PieceType::Pawn),
                Color::Black,
            ),
        ];
        let seed = |us: usize| {
            let them = 1 - us;
            let king = ATTACK_TABLE.king_attacks(kings[us]);
            let (pawn, _) = pawns[us];
            let zone = KING_ZONE[them][kings[them].index()];
            let mut by = [Bitboard(0); 6];
            by[PieceType::Pawn as usize] = pawn;
            by[PieceType::King as usize] = king;
            Self {
                all: king | pawn,
                twice: king & pawn,
                by,
                target_zone: zone & !pawns[them].1,
                zone_attackers: 0,
                zone_attacks: (pawn & zone).count_pieces() as i32,
                attacker_weight_mg: 0,
                attacker_weight_eg: 0,
            }
        };
        [seed(0), seed(1)]
    }

    /// Records one knight, bishop, rook or queen and the squares it attacks.
    #[inline]
    pub fn add_piece(&mut self, piece: PieceType, attacks: Bitboard, weights: &super::EvalWeights) {
        self.twice |= self.all & attacks;
        self.all |= attacks;
        self.by[piece as usize] |= attacks;
        let hits = attacks & self.target_zone;
        if hits.is_not_empty() {
            let i = piece as usize - 1;
            self.zone_attacks += hits.count_pieces() as i32;
            self.zone_attackers += 1;
            self.attacker_weight_mg += weights.king_attacker_weight_mg[i];
            self.attacker_weight_eg += weights.king_attacker_weight_eg[i];
        }
    }
}

pub struct KingSafetyEval {
    phase: GamePhase,
}

impl KingSafetyEval {
    pub fn new() -> Self {
        Self {
            phase: GamePhase::new(),
        }
    }

    pub fn evaluate(&self, board: &Board) -> i32 {
        let phase = self.phase.calculate(board);
        self.evaluate_with_phase(board, phase)
    }

    pub fn evaluate_with_phase(&self, board: &Board, phase: i32) -> i32 {
        self.evaluate_with_phase_and_weights(board, phase, &super::EvalWeights::DEFAULT)
    }

    pub fn evaluate_with_phase_and_weights(
        &self,
        board: &Board,
        phase: i32,
        weights: &super::EvalWeights,
    ) -> i32 {
        let attacks = super::MobilityEval::new().attack_infos(board, weights);
        self.evaluate_with_attacks(board, phase, weights, &attacks)
    }

    /// The king safety score given both sides' attack maps (`attacks[color as usize]`,
    /// from [`super::MobilityEval::evaluate_with_attacks`]).
    pub fn evaluate_with_attacks(
        &self,
        board: &Board,
        phase: i32,
        weights: &super::EvalWeights,
        attacks: &[AttackInfo; 2],
    ) -> i32 {
        let (mut w_mg, mut w_eg) = self.evaluate_king_with_weights(board, Color::White, weights);
        let (mut b_mg, mut b_eg) = self.evaluate_king_with_weights(board, Color::Black, weights);
        let (mg, eg) = king_danger(board, Color::White, weights, attacks);
        w_mg += mg;
        w_eg += eg;
        let (mg, eg) = king_danger(board, Color::Black, weights, attacks);
        b_mg += mg;
        b_eg += eg;

        let mg_score = w_mg - b_mg;
        let eg_score = w_eg - b_eg;

        self.phase.taper(mg_score, eg_score, phase)
    }

    #[cfg(test)]
    fn evaluate_king(&self, board: &Board, color: Color) -> (i32, i32) {
        self.evaluate_king_with_weights(board, color, &super::EvalWeights::DEFAULT)
    }

    fn evaluate_king_with_weights(
        &self,
        board: &Board,
        color: Color,
        weights: &super::EvalWeights,
    ) -> (i32, i32) {
        let mut mg = 0;
        let mut eg = 0;

        let king_sq = self.get_king_square(board, color);

        let our_pawns = board.piece_bitboard(color, crate::PieceType::Pawn);
        let enemy_pawns = board.piece_bitboard(color.opposite(), crate::PieceType::Pawn);

        let (shield_mg, shield_eg) =
            self.evaluate_pawn_shield_with_weights(king_sq, our_pawns, color, weights);
        mg += shield_mg;
        eg += shield_eg;

        let (files_mg, files_eg) =
            self.evaluate_open_files_with_weights(king_sq, our_pawns, enemy_pawns, weights);
        mg += files_mg;
        eg += files_eg;

        (mg, eg)
    }

    fn get_king_square(&self, board: &Board, color: Color) -> Square {
        let king_bb = board.piece_bitboard(color, crate::PieceType::King);

        Square::from_index(king_bb.0.trailing_zeros() as usize)
    }

    fn evaluate_pawn_shield_with_weights(
        &self,
        king_sq: Square,
        our_pawns: Bitboard,
        color: Color,
        weights: &super::EvalWeights,
    ) -> (i32, i32) {
        let mut mg = 0;
        let mut eg = 0;

        let king_file = king_sq.file() as usize;
        let king_rank = king_sq.rank();

        let shield_files = FILES[king_file] | ADJACENT_FILES[king_file];
        let shield_pawns = our_pawns & shield_files;

        for pawn_sq in shield_pawns {
            let pawn_rank = pawn_sq.rank();

            let rank_diff = if color == Color::White {
                pawn_rank as i32 - king_rank as i32
            } else {
                king_rank as i32 - pawn_rank as i32
            };

            if rank_diff == 1 {
                mg += weights.pawn_shield_close_mg;
                eg += weights.pawn_shield_close_eg;
            } else if rank_diff == 2 {
                mg += weights.pawn_shield_far_mg;
                eg += weights.pawn_shield_far_eg;
            }
        }

        (mg, eg)
    }

    fn evaluate_open_files_with_weights(
        &self,
        king_sq: Square,
        our_pawns: Bitboard,
        enemy_pawns: Bitboard,
        weights: &super::EvalWeights,
    ) -> (i32, i32) {
        let mut mg = 0;
        let mut eg = 0;

        let king_file = king_sq.file() as usize;

        // The king's file and its neighbours: two files for a king on the a- or h-file.
        for &file_mask in &FILES[king_file.saturating_sub(1)..=(king_file + 1).min(7)] {
            let our_on_file = (our_pawns & file_mask).is_not_empty();
            let enemy_on_file = (enemy_pawns & file_mask).is_not_empty();

            if !our_on_file && !enemy_on_file {
                mg += weights.open_file_near_king_mg;
                eg += weights.open_file_near_king_eg;
            } else if !our_on_file {
                mg += weights.semi_open_file_near_king_mg;
                eg += weights.semi_open_file_near_king_eg;
            }
        }

        (mg, eg)
    }
}

/// The king-attack penalty (mg, eg, both <= 0) for `us`, following Ethereal's
/// `evaluateKings`. Applied only when at least two enemy pieces hit the king zone, or one
/// does and the enemy has a queen.
fn king_danger(
    board: &Board,
    us: Color,
    weights: &super::EvalWeights,
    attacks: &[AttackInfo; 2],
) -> (i32, i32) {
    let them = us.opposite();
    let ours = &attacks[us as usize];
    let theirs = &attacks[them as usize];
    let enemy_queens = board.piece_bitboard(them, PieceType::Queen).count_pieces() as i32;
    if theirs.zone_attackers <= 1 - enemy_queens {
        return (0, 0);
    }
    let king_sq = king_square(board, us);
    let zone = KING_ZONE[us as usize][king_sq.index()];

    // Attacked by them, defended at most once and only by our queen or king.
    let weak = theirs.all
        & !ours.twice
        & (!ours.all | ours.by[PieceType::Queen as usize] | ours.by[PieceType::King as usize]);
    // Ethereal truncates 9.0 * attacks / zone size to an int.
    let scaled_attacks = 9 * theirs.zone_attacks / zone.count_pieces() as i32;
    // Squares a checking piece can land on: not their own piece, and undefended, or weak and
    // attacked twice by them.
    let safe = !board.color_bitboard(them) & (!ours.all | (weak & theirs.twice));

    // Slider lookups only when they have a slider that could use them.
    let occupied = board.all_pieces();
    let queens = theirs.by[PieceType::Queen as usize];
    let knight_threats = ATTACK_TABLE.knight_attacks(king_sq);
    let bishop_threats = if (theirs.by[PieceType::Bishop as usize] | queens).is_not_empty() {
        ATTACK_TABLE.bishop_attacks(king_sq, occupied)
    } else {
        Bitboard(0)
    };
    let rook_threats = if (theirs.by[PieceType::Rook as usize] | queens).is_not_empty() {
        ATTACK_TABLE.rook_attacks(king_sq, occupied)
    } else {
        Bitboard(0)
    };
    let checks = [
        (knight_threats & safe & theirs.by[PieceType::Knight as usize]).count_pieces() as i32,
        (bishop_threats & safe & theirs.by[PieceType::Bishop as usize]).count_pieces() as i32,
        (rook_threats & safe & theirs.by[PieceType::Rook as usize]).count_pieces() as i32,
        ((bishop_threats | rook_threats) & safe & theirs.by[PieceType::Queen as usize])
            .count_pieces() as i32,
    ];
    let weak_in_zone = (weak & zone).count_pieces() as i32;
    let no_queen = (enemy_queens == 0) as i32;

    let mut mg = theirs.attacker_weight_mg
        + weights.king_attack_value_mg * scaled_attacks
        + weights.king_weak_squares_mg * weak_in_zone
        + weights.king_no_enemy_queen_mg * no_queen
        + weights.king_safety_adjust_mg;
    let mut eg = theirs.attacker_weight_eg
        + weights.king_attack_value_eg * scaled_attacks
        + weights.king_weak_squares_eg * weak_in_zone
        + weights.king_no_enemy_queen_eg * no_queen
        + weights.king_safety_adjust_eg;
    for (i, &n) in checks.iter().enumerate() {
        mg += weights.king_safe_check_mg[i] * n;
        eg += weights.king_safe_check_eg[i] * n;
    }
    (-mg * mg.max(0) / 720, -eg.max(0) / 20)
}

impl Default for KingSafetyEval {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_castled_king_with_shield() {
        // White king on g1 with pawns on f2, g2, h2.
        let board = Board::from_fen_unchecked("8/8/8/8/8/8/5PPP/6K1 w - - 0 1").unwrap();
        let eval = KingSafetyEval::new();
        let (mg, eg) = eval.evaluate_king(&board, Color::White);

        // Three close shield pawns.
        assert_eq!(mg, 3 * PAWN_SHIELD_CLOSE_MG);
        assert_eq!(eg, 3 * PAWN_SHIELD_CLOSE_EG);
    }

    #[test]
    fn test_open_file_penalty() {
        // White king on e1, no pawns on e-file.
        let board = Board::from_fen_unchecked("8/8/8/8/8/8/PPP2PPP/4K3 w - - 0 1").unwrap();
        let eval = KingSafetyEval::new();
        let (mg, _) = eval.evaluate_king(&board, Color::White);

        // Open e-file penalty included.
        assert!(mg < 0);
    }

    #[test]
    fn an_edge_king_counts_each_open_file_once() {
        use crate::eval::EvalWeights;

        // No pawns at all: every file near the king is open. A king in the corner has two
        // files near it, a king one file in has three.
        let w = &EvalWeights::DEFAULT;
        let eval = KingSafetyEval::new();
        let none = Bitboard::EMPTY;
        for (file, files) in [(0, 2), (1, 3), (6, 3), (7, 2)] {
            let king = Square::from_coords(file, 0);
            assert_eq!(
                eval.evaluate_open_files_with_weights(king, none, none, w),
                (
                    files * w.open_file_near_king_mg,
                    files * w.open_file_near_king_eg
                ),
                "king on file {file}"
            );
        }
    }

    #[test]
    fn test_symmetric_position() {
        let board =
            Board::from_fen_unchecked("r3k2r/ppp2ppp/8/8/8/8/PPP2PPP/R3K2R w KQkq - 0 1").unwrap();
        let eval = KingSafetyEval::new();
        let score = eval.evaluate(&board);

        // Symmetric structure gives balanced score.
        assert!(score.abs() < 10);
    }

    #[test]
    fn weighted_default_matches_unweighted() {
        use crate::eval::EvalWeights;

        let board = Board::from_fen_unchecked("8/8/8/8/8/8/5PPP/6K1 w - - 0 1").unwrap();
        let eval = KingSafetyEval::new();

        let default = eval.evaluate_king(&board, Color::White);
        let weighted = eval.evaluate_king_with_weights(&board, Color::White, &EvalWeights::DEFAULT);

        assert_eq!(default, weighted);
    }

    fn danger(fen: &str, us: Color) -> (i32, i32) {
        use crate::eval::{EvalWeights, MobilityEval};
        let board = Board::from_fen(fen).unwrap();
        let w = &EvalWeights::DEFAULT;
        let attacks = MobilityEval::new().attack_infos(&board, w);
        king_danger(&board, us, w, &attacks)
    }

    #[test]
    fn king_zone_matches_ethereal_shape() {
        let sq = |s: &str| Square::from_algebraic(s).unwrap();
        let set = |names: &[&str]| {
            let mut b = Bitboard(0);
            for n in names {
                b.set(sq(n));
            }
            b
        };
        // g1: king's 3x3 box plus the rank in front.
        assert_eq!(
            KING_ZONE[Color::White as usize][sq("g1").index()],
            set(&["f1", "g1", "h1", "f2", "g2", "h2", "f3", "g3", "h3"])
        );
        // h8 for Black: widened to the f-file, extended towards rank 6.
        assert_eq!(
            KING_ZONE[Color::Black as usize][sq("h8").index()],
            set(&["f8", "g8", "h8", "f7", "g7", "h7", "f6", "g6", "h6"])
        );
        // e4 for White: 3x4.
        assert_eq!(
            KING_ZONE[Color::White as usize][sq("e4").index()].count_pieces(),
            12
        );
    }

    #[test]
    fn attack_info_tracks_double_attacks_and_zone_hits() {
        use crate::eval::{EvalWeights, MobilityEval};
        // White queen h5 and knight g5 both hit h7 next to the black king on g8.
        let board = Board::from_fen("6k1/5ppp/8/6NQ/8/8/5PPP/6K1 w - - 0 1").unwrap();
        let [white, _] = MobilityEval::new().attack_infos(&board, &EvalWeights::DEFAULT);
        let h7 = Square::from_algebraic("h7").unwrap();
        assert!(white.twice.is_set(h7));
        assert!(white.by[PieceType::Knight as usize].is_set(h7));
        assert!(white.by[PieceType::Queen as usize].is_set(h7));
        assert_eq!(white.zone_attackers, 2);
        assert_eq!(
            white.attacker_weight_mg,
            KING_ATTACKER_WEIGHT_MG[0] + KING_ATTACKER_WEIGHT_MG[3]
        );
    }

    #[test]
    fn danger_needs_two_attackers_or_a_queen() {
        // A lone knight near the king, no white queen: no penalty.
        assert_eq!(
            danger("6k1/5ppp/8/6N1/8/8/5PPP/6K1 w - - 0 1", Color::Black),
            (0, 0)
        );
        // Queen and knight on h7: a large middlegame penalty.
        let (mg, eg) = danger("6k1/5ppp/8/6NQ/8/8/5PPP/6K1 w - - 0 1", Color::Black);
        assert!(mg < -50, "mg {mg}");
        assert!(eg <= 0, "eg {eg}");
        // White's own king is not attacked.
        assert_eq!(
            danger("6k1/5ppp/8/6NQ/8/8/5PPP/6K1 w - - 0 1", Color::White),
            (0, 0)
        );
    }

    #[test]
    fn danger_grows_with_more_attackers() {
        let two = danger("6k1/5ppp/8/6NQ/8/8/5PPP/6K1 w - - 0 1", Color::Black).0;
        let three = danger("6k1/5ppp/8/6NQ/8/3B4/5PPP/6K1 w - - 0 1", Color::Black).0;
        assert!(three < two, "two {two}, three {three}");
    }

    #[test]
    fn evaluator_scores_the_attack() {
        use crate::eval::{EvalWeights, Evaluator};
        let fen = "6k1/5ppp/8/6NQ/8/8/5PPP/6K1 w - - 0 1";
        let board = Board::from_fen(fen).unwrap();
        let mut off = EvalWeights::DEFAULT;
        off.king_attacker_weight_mg = [0; 4];
        off.king_attack_value_mg = 0;
        off.king_weak_squares_mg = 0;
        off.king_safe_check_mg = [0; 4];
        off.king_safety_adjust_mg = -10_000;
        let e = Evaluator::new();
        let with = e.static_eval_white_pov(&board, &EvalWeights::DEFAULT);
        let without = e.static_eval_white_pov(&board, &off);
        assert!(with > without + 30, "with {with}, without {without}");
        // The cached hot path and the standalone king-safety path agree.
        let ks = KingSafetyEval::new();
        let phase = super::super::GamePhase::new().calculate(&board);
        let attacks = super::super::MobilityEval::new().attack_infos(&board, &EvalWeights::DEFAULT);
        assert_eq!(
            ks.evaluate_with_phase_and_weights(&board, phase, &EvalWeights::DEFAULT),
            ks.evaluate_with_attacks(&board, phase, &EvalWeights::DEFAULT, &attacks)
        );
    }

    #[test]
    fn known_fen_scores_unchanged() {
        let cases = [
            (
                "r1bqkbnr/pppppppp/8/8/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 1",
                -14,
            ),
            (
                "r1bqk2r/pp1nbppp/2p2n2/3p4/3P4/2N1PN2/PPP1BPPP/R1BQK2R w KQ - 0 1",
                18,
            ),
        ];
        let eval = KingSafetyEval::new();
        for (fen, expected) in cases {
            let board = Board::from_fen_unchecked(fen).unwrap();
            assert_eq!(eval.evaluate(&board), expected, "mismatch for {}", fen);
        }
    }
}
