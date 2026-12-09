use crate::Board;
#[cfg(test)]
use crate::bitboard::{ADJACENT_FILES, FILES, RANKS};
use crate::bitboard::{Bitboard, FILE_A, FILE_H};
use crate::types::Color;
#[cfg(test)]
use crate::types::Square;

use super::phase::GamePhase;

// The production path below computes passed/connected/backward pawns
// bitboard-parallel (fills and shifts). The mask tables are kept only
// for the `#[cfg(test)]` reference helpers the unit tests assert against.
#[cfg(test)]
const fn build_passed_masks() -> [[u64; 64]; 2] {
    let mut tables = [[0u64; 64]; 2];
    let mut sq = 0usize;
    while sq < 64 {
        let file = sq & 7;
        let rank = sq >> 3;
        let blocking = FILES[file].0 | ADJACENT_FILES[file].0;
        // White front span: ranks above the pawn.
        let mut white_front = 0u64;
        let mut r = rank + 1;
        while r < 8 {
            white_front |= RANKS[r].0;
            r += 1;
        }
        tables[0][sq] = blocking & white_front;
        // Black front span: ranks below the pawn.
        let mut black_front = 0u64;
        let mut r2 = 0usize;
        while r2 < rank {
            black_front |= RANKS[r2].0;
            r2 += 1;
        }
        tables[1][sq] = blocking & black_front;
        sq += 1;
    }
    tables
}

#[cfg(test)]
const fn connected_bit(file: isize, rank: isize) -> u64 {
    if file >= 0 && file < 8 && rank >= 0 && rank < 8 {
        1u64 << ((rank as usize) * 8 + (file as usize))
    } else {
        0
    }
}

#[cfg(test)]
const fn build_connected_masks() -> [[u64; 64]; 2] {
    let mut tables = [[0u64; 64]; 2];
    let mut sq = 0usize;
    while sq < 64 {
        let file = (sq & 7) as isize;
        let rank = (sq >> 3) as isize;
        // White support rank is one below, Black one above; same-rank
        // neighbours count for both colors.
        tables[0][sq] = connected_bit(file - 1, rank)
            | connected_bit(file - 1, rank - 1)
            | connected_bit(file + 1, rank)
            | connected_bit(file + 1, rank - 1);
        tables[1][sq] = connected_bit(file - 1, rank)
            | connected_bit(file - 1, rank + 1)
            | connected_bit(file + 1, rank)
            | connected_bit(file + 1, rank + 1);
        sq += 1;
    }
    tables
}

#[cfg(test)]
static PASSED_MASK: [[u64; 64]; 2] = build_passed_masks();
#[cfg(test)]
static CONNECTED_MASK: [[u64; 64]; 2] = build_connected_masks();

/// Fill towards rank 8 (every square north-or-equal of a set bit's file).
#[inline(always)]
fn fill_north(mut x: u64) -> u64 {
    x |= x << 8;
    x |= x << 16;
    x |= x << 32;
    x
}

/// Fill towards rank 1.
#[inline(always)]
fn fill_south(mut x: u64) -> u64 {
    x |= x >> 8;
    x |= x >> 16;
    x |= x >> 32;
    x
}

// Penalty/bonus values (centipawns)
// Tuned values - adjust based on testing
pub const DOUBLED_PAWN_MG: i32 = -10;
pub const DOUBLED_PAWN_EG: i32 = -20;

pub const ISOLATED_PAWN_MG: i32 = -15;
pub const ISOLATED_PAWN_EG: i32 = -10;

pub const BACKWARD_PAWN_MG: i32 = -10;
pub const BACKWARD_PAWN_EG: i32 = -15;

// Rank 1 and 8 are impossible for pawns
pub const PASSED_PAWN_MG: [i32; 8] = [0, 5, 10, 20, 35, 60, 100, 0];
pub const PASSED_PAWN_EG: [i32; 8] = [0, 10, 20, 40, 70, 120, 200, 0];

pub const CONNECTED_PAWN_MG: i32 = 5;
pub const CONNECTED_PAWN_EG: i32 = 10;

pub struct PawnStructureEval {
    phase: GamePhase,
}

impl PawnStructureEval {
    pub fn new() -> Self {
        Self {
            phase: GamePhase::new(),
        }
    }

    //TODO: ill deal with this later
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
        let white_pawns = board.piece_bitboard(Color::White, crate::PieceType::Pawn);
        let black_pawns = board.piece_bitboard(Color::Black, crate::PieceType::Pawn);
        let (mg, eg) = self.terms(white_pawns, black_pawns, weights);
        self.taper(mg, eg, phase)
    }

    /// Taper `(mg, eg)` pawn terms by `phase`, as `evaluate_with_phase_and_weights` does.
    pub fn taper(&self, mg: i32, eg: i32, phase: i32) -> i32 {
        self.phase.taper(mg, eg, phase)
    }

    /// The untapered `(mg, eg)` pawn-structure score from White's view. It depends only on
    /// the two pawn bitboards (and the weights), which is what makes [`PawnTable`] exact.
    pub fn terms(
        &self,
        white_pawns: Bitboard,
        black_pawns: Bitboard,
        weights: &super::EvalWeights,
    ) -> (i32, i32) {
        let mut mg_score = 0;
        let mut eg_score = 0;

        let (w_mg, w_eg) =
            self.evaluate_pawns_with_weights(white_pawns, black_pawns, Color::White, weights);
        mg_score += w_mg;
        eg_score += w_eg;

        let (b_mg, b_eg) =
            self.evaluate_pawns_with_weights(black_pawns, white_pawns, Color::Black, weights);
        mg_score -= b_mg;
        eg_score -= b_eg;

        (mg_score, eg_score)
    }

    #[cfg(test)]
    fn evaluate_pawns(
        &self,
        our_pawns: Bitboard,
        enemy_pawns: Bitboard,
        color: Color,
    ) -> (i32, i32) {
        self.evaluate_pawns_with_weights(
            our_pawns,
            enemy_pawns,
            color,
            &super::EvalWeights::DEFAULT,
        )
    }

    fn evaluate_pawns_with_weights(
        &self,
        our_pawns: Bitboard,
        enemy_pawns: Bitboard,
        color: Color,
        weights: &super::EvalWeights,
    ) -> (i32, i32) {
        let p = our_pawns.0;
        let e = enemy_pawns.0;
        let pawn_count = p.count_ones() as i32;

        // Bitboard-parallel passed / connected / backward / has-adjacent sets.
        // `adj_p` holds the squares one file to either side of our pawns
        // (same rank); source-file masks stop edge wraps.
        let adj_p = ((p & !FILE_H.0) << 1) | ((p & !FILE_A.0) >> 1);
        let adj_e = e | ((e & !FILE_H.0) << 1) | ((e & !FILE_A.0) >> 1);
        let fill_adj_n = fill_north(adj_p);
        let fill_adj_s = fill_south(adj_p);
        let has_adjacent = p & (fill_adj_n | fill_adj_s);
        let (passed, connected, backward) = if color == Color::White {
            // An enemy pawn blocks a passed pawn from an adjacent-or-same
            // file on a higher rank: fill `adj_e` south from one rank
            // below each enemy pawn (strictly-higher test).
            let passed = p & !fill_south(adj_e >> 8);
            // Support: same-rank neighbours, or one rank below-either side.
            let support = adj_p | ((p & !FILE_H.0) << 9) | ((p & !FILE_A.0) << 7);
            let connected = p & support;
            // Backward: unconnected, has an adjacent pawn, every adjacent
            // pawn ahead (none at-or-behind: `fill_adj_n` marks pawns with
            // an adjacent pawn at their rank or below), and an enemy pawn
            // attacks the stop square (two ranks ahead, adjacent file).
            let attackers = ((e & !FILE_A.0) >> 17) | ((e & !FILE_H.0) >> 15);
            let backward = p & !connected & has_adjacent & !(p & fill_adj_n) & attackers;
            (passed, connected, backward)
        } else {
            let passed = p & !fill_north(adj_e << 8);
            let support = adj_p | ((p & !FILE_H.0) >> 7) | ((p & !FILE_A.0) >> 9);
            let connected = p & support;
            let attackers = ((e & !FILE_A.0) << 15) | ((e & !FILE_H.0) << 17);
            let backward = p & !connected & has_adjacent & !(p & fill_adj_s) & attackers;
            (passed, connected, backward)
        };

        // Doubled: a pawn is a singleton iff no friendly pawn stands below
        // or above it in its file, i.e. it has neither a rank-1 neighbour
        // in fill_north(p) nor a rank+1 neighbour in fill_south(p) shifted
        // into place. Every non-singleton pawn stands in a file with
        // count >= 2, so doubled = pawns - singletons. Isolated pawns are
        // exactly those with no adjacent-file pawn (`has_adjacent`).
        let singleton = p & !((fill_north(p) << 8) | (fill_south(p) >> 8));
        let doubled = pawn_count - singleton.count_ones() as i32;
        let isolated = pawn_count - has_adjacent.count_ones() as i32;
        let mut mg_score = weights.doubled_pawn_mg * doubled + weights.isolated_pawn_mg * isolated;
        let mut eg_score = weights.doubled_pawn_eg * doubled + weights.isolated_pawn_eg * isolated;

        let n_connected = connected.count_ones() as i32;
        mg_score += weights.connected_pawn_mg * n_connected;
        eg_score += weights.connected_pawn_eg * n_connected;
        let n_backward = backward.count_ones() as i32;
        mg_score += weights.backward_pawn_mg * n_backward;
        eg_score += weights.backward_pawn_eg * n_backward;

        // Passed bonuses are rank-weighted; only passed pawns are walked.
        let mut rest = passed;
        while rest != 0 {
            let idx = rest.trailing_zeros() as usize;
            rest &= rest - 1;
            let eval_rank = if color == Color::White {
                idx >> 3
            } else {
                7 - (idx >> 3)
            };
            mg_score += weights.passed_pawn_mg[eval_rank];
            eg_score += weights.passed_pawn_eg[eval_rank];
        }

        (mg_score, eg_score)
    }

    #[cfg(test)]
    fn is_passed_pawn(&self, sq: Square, enemy_pawns: Bitboard, color: Color) -> bool {
        (enemy_pawns.0 & PASSED_MASK[color as usize][sq.index()]) == 0
    }

    #[cfg(test)]
    fn is_connected_pawn(&self, sq: Square, our_pawns: Bitboard, color: Color) -> bool {
        (our_pawns.0 & CONNECTED_MASK[color as usize][sq.index()]) != 0
    }

    #[cfg(test)]
    fn is_backward_pawn(
        &self,
        sq: Square,
        our_pawns: Bitboard,
        enemy_pawns: Bitboard,
        color: Color,
    ) -> bool {
        let file = sq.file() as usize;
        let rank = sq.rank();

        if self.is_connected_pawn(sq, our_pawns, color) {
            return false;
        }

        let adjacent = our_pawns & ADJACENT_FILES[file];
        if adjacent.is_empty() {
            return false; // Isolated, not backward
        }

        let mut adj = adjacent;
        while adj.0 != 0 {
            let adj_sq = adj.pop_lsb().unwrap();
            let adj_rank = adj_sq.rank();

            let is_ahead = if color == Color::White {
                adj_rank > rank
            } else {
                adj_rank < rank
            };

            if !is_ahead {
                return false; // Found a pawn not ahead, so not backward
            }
        }

        let stop_rank = if color == Color::White {
            rank + 1
        } else {
            rank.wrapping_sub(1)
        };
        if stop_rank >= 8 {
            return false;
        }

        let enemy_attack_files = ADJACENT_FILES[file];
        let enemy_attack_rank = if color == Color::White {
            if stop_rank + 1 < 8 {
                RANKS[(stop_rank + 1) as usize]
            } else {
                Bitboard::EMPTY
            }
        } else {
            if stop_rank > 0 {
                RANKS[(stop_rank - 1) as usize]
            } else {
                Bitboard::EMPTY
            }
        };

        let enemy_attackers = enemy_pawns & enemy_attack_files & enemy_attack_rank;
        enemy_attackers.is_not_empty()
    }
}

impl Default for PawnStructureEval {
    fn default() -> Self {
        Self::new()
    }
}

/// Number of [`PawnTable`] slots (a power of two).
const PAWN_TABLE_SIZE: usize = 1 << 14;

/// Cache of untapered pawn-structure terms for the default weights, keyed by the exact pair
/// of pawn bitboards. Pawn structure changes on few moves, so most nodes hit. The key is the
/// full bitboards, not a hash, so a hit always returns what [`PawnStructureEval::terms`]
/// would: the cache can change speed, never the score.
pub struct PawnTable {
    entries: Box<[PawnEntry]>,
}

#[derive(Clone, Copy, Default)]
struct PawnEntry {
    white: u64,
    black: u64,
    mg: i32,
    eg: i32,
}

impl PawnTable {
    pub fn new() -> Self {
        // An all-zero slot is a valid entry: no pawns scores (0, 0).
        Self {
            entries: vec![PawnEntry::default(); PAWN_TABLE_SIZE].into_boxed_slice(),
        }
    }

    /// The default-weight terms for this pawn structure, computed with `compute` on a miss.
    #[inline]
    pub fn terms(
        &mut self,
        white: Bitboard,
        black: Bitboard,
        compute: impl FnOnce() -> (i32, i32),
    ) -> (i32, i32) {
        let key = (white.0 ^ black.0.rotate_left(32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let slot = &mut self.entries[(key >> (64 - PAWN_TABLE_SIZE.trailing_zeros())) as usize];
        if slot.white != white.0 || slot.black != black.0 {
            let (mg, eg) = compute();
            *slot = PawnEntry {
                white: white.0,
                black: black.0,
                mg,
                eg,
            };
        }
        (slot.mg, slot.eg)
    }
}

impl Default for PawnTable {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Board;
    use crate::types::{Color, Square};

    // ==================== Doubled Pawns Tests ====================

    #[test]
    fn test_doubled_pawns_detected() {
        // Two white pawns on the e-file (e2 and e4) with black pawns to block passed pawn bonus
        let board = Board::from_fen_unchecked("8/4p3/8/8/4P3/8/4P3/8 w - - 0 1").unwrap();
        let eval = PawnStructureEval::new();
        let (mg, eg) = eval.evaluate_pawns(
            board.piece_bitboard(Color::White, crate::PieceType::Pawn),
            board.piece_bitboard(Color::Black, crate::PieceType::Pawn),
            Color::White,
        );

        // Both pawns are doubled and isolated
        // e2: doubled (-10 MG) + isolated (-15 MG) = -25 MG
        // e4: doubled (-10 MG) + isolated (-15 MG) = -25 MG
        // Total: -50 MG
        let expected_mg = 2 * (DOUBLED_PAWN_MG + ISOLATED_PAWN_MG);
        let expected_eg = 2 * (DOUBLED_PAWN_EG + ISOLATED_PAWN_EG);
        assert_eq!(mg, expected_mg);
        assert_eq!(eg, expected_eg);
    }

    #[test]
    fn test_tripled_pawns_detected() {
        // Three white pawns on the e-file, black pawn to block passed
        let board = Board::from_fen_unchecked("8/4p3/8/4P3/4P3/8/4P3/8 w - - 0 1").unwrap();
        let eval = PawnStructureEval::new();
        let (mg, eg) = eval.evaluate_pawns(
            board.piece_bitboard(Color::White, crate::PieceType::Pawn),
            board.piece_bitboard(Color::Black, crate::PieceType::Pawn),
            Color::White,
        );

        // All three pawns are doubled and isolated
        let expected_mg = 3 * (DOUBLED_PAWN_MG + ISOLATED_PAWN_MG);
        let expected_eg = 3 * (DOUBLED_PAWN_EG + ISOLATED_PAWN_EG);
        assert_eq!(mg, expected_mg);
        assert_eq!(eg, expected_eg);
    }

    #[test]
    fn test_no_doubled_pawns_with_blockers() {
        // Pawns on different files with enemy blockers
        let board = Board::from_fen_unchecked("8/p1p1p1p1/8/8/8/8/P1P1P1P1/8 w - - 0 1").unwrap();
        let eval = PawnStructureEval::new();
        let (mg, eg) = eval.evaluate_pawns(
            board.piece_bitboard(Color::White, crate::PieceType::Pawn),
            board.piece_bitboard(Color::Black, crate::PieceType::Pawn),
            Color::White,
        );

        // Pawns on a, c, e, g files - all isolated, no doubled, not passed (blocked)
        let expected_mg = 4 * ISOLATED_PAWN_MG;
        let expected_eg = 4 * ISOLATED_PAWN_EG;
        assert_eq!(mg, expected_mg);
        assert_eq!(eg, expected_eg);
    }

    // ==================== Isolated Pawns Tests ====================

    #[test]
    fn test_isolated_pawn_detected() {
        // Single pawn on a-file with black pawn blocking
        let board = Board::from_fen_unchecked("8/p7/8/8/8/8/P7/8 w - - 0 1").unwrap();
        let eval = PawnStructureEval::new();
        let (mg, eg) = eval.evaluate_pawns(
            board.piece_bitboard(Color::White, crate::PieceType::Pawn),
            board.piece_bitboard(Color::Black, crate::PieceType::Pawn),
            Color::White,
        );

        // Isolated pawn penalty only
        assert_eq!(mg, ISOLATED_PAWN_MG);
        assert_eq!(eg, ISOLATED_PAWN_EG);
    }

    #[test]
    fn test_not_isolated_with_adjacent_pawn() {
        // Pawns on adjacent files (d2 and e2) with blockers
        let board = Board::from_fen_unchecked("8/3pp3/8/8/8/8/3PP3/8 w - - 0 1").unwrap();
        let eval = PawnStructureEval::new();
        let (mg, eg) = eval.evaluate_pawns(
            board.piece_bitboard(Color::White, crate::PieceType::Pawn),
            board.piece_bitboard(Color::Black, crate::PieceType::Pawn),
            Color::White,
        );

        // Connected pawns bonus, no isolated penalty
        let expected_mg = 2 * CONNECTED_PAWN_MG;
        let expected_eg = 2 * CONNECTED_PAWN_EG;
        assert_eq!(mg, expected_mg);
        assert_eq!(eg, expected_eg);
    }

    #[test]
    fn test_isolated_pawn_on_h_file() {
        // Single pawn on h-file with blocker
        let board = Board::from_fen_unchecked("8/7p/8/8/8/8/7P/8 w - - 0 1").unwrap();
        let eval = PawnStructureEval::new();
        let (mg, eg) = eval.evaluate_pawns(
            board.piece_bitboard(Color::White, crate::PieceType::Pawn),
            board.piece_bitboard(Color::Black, crate::PieceType::Pawn),
            Color::White,
        );

        // Isolated pawn penalty only
        assert_eq!(mg, ISOLATED_PAWN_MG);
        assert_eq!(eg, ISOLATED_PAWN_EG);
    }

    // ==================== Passed Pawns Tests ====================

    #[test]
    fn test_passed_pawn_no_blockers() {
        // White pawn on e5, no black pawns
        let board = Board::from_fen_unchecked("8/8/8/4P3/8/8/8/8 w - - 0 1").unwrap();
        let eval = PawnStructureEval::new();

        let sq = Square::from_algebraic("e5").unwrap();
        let enemy_pawns = board.piece_bitboard(Color::Black, crate::PieceType::Pawn);

        assert!(eval.is_passed_pawn(sq, enemy_pawns, Color::White));
    }

    #[test]
    fn test_passed_pawn_blocked_by_enemy() {
        // White pawn on e5, black pawn on e6
        let board = Board::from_fen_unchecked("8/8/4p3/4P3/8/8/8/8 w - - 0 1").unwrap();
        let eval = PawnStructureEval::new();

        let sq = Square::from_algebraic("e5").unwrap();
        let enemy_pawns = board.piece_bitboard(Color::Black, crate::PieceType::Pawn);

        assert!(!eval.is_passed_pawn(sq, enemy_pawns, Color::White));
    }

    #[test]
    fn test_passed_pawn_blocked_on_adjacent_file() {
        // White pawn on e5, black pawn on d6
        let board = Board::from_fen_unchecked("8/8/3p4/4P3/8/8/8/8 w - - 0 1").unwrap();
        let eval = PawnStructureEval::new();

        let sq = Square::from_algebraic("e5").unwrap();
        let enemy_pawns = board.piece_bitboard(Color::Black, crate::PieceType::Pawn);

        assert!(!eval.is_passed_pawn(sq, enemy_pawns, Color::White));
    }

    #[test]
    fn test_passed_pawn_enemy_behind() {
        // White pawn on e5, black pawn on e4 (behind)
        let board = Board::from_fen_unchecked("8/8/8/4P3/4p3/8/8/8 w - - 0 1").unwrap();
        let eval = PawnStructureEval::new();

        let sq = Square::from_algebraic("e5").unwrap();
        let enemy_pawns = board.piece_bitboard(Color::Black, crate::PieceType::Pawn);

        assert!(eval.is_passed_pawn(sq, enemy_pawns, Color::White));
    }

    #[test]
    fn test_passed_pawn_black() {
        // Black pawn on e4, no white pawns
        let board = Board::from_fen_unchecked("8/8/8/8/4p3/8/8/8 w - - 0 1").unwrap();
        let eval = PawnStructureEval::new();

        let sq = Square::from_algebraic("e4").unwrap();
        let enemy_pawns = board.piece_bitboard(Color::White, crate::PieceType::Pawn);

        assert!(eval.is_passed_pawn(sq, enemy_pawns, Color::Black));
    }

    #[test]
    fn test_passed_pawn_bonus_by_rank_white() {
        // Passed pawn on 6th rank (eval_rank 5 for white)
        let board = Board::from_fen_unchecked("8/8/4P3/8/8/8/8/8 w - - 0 1").unwrap();
        let eval = PawnStructureEval::new();
        let (mg, eg) = eval.evaluate_pawns(
            board.piece_bitboard(Color::White, crate::PieceType::Pawn),
            board.piece_bitboard(Color::Black, crate::PieceType::Pawn),
            Color::White,
        );

        // Pawn on rank 6 (eval_rank 5 for white) plus isolated penalty
        let expected_mg = PASSED_PAWN_MG[5] + ISOLATED_PAWN_MG;
        let expected_eg = PASSED_PAWN_EG[5] + ISOLATED_PAWN_EG;
        assert_eq!(mg, expected_mg);
        assert_eq!(eg, expected_eg);
    }

    // ==================== Connected Pawns Tests ====================

    #[test]
    fn test_connected_pawns_side_by_side() {
        // Pawns on d4 and e4
        let board = Board::from_fen_unchecked("8/8/8/8/3PP3/8/8/8 w - - 0 1").unwrap();
        let eval = PawnStructureEval::new();

        let d4 = Square::from_algebraic("d4").unwrap();
        let e4 = Square::from_algebraic("e4").unwrap();
        let our_pawns = board.piece_bitboard(Color::White, crate::PieceType::Pawn);

        assert!(eval.is_connected_pawn(d4, our_pawns, Color::White));
        assert!(eval.is_connected_pawn(e4, our_pawns, Color::White));
    }

    #[test]
    fn test_connected_pawns_defender_behind() {
        // Pawn on e4 defended by d3
        // is_connected_pawn checks (file-1, rank) and (file-1, rank-1)
        // e4 checks d4, d3, f4, f3 - d3 is at (3, 2)
        let board = Board::from_fen_unchecked("8/8/8/8/4P3/3P4/8/8 w - - 0 1").unwrap();
        let eval = PawnStructureEval::new();

        let d3 = Square::from_algebraic("d3").unwrap();
        let e4 = Square::from_algebraic("e4").unwrap();
        let our_pawns = board.piece_bitboard(Color::White, crate::PieceType::Pawn);

        // e4 finds d3 (checking one rank behind on adjacent file)
        assert!(eval.is_connected_pawn(e4, our_pawns, Color::White));
        // d3 checks c3, c2, e3, e2 - e4 is not checked, so d3 is NOT connected
        assert!(!eval.is_connected_pawn(d3, our_pawns, Color::White));
    }

    #[test]
    fn test_not_connected_pawns() {
        // Pawns on d2 and f2 (not connected - gap between)
        let board = Board::from_fen_unchecked("8/8/8/8/8/8/3P1P2/8 w - - 0 1").unwrap();
        let eval = PawnStructureEval::new();

        let d2 = Square::from_algebraic("d2").unwrap();
        let f2 = Square::from_algebraic("f2").unwrap();
        let our_pawns = board.piece_bitboard(Color::White, crate::PieceType::Pawn);

        assert!(!eval.is_connected_pawn(d2, our_pawns, Color::White));
        assert!(!eval.is_connected_pawn(f2, our_pawns, Color::White));
    }

    #[test]
    fn test_connected_pawn_chain() {
        // Pawn chain: c3, d4, e5
        // c3 checks b3, b2, d3, d2 - none present, NOT connected
        // d4 checks c4, c3, e4, e3 - c3 present, CONNECTED
        // e5 checks d5, d4, f5, f4 - d4 present, CONNECTED
        let board = Board::from_fen_unchecked("8/8/8/4P3/3P4/2P5/8/8 w - - 0 1").unwrap();
        let eval = PawnStructureEval::new();

        let c3 = Square::from_algebraic("c3").unwrap();
        let d4 = Square::from_algebraic("d4").unwrap();
        let e5 = Square::from_algebraic("e5").unwrap();
        let our_pawns = board.piece_bitboard(Color::White, crate::PieceType::Pawn);

        // c3 is the base of the chain - has no defender behind
        assert!(!eval.is_connected_pawn(c3, our_pawns, Color::White));
        // d4 is defended by c3
        assert!(eval.is_connected_pawn(d4, our_pawns, Color::White));
        // e5 is defended by d4
        assert!(eval.is_connected_pawn(e5, our_pawns, Color::White));
    }

    // ==================== Backward Pawns Tests ====================

    #[test]
    fn test_backward_pawn_basic() {
        // White pawn on e3, friendly pawns on d4 and f4 (both ahead)
        // Black pawn on d5 attacks e4 (the stop square)
        let board = Board::from_fen_unchecked("8/8/8/3p4/3P1P2/4P3/8/8 w - - 0 1").unwrap();
        let eval = PawnStructureEval::new();

        let e3 = Square::from_algebraic("e3").unwrap();
        let our_pawns = board.piece_bitboard(Color::White, crate::PieceType::Pawn);
        let enemy_pawns = board.piece_bitboard(Color::Black, crate::PieceType::Pawn);

        assert!(eval.is_backward_pawn(e3, our_pawns, enemy_pawns, Color::White));
    }

    #[test]
    fn test_not_backward_when_connected() {
        // Pawn on e4 with pawn on d4 - connected, so not backward
        let board = Board::from_fen_unchecked("8/8/8/8/3PP3/8/8/8 w - - 0 1").unwrap();
        let eval = PawnStructureEval::new();

        let e4 = Square::from_algebraic("e4").unwrap();
        let our_pawns = board.piece_bitboard(Color::White, crate::PieceType::Pawn);
        let enemy_pawns = board.piece_bitboard(Color::Black, crate::PieceType::Pawn);

        assert!(!eval.is_backward_pawn(e4, our_pawns, enemy_pawns, Color::White));
    }

    #[test]
    fn test_not_backward_when_isolated() {
        // Single isolated pawn - isolated, not backward
        let board = Board::from_fen_unchecked("8/8/8/8/4P3/8/8/8 w - - 0 1").unwrap();
        let eval = PawnStructureEval::new();

        let e4 = Square::from_algebraic("e4").unwrap();
        let our_pawns = board.piece_bitboard(Color::White, crate::PieceType::Pawn);
        let enemy_pawns = board.piece_bitboard(Color::Black, crate::PieceType::Pawn);

        assert!(!eval.is_backward_pawn(e4, our_pawns, enemy_pawns, Color::White));
    }

    #[test]
    fn test_not_backward_friendly_pawn_behind() {
        // e4 with d3 behind - not backward since d3 is behind e4
        let board = Board::from_fen_unchecked("8/8/8/8/4P3/3P4/8/8 w - - 0 1").unwrap();
        let eval = PawnStructureEval::new();

        let e4 = Square::from_algebraic("e4").unwrap();
        let our_pawns = board.piece_bitboard(Color::White, crate::PieceType::Pawn);
        let enemy_pawns = board.piece_bitboard(Color::Black, crate::PieceType::Pawn);

        assert!(!eval.is_backward_pawn(e4, our_pawns, enemy_pawns, Color::White));
    }

    #[test]
    fn test_backward_pawn_black() {
        // Black pawn on e6 with an adjacent own pawn ahead on d5,
        // and a white pawn on d4 attacking the e5 stop square.
        // e6 is not defended from behind (black defenders would be on
        // rank 7), so it is backward.
        let board = Board::from_fen_unchecked("8/8/4p3/3p4/3P4/8/8/8 w - - 0 1").unwrap();
        let eval = PawnStructureEval::new();

        let e6 = Square::from_algebraic("e6").unwrap();
        let our_pawns = board.piece_bitboard(Color::Black, crate::PieceType::Pawn);
        let enemy_pawns = board.piece_bitboard(Color::White, crate::PieceType::Pawn);

        // e6 (file 4, rank 5) checks: d6, d7, f6, f7 - none present, not connected
        // adjacent pawn d5 (rank 4) is ahead of e6 for Black
        // stop square e5 is attacked by white pawn d4
        assert!(eval.is_backward_pawn(e6, our_pawns, enemy_pawns, Color::Black));

        // Mirror check: white pawn on e3 with adjacent own pawn ahead on d4
        // and black pawn on d5 attacking e4 is also backward (symmetry).
        let board_w = Board::from_fen_unchecked("8/8/8/3p4/3P4/4P3/8/8 w - - 0 1").unwrap();
        let e3 = Square::from_algebraic("e3").unwrap();
        let our_w = board_w.piece_bitboard(Color::White, crate::PieceType::Pawn);
        let enemy_w = board_w.piece_bitboard(Color::Black, crate::PieceType::Pawn);
        assert!(eval.is_backward_pawn(e3, our_w, enemy_w, Color::White));
    }

    // ==================== Full Evaluation Tests ====================

    #[test]
    fn test_evaluate_symmetric_position() {
        // Symmetric pawn structure: blocked pawn rows for both sides.
        // Neither side has passed pawns (each pawn is blocked by an enemy
        // pawn), and connected bonuses cancel out, so the score must be 0.
        let board = Board::from_fen_unchecked("8/pppppppp/8/8/8/8/PPPPPPPP/8 w - - 0 1").unwrap();
        let eval = PawnStructureEval::new();
        let score = eval.evaluate(&board);

        assert_eq!(
            score, 0,
            "Symmetric position should evaluate to 0, got {}",
            score
        );
    }

    #[test]
    fn test_evaluate_white_passed_pawn_advantage() {
        // White has a passed pawn on e6
        // Use a position where the passed pawn advantage is clear
        let board = Board::from_fen_unchecked("8/8/4P3/8/8/8/8/8 w - - 0 1").unwrap();
        let eval = PawnStructureEval::new();
        let score = eval.evaluate(&board);

        // Single white passed pawn should give white advantage
        // e6 (rank 5, eval_rank 5): passed (+60 MG) + isolated (-15 MG) = +45 MG
        assert!(
            score > 0,
            "White with passed pawn should have positive eval, got {}",
            score
        );
    }

    #[test]
    fn test_evaluate_white_doubled_pawns_disadvantage() {
        // White has doubled pawns on e-file
        let board = Board::from_fen_unchecked("8/pppppppp/8/8/4P3/8/PPPPPPPP/8 w - - 0 1").unwrap();
        let eval = PawnStructureEval::new();
        let score = eval.evaluate(&board);

        // White should have negative score due to doubled pawns
        assert!(
            score < 0,
            "White with doubled pawns should have negative eval, got {}",
            score
        );
    }

    #[test]
    fn test_evaluate_black_isolated_pawn_disadvantage() {
        // Black has isolated a-pawn, white has all pawns connected
        let board = Board::from_fen_unchecked("8/p4ppp/8/8/8/8/PPPPPPPP/8 w - - 0 1").unwrap();
        let eval = PawnStructureEval::new();
        let score = eval.evaluate(&board);

        // White should have positive score (black has weakness)
        assert!(
            score > 0,
            "Black with isolated pawn should give white positive eval, got {}",
            score
        );
    }

    #[test]
    fn test_evaluate_complex_position() {
        // Complex position with multiple features
        let board = Board::from_fen_unchecked("8/2pp2p1/2p5/P7/3PP3/8/8/8 w - - 0 1").unwrap();
        let eval = PawnStructureEval::new();
        let score = eval.evaluate(&board);

        // Just verify it produces a reasonable score
        assert!(
            score.abs() < 500,
            "Score should be reasonable, got {}",
            score
        );
    }

    // ==================== Edge Case Tests ====================

    #[test]
    fn test_empty_board() {
        // No pawns at all
        let board = Board::from_fen_unchecked("8/8/8/8/8/8/8/8 w - - 0 1").unwrap();
        let eval = PawnStructureEval::new();
        let score = eval.evaluate(&board);

        assert_eq!(score, 0, "Empty board should have zero eval");
    }

    #[test]
    fn test_single_white_pawn() {
        // Single white pawn - passed and isolated
        let board = Board::from_fen_unchecked("8/8/8/8/4P3/8/8/8 w - - 0 1").unwrap();
        let eval = PawnStructureEval::new();
        let (mg, eg) = eval.evaluate_pawns(
            board.piece_bitboard(Color::White, crate::PieceType::Pawn),
            board.piece_bitboard(Color::Black, crate::PieceType::Pawn),
            Color::White,
        );

        // e4 (rank 3, eval_rank 3): passed (+20 MG) + isolated (-15 MG) = +5 MG
        let expected_mg = PASSED_PAWN_MG[3] + ISOLATED_PAWN_MG;
        let expected_eg = PASSED_PAWN_EG[3] + ISOLATED_PAWN_EG;
        assert_eq!(mg, expected_mg);
        assert_eq!(eg, expected_eg);
    }

    #[test]
    fn test_pawn_on_7th_rank() {
        // White pawn on 7th rank - about to promote
        let board = Board::from_fen_unchecked("8/4P3/8/8/8/8/8/8 w - - 0 1").unwrap();
        let eval = PawnStructureEval::new();
        let (mg, eg) = eval.evaluate_pawns(
            board.piece_bitboard(Color::White, crate::PieceType::Pawn),
            board.piece_bitboard(Color::Black, crate::PieceType::Pawn),
            Color::White,
        );

        // e7 (rank 6, eval_rank 6): passed (+100 MG) + isolated (-15 MG) = +85 MG
        let expected_mg = PASSED_PAWN_MG[6] + ISOLATED_PAWN_MG;
        let expected_eg = PASSED_PAWN_EG[6] + ISOLATED_PAWN_EG;
        assert_eq!(mg, expected_mg);
        assert_eq!(eg, expected_eg);
    }

    // ==================== Mirror Symmetry Tests ====================

    /// Flip a pawn bitboard vertically (rank r -> 7 - r), preserving files.
    fn mirror_pawns(bb: Bitboard) -> Bitboard {
        let mut out = 0u64;
        let mut b = bb.0;
        while b != 0 {
            let i = b.trailing_zeros() as usize;
            b &= b - 1;
            let f = i & 7;
            let r = i >> 3;
            out |= 1u64 << ((7 - r) * 8 + f);
        }
        Bitboard(out)
    }

    #[test]
    fn test_mirrored_pawn_evaluation_symmetry() {
        // Differential test for the table-driven rewrite: pawn evaluation is
        // color-symmetric, so evaluating a setup from its own side must equal
        // evaluating the rank-flipped, color-swapped setup from the opposite
        // side. Positions cover edge files (a/h), 7th-rank pawns, and blocked
        // chains with pawns for both colors.
        let eval = PawnStructureEval::new();
        let fens = [
            // Edge files a/h, both colors, blocked files (no passed pawns).
            "8/p6p/8/8/8/8/P6P/8 w - - 0 1",
            // 7th-rank white pawn plus 2nd-rank black pawn.
            "8/4P3/8/8/8/8/3p4/8 w - - 0 1",
            // Blocked/interlocked center pawns.
            "8/8/8/2pPp3/3P4/8/8/8 w - - 0 1",
            // Blocked chains on several files plus edge pawns.
            "8/pp4pp/8/3p4/3P4/8/PP4PP/8 w - - 0 1",
            // Complex position with edge, passed, and blocked pawns.
            "8/2pp2p1/2p5/P7/3PP3/8/8/8 w - - 0 1",
            // 7th-rank edge pawns facing each other, blocked chains.
            "8/P5p1/8/2p5/2P5/1p6/P5P1/8 w - - 0 1",
        ];

        for fen in fens {
            let board = Board::from_fen_unchecked(fen).unwrap();
            let wp = board.piece_bitboard(Color::White, crate::PieceType::Pawn);
            let bp = board.piece_bitboard(Color::Black, crate::PieceType::Pawn);

            let (w_mg, w_eg) = eval.evaluate_pawns(wp, bp, Color::White);
            let (b_mg, b_eg) = eval.evaluate_pawns(bp, wp, Color::Black);

            // Rank-flipped, color-swapped setup.
            let wp_m = mirror_pawns(bp);
            let bp_m = mirror_pawns(wp);
            let (w_mg_m, w_eg_m) = eval.evaluate_pawns(wp_m, bp_m, Color::White);
            let (b_mg_m, b_eg_m) = eval.evaluate_pawns(bp_m, wp_m, Color::Black);

            assert_eq!(
                (w_mg, w_eg),
                (b_mg_m, b_eg_m),
                "white setup {} evaluated as White must equal its mirror evaluated as Black",
                fen
            );
            assert_eq!(
                (b_mg, b_eg),
                (w_mg_m, w_eg_m),
                "black setup {} evaluated as Black must equal its mirror evaluated as White",
                fen
            );
        }

        // Explicit white-setup vs rank-flipped black-setup pair, evaluated
        // from their respective sides to move (edge a-file + 7th-rank pawn).
        let white_board = Board::from_fen_unchecked("8/4P3/8/2P5/8/1P6/P7/8 w - - 0 1").unwrap();
        let black_board = Board::from_fen_unchecked("8/p7/1p6/8/2p5/8/4p3/8 b - - 0 1").unwrap();
        let (w_mg, w_eg) = eval.evaluate_pawns(
            white_board.piece_bitboard(Color::White, crate::PieceType::Pawn),
            white_board.piece_bitboard(Color::Black, crate::PieceType::Pawn),
            Color::White,
        );
        let (b_mg, b_eg) = eval.evaluate_pawns(
            black_board.piece_bitboard(Color::Black, crate::PieceType::Pawn),
            black_board.piece_bitboard(Color::White, crate::PieceType::Pawn),
            Color::Black,
        );
        assert_eq!((w_mg, w_eg), (b_mg, b_eg));

        // Full-evaluation mirror check: color-swapped, rank-flipped boards
        // must score exact opposites (same magnitude, flipped sign).
        assert_eq!(eval.evaluate(&white_board), -eval.evaluate(&black_board));
    }

    #[test]
    fn weighted_default_matches_unweighted() {
        use crate::eval::EvalWeights;

        let board = Board::from_fen_unchecked("8/4p3/8/8/4P3/8/4P3/8 w - - 0 1").unwrap();
        let eval = PawnStructureEval::new();
        let white_pawns = board.piece_bitboard(Color::White, crate::PieceType::Pawn);
        let black_pawns = board.piece_bitboard(Color::Black, crate::PieceType::Pawn);

        let default = eval.evaluate_pawns(white_pawns, black_pawns, Color::White);
        let weighted = eval.evaluate_pawns_with_weights(
            white_pawns,
            black_pawns,
            Color::White,
            &EvalWeights::DEFAULT,
        );

        assert_eq!(default, weighted);
    }

    #[test]
    fn known_fen_scores_unchanged() {
        let cases = [
            (
                "r1bqkbnr/pppppppp/8/8/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 1",
                -5,
            ),
            (
                "r1bqk2r/pp1nbppp/2p2n2/3p4/3P4/2N1PN2/PPP1BPPP/R1BQK2R w KQ - 0 1",
                5,
            ),
        ];
        let eval = PawnStructureEval::new();
        for (fen, expected) in cases {
            let board = Board::from_fen_unchecked(fen).unwrap();
            assert_eq!(eval.evaluate(&board), expected, "mismatch for {}", fen);
        }
    }

    #[test]
    fn pawn_table_returns_the_computed_terms() {
        let eval = PawnStructureEval::new();
        let w = &super::super::EvalWeights::DEFAULT;
        let mut table = PawnTable::new();
        for fen in [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "4k3/p7/8/8/8/8/P6P/4K3 w - - 0 1",
        ] {
            let board = Board::from_fen(fen).unwrap();
            let wp = board.piece_bitboard(Color::White, crate::PieceType::Pawn);
            let bp = board.piece_bitboard(Color::Black, crate::PieceType::Pawn);
            let expected = eval.terms(wp, bp, w);
            // Miss, then hit.
            assert_eq!(
                table.terms(wp, bp, || eval.terms(wp, bp, w)),
                expected,
                "{fen}"
            );
            assert_eq!(
                table.terms(wp, bp, || unreachable!("must hit")),
                expected,
                "{fen}"
            );
        }
    }

    /// Golden `(mg, eg)` terms for arbitrary (even illegal) pawn pairs,
    /// captured from the pre-bitboard-parallel implementation. Guards the
    /// edge files/ranks the FEN cases rarely reach.
    #[test]
    fn random_pawn_pair_terms_unchanged() {
        const CASES: [(u64, u64, i32, i32); 12] = [
            (0x000e007e002c00b7, 0xd000d4003e008100, 185, 370),
            (0x4274080321144880, 0x2083300004800210, 50, 65),
            (0x00280248202800c0, 0x82804c0040010803, 0, 75),
            (0x00ae005f00c200b3, 0xfe00e400d2000b00, -20, -40),
            (0x01080108104a8040, 0x0000008100054800, 0, -40),
            (0x8104c04986180490, 0x5000003409404229, -20, -40),
            (0x00422e00032a8b88, 0x0a38100540904444, 70, 145),
            (0x203004c060029803, 0x0181010800814050, 270, 455),
            (0x160c844000004026, 0x0120002140008510, 300, 515),
            (0x19900004dc32c0c0, 0x8006920a00401201, -105, -220),
            (0x0001400531088453, 0x504005020001088c, 100, 200),
            (0x8088c80a98404200, 0x62040060070c8504, -320, -595),
        ];
        let eval = PawnStructureEval::new();
        for (w, b, mg, eg) in CASES {
            assert_eq!(
                eval.terms(
                    Bitboard(w),
                    Bitboard(b),
                    &super::super::EvalWeights::DEFAULT
                ),
                (mg, eg),
                "white={w:016x} black={b:016x}"
            );
        }
    }

    /// The per-pawn reference the bitboard-parallel code replaced, built from the kept
    /// `is_*_pawn` helpers and per-file counts.
    fn reference_pawns(
        eval: &PawnStructureEval,
        our: Bitboard,
        enemy: Bitboard,
        color: Color,
        w: &super::super::EvalWeights,
    ) -> (i32, i32) {
        let (mut mg, mut eg) = (0, 0);
        let mut pawns = our;
        while pawns.0 != 0 {
            let sq = pawns.pop_lsb().unwrap();
            let file = sq.file() as usize;
            let rank = sq.rank() as usize;
            let eval_rank = if color == Color::White {
                rank
            } else {
                7 - rank
            };
            if (our & FILES[file]).count_pieces() > 1 {
                mg += w.doubled_pawn_mg;
                eg += w.doubled_pawn_eg;
            }
            if (our & ADJACENT_FILES[file]).is_empty() {
                mg += w.isolated_pawn_mg;
                eg += w.isolated_pawn_eg;
            }
            if eval.is_passed_pawn(sq, enemy, color) {
                mg += w.passed_pawn_mg[eval_rank];
                eg += w.passed_pawn_eg[eval_rank];
            }
            if eval.is_connected_pawn(sq, our, color) {
                mg += w.connected_pawn_mg;
                eg += w.connected_pawn_eg;
            }
            if eval.is_backward_pawn(sq, our, enemy, color) {
                mg += w.backward_pawn_mg;
                eg += w.backward_pawn_eg;
            }
        }
        (mg, eg)
    }

    /// Differential check of the bitboard-parallel terms against the per-pawn reference on
    /// random (also illegal: ranks 1 and 8, overlapping) pawn sets of every density. The
    /// weights are distinct per term, so a wrong count in any one term shows.
    #[test]
    fn bitboard_parallel_terms_match_per_pawn_reference() {
        let eval = PawnStructureEval::new();
        let mut w = super::super::EvalWeights::DEFAULT;
        (w.doubled_pawn_mg, w.doubled_pawn_eg) = (-1, -1_000);
        (w.isolated_pawn_mg, w.isolated_pawn_eg) = (-7, -7_000);
        (w.backward_pawn_mg, w.backward_pawn_eg) = (-49, -49_000);
        (w.connected_pawn_mg, w.connected_pawn_eg) = (343, 343_000);
        for r in 0..8 {
            w.passed_pawn_mg[r] = 2_401 * (r as i32 + 1);
            w.passed_pawn_eg[r] = 17 * (r as i32 + 3);
        }
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for i in 0..200_000 {
            // Density from 1/8 to 1/2: AND of up to three random words.
            let mut pick = || match i % 3 {
                0 => next() & next() & next(),
                1 => next() & next(),
                _ => next(),
            };
            let (a, b) = (Bitboard(pick()), Bitboard(pick()));
            for color in [Color::White, Color::Black] {
                assert_eq!(
                    eval.evaluate_pawns_with_weights(a, b, color, &w),
                    reference_pawns(&eval, a, b, color, &w),
                    "our={:016x} enemy={:016x} {color:?}",
                    a.0,
                    b.0
                );
            }
        }
    }
}
