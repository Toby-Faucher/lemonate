//! History Heuristic
//!
//! Tracks the success of quiet moves across the search tree.
//! Moves that frequently cause cutoffs are prioritized in move ordering.
//!
//! # Implementation Notes
//! - Index by [color][from_square][to_square][threat slot]
//! - Update on beta cutoffs with depth-weighted bonus
//! - Apply aging/scaling to prevent overflow
//! - Use "gravity" approach: bonus for good moves, penalty for bad moves

use super::params::tp;
use crate::board::{Board, Move};
use crate::magic::ATTACK_TABLE;
use crate::types::{Color, PieceType};

/// Gravity update of one history value: `bonus` (negative for a penalty) pulls it toward
/// +-MAX_HISTORY_SCORE, less the closer it already is.
#[inline]
fn gravity(value: &mut i32, bonus: i32) {
    *value += bonus - *value * bonus.abs() / MAX_HISTORY_SCORE;
    *value = (*value).clamp(-MAX_HISTORY_SCORE, MAX_HISTORY_SCORE);
}

/// [`gravity`] on an `i16` slot: computed in `i32` exactly as for an `i32` slot, then stored
/// back, which is lossless because the result is clamped to +-`MAX_HISTORY_SCORE`.
#[inline]
fn gravity_i16(value: &mut i16, bonus: i32) {
    let mut wide = *value as i32;
    gravity(&mut wide, bonus);
    *value = wide as i16;
}

const _: () = assert!(MAX_HISTORY_SCORE <= i16::MAX as i32);

/// Maximum history score before scaling.
pub const MAX_HISTORY_SCORE: i32 = 16384;

/// History bonus for the cutoff move: `HISTORY_BONUS_MUL * depth^2 / 32` (depth^2 by default).
#[inline]
fn history_bonus(depth: i32) -> i32 {
    tp!(HISTORY_BONUS_MUL) * depth * depth / 32
}

/// History penalty for the quiets tried before it: `HISTORY_MALUS_MUL * depth^2 / 32`.
#[inline]
fn history_malus(depth: i32) -> i32 {
    tp!(HISTORY_MALUS_MUL) * depth * depth / 32
}

/// The squares where the side to move's pieces stand attacked by something worth less, found
/// once per node. A knight or bishop is threatened by a pawn; a rook by a pawn or a minor
/// piece; a queen by any of those or a rook. Pawns and kings have no lesser attacker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Threats {
    /// Squares attacked by an enemy pawn.
    by_pawn: u64,
    /// Squares attacked by an enemy pawn or minor piece.
    by_minor: u64,
    /// Squares attacked by an enemy pawn, minor piece or rook.
    by_rook: u64,
}

impl Threats {
    /// The threat map against the side to move of `board`.
    pub fn of(board: &Board) -> Self {
        const NOT_A_FILE: u64 = !0x0101_0101_0101_0101;
        const NOT_H_FILE: u64 = !0x8080_8080_8080_8080;
        let enemy = board.side_to_move().opposite();
        let pawns = board.piece_bitboard(enemy, PieceType::Pawn).0;
        let by_pawn = match enemy {
            Color::White => ((pawns & NOT_A_FILE) << 7) | ((pawns & NOT_H_FILE) << 9),
            Color::Black => ((pawns & NOT_A_FILE) >> 9) | ((pawns & NOT_H_FILE) >> 7),
        };
        let occupied = board.all_pieces();
        let mut by_minor = by_pawn;
        for sq in board.piece_bitboard(enemy, PieceType::Knight) {
            by_minor |= ATTACK_TABLE.knight_attacks(sq).0;
        }
        for sq in board.piece_bitboard(enemy, PieceType::Bishop) {
            by_minor |= ATTACK_TABLE.bishop_attacks(sq, occupied).0;
        }
        let mut by_rook = by_minor;
        for sq in board.piece_bitboard(enemy, PieceType::Rook) {
            by_rook |= ATTACK_TABLE.rook_attacks(sq, occupied).0;
        }
        Self {
            by_pawn,
            by_minor,
            by_rook,
        }
    }

    /// Which of `mv`'s two squares a lesser enemy piece attacks, as a slot 0..4 of the history
    /// table: bit 1 for the from-square, bit 0 for the to-square.
    #[inline]
    pub fn slot(&self, mv: &Move) -> usize {
        let attacked = match mv.piece.piece_type {
            PieceType::Knight | PieceType::Bishop => self.by_pawn,
            PieceType::Rook => self.by_minor,
            PieceType::Queen => self.by_rook,
            PieceType::Pawn | PieceType::King => return 0,
        };
        let from = (attacked >> mv.from.index()) & 1;
        let to = (attacked >> mv.to.index()) & 1;
        ((from << 1) | to) as usize
    }
}

/// History table for quiet move ordering: [color][from][to][threat slot], the slot telling
/// whether a lesser enemy piece attacks the from- and to-squares (see [`Threats`]). Moving a
/// piece out of a pawn attack and into one are different moves, and the plain butterfly index
/// blends them.
pub struct HistoryTable {
    /// History scores. Held in `i16`: `gravity` clamps them to +-`MAX_HISTORY_SCORE`.
    history: Box<[[[[i16; 4]; 64]; 64]; 2]>,
}

impl HistoryTable {
    /// Create a new empty history table.
    pub fn new() -> Self {
        // Built on the heap: the table is 64 KB and a debug build would build it on the stack first.
        let rows = vec![[[[0i16; 4]; 64]; 64]; 2].into_boxed_slice();
        Self {
            history: rows.try_into().expect("two colors"),
        }
    }

    /// Clear all history scores (call at start of new game).
    pub fn clear(&mut self) {
        for color in self.history.iter_mut() {
            for from in color {
                for to in from {
                    to.fill(0);
                }
            }
        }
    }

    /// Get the history score for a move.
    #[inline]
    pub fn get(&self, color: Color, mv: &Move, threats: &Threats) -> i32 {
        self.history[color as usize][mv.from.index()][mv.to.index()][threats.slot(mv)] as i32
    }

    /// Update history score for a move that caused a beta cutoff.
    ///
    /// Uses the "gravity" approach where scores are clamped and
    /// scaled to prevent unbounded growth.
    ///
    /// # Arguments
    /// * `color` - The side that made the move
    /// * `mv` - The move that caused the cutoff
    /// * `depth` - The remaining search depth
    /// * `threats` - The threat map of the position the move is made in
    pub fn update_cutoff(&mut self, color: Color, mv: &Move, depth: i32, threats: &Threats) {
        let slot = threats.slot(mv);
        gravity_i16(
            &mut self.history[color as usize][mv.from.index()][mv.to.index()][slot],
            history_bonus(depth),
        );
    }

    /// Apply a penalty to moves that didn't cause a cutoff.
    ///
    /// Called for quiet moves tried before the cutoff move.
    /// This helps differentiate between moves that were tried and failed
    /// vs moves that were never tried.
    ///
    /// # Arguments
    /// * `color` - The side that made the move
    /// * `mv` - The move that failed to cause a cutoff
    /// * `depth` - The remaining search depth
    /// * `threats` - The threat map of the position the move is made in
    pub fn update_penalty(&mut self, color: Color, mv: &Move, depth: i32, threats: &Threats) {
        let slot = threats.slot(mv);
        gravity_i16(
            &mut self.history[color as usize][mv.from.index()][mv.to.index()][slot],
            -history_malus(depth),
        );
    }

    /// Age/scale all history scores.
    ///
    /// Called periodically (e.g., at start of new search) to prevent
    /// overflow and maintain relevance of recent moves.
    /// Divides all scores by 2.
    pub fn age(&mut self) {
        for color in self.history.iter_mut() {
            for from in color {
                for to in from {
                    for slot in to {
                        *slot /= 2;
                    }
                }
            }
        }
    }

    /// Update history for a batch of quiet moves that failed to cause cutoff,
    /// plus the move that did cause the cutoff.
    ///
    /// This is the typical usage pattern during search.
    ///
    /// # Arguments
    /// * `color` - The side that made the moves
    /// * `best_move` - The move that caused the cutoff (gets bonus)
    /// * `failed_quiets` - Quiet moves tried before best_move (get penalty)
    /// * `depth` - The remaining search depth
    /// * `threats` - The threat map of the position the moves are made in
    pub fn update(
        &mut self,
        color: Color,
        best_move: &Move,
        failed_quiets: &[Move],
        depth: i32,
        threats: &Threats,
    ) {
        // Give bonus to the move that caused cutoff.
        self.update_cutoff(color, best_move, depth, threats);

        // Penalize moves that failed to cause cutoff.
        for mv in failed_quiets {
            if mv != best_move {
                self.update_penalty(color, mv, depth, threats);
            }
        }
    }
}

/// A moved piece and where it went: the context of continuation history.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PieceTo(u16);

impl PieceTo {
    /// Index into a [`PieceToScores`] row.
    #[inline]
    pub fn index(self) -> usize {
        self.0 as usize
    }

    #[inline]
    pub fn of(mv: &Move) -> Self {
        let piece = mv.piece.color as usize * 6 + mv.piece.piece_type as usize;
        Self((piece * 64 + mv.to.index()) as u16)
    }
}

/// Scores of every (piece, to) as a reply to one earlier (piece, to).
/// Values are clamped to +-`MAX_HISTORY_SCORE` by `gravity`, so `i16` holds them exactly; the
/// half-size table (1.2 MB instead of 2.4 MB) misses the cache less in move ordering.
pub type PieceToScores = [i16; 12 * 64];

/// Continuation history: how well a quiet move did as a reply to the move one ply earlier, or
/// as the follow-up to our own move two plies earlier. Indexed by the earlier move's
/// [`PieceTo`], then the move's own. Ordering by it finds the natural answer to the last move
/// (recapture-like quiets, a knight that returns, the push that meets a pawn lever).
pub struct ContinuationHistory {
    table: Box<[PieceToScores; 12 * 64]>,
}

impl ContinuationHistory {
    pub fn new() -> Self {
        // Built on the heap: `Box::new([[0; N]; N])` makes the 2.4 MB array on the stack first in
        // debug builds, which overflows a test or search thread's stack.
        let rows = vec![[0; 12 * 64]; 12 * 64].into_boxed_slice();
        Self {
            table: rows.try_into().expect("12 * 64 rows"),
        }
    }

    pub fn clear(&mut self) {
        self.table.iter_mut().for_each(|row| row.fill(0));
    }

    /// The scores of replies to `prev`.
    #[inline]
    pub fn row(&self, prev: PieceTo) -> &PieceToScores {
        &self.table[prev.0 as usize]
    }

    /// `best` caused a cutoff after `prev`; the quiets in `failed` were tried before it.
    pub fn update(&mut self, prev: PieceTo, best: &Move, failed: &[Move], depth: i32) {
        let row = &mut self.table[prev.0 as usize];
        gravity_i16(&mut row[PieceTo::of(best).0 as usize], history_bonus(depth));
        let malus = history_malus(depth);
        for mv in failed.iter().filter(|m| *m != best) {
            gravity_i16(&mut row[PieceTo::of(mv).0 as usize], -malus);
        }
    }
}

/// Pawn-structure buckets of the pawn history (a power of two).
const PAWN_BUCKETS: usize = 512;

/// Pawn history: how well a quiet move did in this pawn structure, whatever else was going on.
/// Indexed by a hash of both sides' pawns, then the move's [`PieceTo`]. The structure sets which
/// advances, lever pushes and piece routes make sense, so it orders quiets better than the
/// side-blind main history near the root of a line.
pub struct PawnHistory {
    table: Box<[PieceToScores; PAWN_BUCKETS]>,
}

impl PawnHistory {
    pub fn new() -> Self {
        let rows = vec![[0; 12 * 64]; PAWN_BUCKETS].into_boxed_slice();
        Self {
            table: rows.try_into().expect("PAWN_BUCKETS rows"),
        }
    }

    pub fn clear(&mut self) {
        self.table.iter_mut().for_each(|row| row.fill(0));
    }

    /// The bucket of `board`'s pawn structure.
    #[inline]
    pub fn bucket(board: &Board) -> usize {
        let white = board.piece_bitboard(Color::White, PieceType::Pawn).0;
        let black = board.piece_bitboard(Color::Black, PieceType::Pawn).0;
        let mix =
            white.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ black.wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        (mix >> (64 - PAWN_BUCKETS.trailing_zeros())) as usize
    }

    /// The scores of every quiet move in `bucket`.
    #[inline]
    pub fn row(&self, bucket: usize) -> &PieceToScores {
        &self.table[bucket]
    }

    /// `best` caused a cutoff in `bucket`; the quiets in `failed` were tried before it.
    pub fn update(&mut self, bucket: usize, best: &Move, failed: &[Move], depth: i32) {
        let row = &mut self.table[bucket];
        gravity_i16(&mut row[PieceTo::of(best).0 as usize], history_bonus(depth));
        let malus = history_malus(depth);
        for mv in failed.iter().filter(|m| *m != best) {
            gravity_i16(&mut row[PieceTo::of(mv).0 as usize], -malus);
        }
    }
}

impl Default for PawnHistory {
    fn default() -> Self {
        Self::new()
    }
}

impl Default for ContinuationHistory {
    fn default() -> Self {
        Self::new()
    }
}

impl Default for HistoryTable {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn continuation_history_rewards_the_reply_and_penalises_the_rest_after_that_move_only() {
        let prev = PieceTo::of(&make_move("e2", "e4", PieceType::Pawn));
        let other_prev = PieceTo::of(&make_move("d2", "d4", PieceType::Pawn));
        let best = make_move("g1", "f3", PieceType::Knight);
        let failed = make_move("b1", "c3", PieceType::Knight);
        let mut ch = ContinuationHistory::new();
        ch.update(prev, &best, &[failed, best], 6);
        assert!(ch.row(prev)[PieceTo::of(&best).index()] > 0);
        assert!(ch.row(prev)[PieceTo::of(&failed).index()] < 0);
        assert!(ch.row(other_prev).iter().all(|&v| v == 0));
        for _ in 0..1000 {
            ch.update(prev, &best, &[], 20);
        }
        assert!(ch.row(prev)[PieceTo::of(&best).index()] <= MAX_HISTORY_SCORE as i16);
        ch.clear();
        assert!(ch.row(prev).iter().all(|&v| v == 0));
    }
    #[test]
    fn pawn_history_is_kept_per_pawn_structure() {
        let start = Board::starting_position();
        let advanced =
            Board::from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1").unwrap();
        // Pieces moving does not change the structure; a pawn move does.
        let developed =
            Board::from_fen("rnbqkb1r/pppppppp/5n2/8/8/5N2/PPPPPPPP/RNBQKB1R w KQkq - 2 2")
                .unwrap();
        assert_eq!(PawnHistory::bucket(&start), PawnHistory::bucket(&developed));
        assert_ne!(PawnHistory::bucket(&start), PawnHistory::bucket(&advanced));

        let best = make_move("g1", "f3", PieceType::Knight);
        let failed = make_move("b1", "c3", PieceType::Knight);
        let mut ph = PawnHistory::new();
        let here = PawnHistory::bucket(&start);
        ph.update(here, &best, &[failed, best], 6);
        assert!(ph.row(here)[PieceTo::of(&best).index()] > 0);
        assert!(ph.row(here)[PieceTo::of(&failed).index()] < 0);
        assert!(
            ph.row(PawnHistory::bucket(&advanced))
                .iter()
                .all(|&v| v == 0)
        );
        for _ in 0..1000 {
            ph.update(here, &best, &[], 20);
        }
        assert!(ph.row(here)[PieceTo::of(&best).index()] <= MAX_HISTORY_SCORE as i16);
        ph.clear();
        assert!(ph.row(here).iter().all(|&v| v == 0));
    }

    use crate::board::MoveType;
    use crate::types::{Piece, Square};

    fn make_move(from: &str, to: &str, piece_type: PieceType) -> Move {
        Move {
            from: Square::from_algebraic(from).unwrap(),
            to: Square::from_algebraic(to).unwrap(),
            move_type: MoveType::Normal,
            piece: Piece {
                piece_type,
                color: Color::White,
            },
            captured: None,
        }
    }

    const NONE: Threats = Threats {
        by_pawn: 0,
        by_minor: 0,
        by_rook: 0,
    };

    // ==================== Threats Tests ====================

    fn slot_of(fen: &str, from: &str, to: &str, piece_type: PieceType) -> usize {
        let board = Board::from_fen(fen).unwrap();
        Threats::of(&board).slot(&make_move(from, to, piece_type))
    }

    #[test]
    fn a_minor_piece_is_threatened_by_pawns_only() {
        // The black pawn on d5 attacks c4 and e4; the white knight on c4 stands attacked.
        let fen = "4k3/8/8/3p4/2N5/8/8/4K3 w - - 0 1";
        assert_eq!(slot_of(fen, "c4", "a3", PieceType::Knight), 0b10);
        assert_eq!(slot_of(fen, "c4", "e3", PieceType::Knight), 0b10);
        // Stepping onto an attacked square: only the to-bit.
        let fen = "4k3/8/8/3p4/8/4N3/8/4K3 w - - 0 1";
        assert_eq!(slot_of(fen, "e3", "c4", PieceType::Knight), 0b01);
        assert_eq!(slot_of(fen, "e3", "g4", PieceType::Knight), 0b00);
    }

    #[test]
    fn pawns_attack_forward_diagonally_and_do_not_wrap_around_the_board() {
        // The white pawn on d3 attacks c4 and e4, not c2 or e2.
        let fen = "4k3/8/8/4n3/8/3P4/8/4K3 b - - 0 1";
        assert_eq!(slot_of(fen, "e5", "c4", PieceType::Knight), 0b01);
        assert_eq!(slot_of(fen, "e5", "g4", PieceType::Knight), 0b00);
        assert_eq!(slot_of(fen, "e4", "c3", PieceType::Knight), 0b10);
        // White pawn on h3 attacks g4 only, not a5; on a3 attacks b4 only, not h3.
        let fen = "4k3/8/8/n3n3/8/7P/8/4K3 b - - 0 1";
        assert_eq!(slot_of(fen, "e5", "g4", PieceType::Knight), 0b01);
        assert_eq!(slot_of(fen, "a5", "c4", PieceType::Knight), 0b00);
        let fen = "4k3/8/8/8/8/P6n/8/4K3 b - - 0 1";
        assert_eq!(slot_of(fen, "h3", "f2", PieceType::Knight), 0b00);
        // Black pawn on a5 attacks b4 only, not h3; on h5 attacks g4 only, not a5.
        let fen = "4k3/8/8/p7/8/7N/8/4K3 w - - 0 1";
        assert_eq!(slot_of(fen, "h3", "g1", PieceType::Knight), 0b00);
        let fen = "4k3/8/8/N6p/8/8/8/4K3 w - - 0 1";
        assert_eq!(slot_of(fen, "a5", "c4", PieceType::Knight), 0b00);
        assert_eq!(slot_of(fen, "a5", "b3", PieceType::Knight), 0b00);
    }

    #[test]
    fn a_rook_is_threatened_by_minors_and_a_queen_by_rooks() {
        // The black knight on b3 attacks a1, c1, d2, d4, a5 and c5.
        let fen = "4k3/8/8/8/8/1n6/8/R3K3 w - - 0 1";
        assert_eq!(slot_of(fen, "a1", "a5", PieceType::Rook), 0b11);
        assert_eq!(slot_of(fen, "a1", "a2", PieceType::Rook), 0b10);
        // A knight is lesser than a queen.
        let fen = "4k3/8/8/8/8/1n6/8/Q3K3 w - - 0 1";
        assert_eq!(slot_of(fen, "a1", "a2", PieceType::Queen), 0b10);
        // A black rook on the a-file attacks the queen on a1 and the squares up to it.
        let fen = "r3k3/8/8/8/8/8/8/Q3K3 w - - 0 1";
        assert_eq!(slot_of(fen, "a1", "a4", PieceType::Queen), 0b11);
        // A rook is not threatened by a rook.
        let fen = "r3k3/8/8/8/8/8/8/R3K3 w - - 0 1";
        assert_eq!(slot_of(fen, "a1", "a4", PieceType::Rook), 0b00);
    }

    #[test]
    fn pawns_and_kings_have_no_lesser_attacker() {
        let fen = "4k3/8/8/8/8/1n6/8/R3K3 w - - 0 1";
        // Moving the king next to the knight's reach (d2) and a pawn push read as no threat.
        assert_eq!(slot_of(fen, "e1", "d2", PieceType::King), 0);
        assert_eq!(slot_of(fen, "a2", "a3", PieceType::Pawn), 0);
    }

    #[test]
    fn history_is_kept_per_threat_slot() {
        let fen = "4k3/8/8/3p4/2N5/8/8/4K3 w - - 0 1";
        let board = Board::from_fen(fen).unwrap();
        let threats = Threats::of(&board);
        let mv = make_move("c4", "a3", PieceType::Knight);
        let mut table = HistoryTable::new();
        table.update_cutoff(Color::White, &mv, 5, &threats);
        assert_eq!(table.get(Color::White, &mv, &threats), history_bonus(5));
        // The same squares with the piece not threatened is a different entry.
        assert_eq!(table.get(Color::White, &mv, &NONE), 0);
        table.age();
        assert_eq!(table.get(Color::White, &mv, &threats), history_bonus(5) / 2);
        table.clear();
        assert_eq!(table.get(Color::White, &mv, &threats), 0);
    }

    // ==================== HistoryTable Tests ====================

    #[test]
    fn test_new_history_table_is_zero() {
        let table = HistoryTable::new();
        let mv = make_move("e2", "e4", PieceType::Pawn);

        assert_eq!(table.get(Color::White, &mv, &NONE), 0);
        assert_eq!(table.get(Color::Black, &mv, &NONE), 0);
    }

    #[test]
    fn test_history_update_cutoff() {
        let mut table = HistoryTable::new();
        let mv = make_move("e2", "e4", PieceType::Pawn);

        table.update_cutoff(Color::White, &mv, 5, &NONE);

        let score = table.get(Color::White, &mv, &NONE);
        assert!(
            score > 0,
            "Score should be positive after cutoff: {}",
            score
        );
        assert_eq!(score, history_bonus(5)); // HISTORY_BONUS_MUL * 5 * 5 / 32
    }

    #[test]
    fn test_history_update_penalty() {
        let mut table = HistoryTable::new();
        let mv = make_move("e2", "e4", PieceType::Pawn);

        table.update_penalty(Color::White, &mv, 5, &NONE);

        let score = table.get(Color::White, &mv, &NONE);
        assert!(
            score < 0,
            "Score should be negative after penalty: {}",
            score
        );
    }

    #[test]
    fn test_history_accumulates() {
        let mut table = HistoryTable::new();
        let mv = make_move("e2", "e4", PieceType::Pawn);

        table.update_cutoff(Color::White, &mv, 3, &NONE);
        let score1 = table.get(Color::White, &mv, &NONE);

        table.update_cutoff(Color::White, &mv, 3, &NONE);
        let score2 = table.get(Color::White, &mv, &NONE);

        assert!(
            score2 > score1,
            "Score should accumulate: {} > {}",
            score2,
            score1
        );
    }

    #[test]
    fn test_history_colors_independent() {
        let mut table = HistoryTable::new();
        let mv = make_move("e2", "e4", PieceType::Pawn);

        table.update_cutoff(Color::White, &mv, 5, &NONE);

        assert!(table.get(Color::White, &mv, &NONE) > 0);
        assert_eq!(table.get(Color::Black, &mv, &NONE), 0);
    }

    #[test]
    fn test_history_moves_independent() {
        let mut table = HistoryTable::new();
        let mv1 = make_move("e2", "e4", PieceType::Pawn);
        let mv2 = make_move("d2", "d4", PieceType::Pawn);

        table.update_cutoff(Color::White, &mv1, 5, &NONE);

        assert!(table.get(Color::White, &mv1, &NONE) > 0);
        assert_eq!(table.get(Color::White, &mv2, &NONE), 0);
    }

    #[test]
    fn test_history_clamped() {
        let mut table = HistoryTable::new();
        let mv = make_move("e2", "e4", PieceType::Pawn);

        // Apply many large bonuses.
        for _ in 0..1000 {
            table.update_cutoff(Color::White, &mv, 20, &NONE);
        }

        let score = table.get(Color::White, &mv, &NONE);
        assert!(
            score <= MAX_HISTORY_SCORE,
            "Score should be clamped: {} <= {}",
            score,
            MAX_HISTORY_SCORE
        );
    }

    #[test]
    fn test_history_aging() {
        let mut table = HistoryTable::new();
        let mv = make_move("e2", "e4", PieceType::Pawn);

        table.update_cutoff(Color::White, &mv, 10, &NONE);
        let score_before = table.get(Color::White, &mv, &NONE);

        table.age();
        let score_after = table.get(Color::White, &mv, &NONE);

        assert_eq!(score_after, score_before / 2);
    }

    #[test]
    fn test_history_clear() {
        let mut table = HistoryTable::new();
        let mv = make_move("e2", "e4", PieceType::Pawn);

        table.update_cutoff(Color::White, &mv, 10, &NONE);
        assert!(table.get(Color::White, &mv, &NONE) > 0);

        table.clear();
        assert_eq!(table.get(Color::White, &mv, &NONE), 0);
    }

    #[test]
    fn test_history_batch_update() {
        let mut table = HistoryTable::new();
        let best = make_move("e2", "e4", PieceType::Pawn);
        let failed1 = make_move("d2", "d4", PieceType::Pawn);
        let failed2 = make_move("c2", "c4", PieceType::Pawn);

        table.update(Color::White, &best, &[failed1, failed2], 5, &NONE);

        assert!(table.get(Color::White, &best, &NONE) > 0);
        assert!(table.get(Color::White, &failed1, &NONE) < 0);
        assert!(table.get(Color::White, &failed2, &NONE) < 0);
    }
}
