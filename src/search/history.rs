//! History Heuristic
//!
//! Tracks the success of quiet moves across the search tree.
//! Moves that frequently cause cutoffs are prioritized in move ordering.
//!
//! # Implementation Notes
//! - Index by [color][from_square][to_square]
//! - Update on beta cutoffs with depth-weighted bonus
//! - Apply aging/scaling to prevent overflow
//! - Use "gravity" approach: bonus for good moves, penalty for bad moves

use super::params::tp;
use crate::board::{Board, Move};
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

/// Depth at which the history bonus and penalty stop growing.
const HISTORY_MAX_DEPTH: i32 = 10;

/// History bonus for the cutoff move: `HISTORY_BONUS_MUL` per ply of depth, up to
/// `HISTORY_MAX_DEPTH`. Linear, so that the many shallow cutoffs move a score far enough on the
/// `MAX_HISTORY_SCORE` scale to matter to the late move reductions (`HIST_LMR_DIV`).
#[inline]
fn history_bonus(depth: i32) -> i32 {
    tp!(HISTORY_BONUS_MUL) * depth.min(HISTORY_MAX_DEPTH)
}

/// History penalty for the quiets tried before it: `HISTORY_MALUS_MUL` per ply, likewise.
#[inline]
fn history_malus(depth: i32) -> i32 {
    tp!(HISTORY_MALUS_MUL) * depth.min(HISTORY_MAX_DEPTH)
}

/// History table for quiet move ordering.
pub struct HistoryTable {
    /// History scores: [color][from_square][to_square]
    history: [[[i32; 64]; 64]; 2],
}

impl HistoryTable {
    /// Create a new empty history table.
    pub fn new() -> Self {
        Self {
            history: [[[0; 64]; 64]; 2],
        }
    }

    /// Clear all history scores (call at start of new game).
    pub fn clear(&mut self) {
        for color in &mut self.history {
            for from in color {
                from.fill(0);
            }
        }
    }

    /// Get the history score for a move.
    #[inline]
    pub fn get(&self, color: Color, mv: &Move) -> i32 {
        let from = mv.from.index();
        let to = mv.to.index();
        self.history[color as usize][from][to]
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
    pub fn update_cutoff(&mut self, color: Color, mv: &Move, depth: i32) {
        let from = mv.from.index();
        let to = mv.to.index();
        let bonus = history_bonus(depth);

        // Apply bonus with gravity scaling to prevent overflow.
        let current = self.history[color as usize][from][to];
        let new_score = current + bonus - (current * bonus.abs() / MAX_HISTORY_SCORE);
        self.history[color as usize][from][to] =
            new_score.clamp(-MAX_HISTORY_SCORE, MAX_HISTORY_SCORE);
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
    pub fn update_penalty(&mut self, color: Color, mv: &Move, depth: i32) {
        let from = mv.from.index();
        let to = mv.to.index();
        let penalty = history_malus(depth);

        // Apply penalty with gravity scaling.
        let current = self.history[color as usize][from][to];
        let new_score = current - penalty - (current * penalty.abs() / MAX_HISTORY_SCORE);
        self.history[color as usize][from][to] =
            new_score.clamp(-MAX_HISTORY_SCORE, MAX_HISTORY_SCORE);
    }

    /// Age/scale all history scores.
    ///
    /// Called periodically (e.g., at start of new search) to prevent
    /// overflow and maintain relevance of recent moves.
    /// Divides all scores by 2.
    pub fn age(&mut self) {
        for color in &mut self.history {
            for from in color {
                for to in from {
                    *to /= 2;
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
    pub fn update(&mut self, color: Color, best_move: &Move, failed_quiets: &[Move], depth: i32) {
        // Give bonus to the move that caused cutoff.
        self.update_cutoff(color, best_move, depth);

        // Penalize moves that failed to cause cutoff.
        for mv in failed_quiets {
            if mv != best_move {
                self.update_penalty(color, mv, depth);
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

    // ==================== HistoryTable Tests ====================

    #[test]
    fn test_new_history_table_is_zero() {
        let table = HistoryTable::new();
        let mv = make_move("e2", "e4", PieceType::Pawn);

        assert_eq!(table.get(Color::White, &mv), 0);
        assert_eq!(table.get(Color::Black, &mv), 0);
    }

    #[test]
    fn test_history_update_cutoff() {
        let mut table = HistoryTable::new();
        let mv = make_move("e2", "e4", PieceType::Pawn);

        table.update_cutoff(Color::White, &mv, 5);

        let score = table.get(Color::White, &mv);
        assert!(
            score > 0,
            "Score should be positive after cutoff: {}",
            score
        );
        assert_eq!(score, history_bonus(5)); // HISTORY_BONUS_MUL * 5
    }

    #[test]
    fn test_history_update_penalty() {
        let mut table = HistoryTable::new();
        let mv = make_move("e2", "e4", PieceType::Pawn);

        table.update_penalty(Color::White, &mv, 5);

        let score = table.get(Color::White, &mv);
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

        table.update_cutoff(Color::White, &mv, 3);
        let score1 = table.get(Color::White, &mv);

        table.update_cutoff(Color::White, &mv, 3);
        let score2 = table.get(Color::White, &mv);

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

        table.update_cutoff(Color::White, &mv, 5);

        assert!(table.get(Color::White, &mv) > 0);
        assert_eq!(table.get(Color::Black, &mv), 0);
    }

    #[test]
    fn test_history_moves_independent() {
        let mut table = HistoryTable::new();
        let mv1 = make_move("e2", "e4", PieceType::Pawn);
        let mv2 = make_move("d2", "d4", PieceType::Pawn);

        table.update_cutoff(Color::White, &mv1, 5);

        assert!(table.get(Color::White, &mv1) > 0);
        assert_eq!(table.get(Color::White, &mv2), 0);
    }

    #[test]
    fn test_history_clamped() {
        let mut table = HistoryTable::new();
        let mv = make_move("e2", "e4", PieceType::Pawn);

        // Apply many large bonuses.
        for _ in 0..1000 {
            table.update_cutoff(Color::White, &mv, 20);
        }

        let score = table.get(Color::White, &mv);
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

        table.update_cutoff(Color::White, &mv, 10);
        let score_before = table.get(Color::White, &mv);

        table.age();
        let score_after = table.get(Color::White, &mv);

        assert_eq!(score_after, score_before / 2);
    }

    #[test]
    fn test_history_clear() {
        let mut table = HistoryTable::new();
        let mv = make_move("e2", "e4", PieceType::Pawn);

        table.update_cutoff(Color::White, &mv, 10);
        assert!(table.get(Color::White, &mv) > 0);

        table.clear();
        assert_eq!(table.get(Color::White, &mv), 0);
    }

    #[test]
    fn test_history_batch_update() {
        let mut table = HistoryTable::new();
        let best = make_move("e2", "e4", PieceType::Pawn);
        let failed1 = make_move("d2", "d4", PieceType::Pawn);
        let failed2 = make_move("c2", "c4", PieceType::Pawn);

        table.update(Color::White, &best, &[failed1, failed2], 5);

        assert!(table.get(Color::White, &best) > 0);
        assert!(table.get(Color::White, &failed1) < 0);
        assert!(table.get(Color::White, &failed2) < 0);
    }
}
