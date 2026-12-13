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
use crate::board::Move;
use crate::types::Color;

/// Gravity update of one history value: `bonus` (negative for a penalty) pulls it toward
/// +-MAX_HISTORY_SCORE, less the closer it already is.
#[inline]
fn gravity(value: &mut i32, bonus: i32) {
    *value += bonus - *value * bonus.abs() / MAX_HISTORY_SCORE;
    *value = (*value).clamp(-MAX_HISTORY_SCORE, MAX_HISTORY_SCORE);
}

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

/// History table for quiet move ordering.
pub struct HistoryTable {
    /// History scores: [color][from_square][to_square]
    history: [[[i32; 64]; 64]; 2],
    /// Capture history scores: [color][attacker piece type][to_square][captured piece type]
    capture: [[[[i32; 6]; 64]; 6]; 2],
}

impl HistoryTable {
    /// Create a new empty history table.
    pub fn new() -> Self {
        Self {
            history: [[[0; 64]; 64]; 2],
            capture: [[[[0; 6]; 64]; 6]; 2],
        }
    }

    /// Clear all history scores (call at start of new game).
    pub fn clear(&mut self) {
        self.capture = [[[[0; 6]; 64]; 6]; 2];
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
        for v in self.capture.iter_mut().flatten().flatten().flatten() {
            *v /= 2;
        }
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

    /// Capture history score of a capture; 0 for a non-capture.
    #[inline]
    pub fn get_capture(&self, color: Color, mv: &Move) -> i32 {
        match mv.captured {
            Some(c) => {
                self.capture[color as usize][mv.piece.piece_type as usize][mv.to.index()]
                    [c.piece_type as usize]
            }
            None => 0,
        }
    }

    /// Capture history after a beta cutoff: a bonus for the cutoff move when it is a
    /// capture (`best` is `None` when a quiet move cut off), a malus for the captures
    /// searched before it that failed to raise alpha.
    pub fn update_captures(
        &mut self,
        color: Color,
        best: Option<&Move>,
        failed: &[Move],
        depth: i32,
    ) {
        if let Some(mv) = best {
            self.bump_capture(color, mv, history_bonus(depth));
        }
        let malus = history_malus(depth);
        for mv in failed {
            self.bump_capture(color, mv, -malus);
        }
    }

    fn bump_capture(&mut self, color: Color, mv: &Move, bonus: i32) {
        if let Some(c) = mv.captured {
            gravity(
                &mut self.capture[color as usize][mv.piece.piece_type as usize][mv.to.index()]
                    [c.piece_type as usize],
                bonus,
            );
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
pub type PieceToScores = [i32; 12 * 64];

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
        gravity(&mut row[PieceTo::of(best).0 as usize], history_bonus(depth));
        let malus = history_malus(depth);
        for mv in failed.iter().filter(|m| *m != best) {
            gravity(&mut row[PieceTo::of(mv).0 as usize], -malus);
        }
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
        assert!(ch.row(prev)[PieceTo::of(&best).index()] <= MAX_HISTORY_SCORE);
        ch.clear();
        assert!(ch.row(prev).iter().all(|&v| v == 0));
    }
    use crate::board::MoveType;
    use crate::types::{Piece, PieceType, Square};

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
        assert_eq!(score, history_bonus(5)); // HISTORY_BONUS_MUL * 5 * 5 / 32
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

    fn capture(from: &str, to: &str, piece_type: PieceType, victim: PieceType) -> Move {
        Move {
            move_type: MoveType::Capture,
            captured: Some(Piece {
                piece_type: victim,
                color: Color::Black,
            }),
            ..make_move(from, to, piece_type)
        }
    }

    #[test]
    fn capture_history_bonus_malus_clamp_age_clear() {
        let mut table = HistoryTable::new();
        let good = capture("f3", "e5", PieceType::Knight, PieceType::Pawn);
        let bad = capture("d1", "d7", PieceType::Queen, PieceType::Pawn);
        let quiet = make_move("e2", "e4", PieceType::Pawn);

        table.update_captures(Color::White, Some(&good), &[bad], 5);
        assert!(table.get_capture(Color::White, &good) > 0);
        assert!(table.get_capture(Color::White, &bad) < 0);
        assert_eq!(table.get_capture(Color::Black, &good), 0);
        assert_eq!(table.get_capture(Color::White, &quiet), 0);
        // The quiet table is untouched.
        assert_eq!(table.get(Color::White, &good), 0);

        for _ in 0..1000 {
            table.update_captures(Color::White, Some(&good), &[bad], 20);
        }
        assert!(table.get_capture(Color::White, &good) <= MAX_HISTORY_SCORE);
        assert!(table.get_capture(Color::White, &bad) >= -MAX_HISTORY_SCORE);

        let before = table.get_capture(Color::White, &good);
        table.age();
        assert_eq!(table.get_capture(Color::White, &good), before / 2);
        table.clear();
        assert_eq!(table.get_capture(Color::White, &good), 0);
        assert_eq!(table.get_capture(Color::White, &bad), 0);
    }
}
