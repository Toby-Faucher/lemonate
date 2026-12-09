//! Counter Move Heuristic
//!
//! Tracks quiet moves that caused beta cutoffs as a reply to the opponent's
//! previous move (piece type and to-square). This is a well-known heuristic
//! that complements killer moves and history by capturing move-specific
//! refutations.
//!
//! # Implementation Notes
//! - Indexed by the opponent's previous move's `PieceTo` (piece type × to-square)
//! - Stores one quiet move per entry
//! - Only stores quiet moves (not captures, promotions)
//! - Cleared at the start of each search (like killers)
//! - Each SMP helper gets its own table

use super::history::PieceTo;
use crate::board::Move;

/// Number of possible PieceTo values: 12 piece types (6 white + 6 black) × 64 squares.
const COUNTER_TABLE_SIZE: usize = 12 * 64;

/// Table storing counter moves indexed by the opponent's previous PieceTo.
pub struct CounterMoveTable {
    /// Counter moves array: [prev_piece_to] -> quiet move
    counters: [Option<Move>; COUNTER_TABLE_SIZE],
}

impl CounterMoveTable {
    /// Create a new empty counter move table.
    pub fn new() -> Self {
        Self {
            counters: [None; COUNTER_TABLE_SIZE],
        }
    }

    /// Clear all counter moves (call at start of new search).
    pub fn clear(&mut self) {
        self.counters.fill(None);
    }

    /// Store a counter move for the given previous move.
    ///
    /// Only stores quiet moves. Does nothing if:
    /// - The move is a capture or promotion
    /// - The table index is out of bounds (should never happen)
    ///
    /// # Arguments
    /// * `prev` - The opponent's previous move (piece type and to-square)
    /// * `mv` - The quiet move that caused a beta cutoff
    pub fn store(&mut self, prev: PieceTo, mv: Move) {
        // Only store quiet moves.
        if mv.captured.is_some() || matches!(mv.move_type, crate::board::MoveType::Promotion(_)) {
            return;
        }

        let idx = prev.index();
        if idx < COUNTER_TABLE_SIZE {
            self.counters[idx] = Some(mv);
        }
    }

    /// Get the counter move for the given previous move.
    #[inline]
    pub fn get(&self, prev: PieceTo) -> Option<Move> {
        let idx = prev.index();
        if idx < COUNTER_TABLE_SIZE {
            self.counters[idx]
        } else {
            None
        }
    }

    /// Check if a move is the counter move for the given previous move.
    #[inline]
    pub fn is_counter(&self, prev: PieceTo, mv: &Move) -> bool {
        self.get(prev) == Some(*mv)
    }
}

impl Default for CounterMoveTable {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::MoveType;
    use crate::types::{Color, Piece, PieceType, Square};

    fn make_move(from: &str, to: &str, piece_type: PieceType, color: Color) -> Move {
        Move {
            from: Square::from_algebraic(from).unwrap(),
            to: Square::from_algebraic(to).unwrap(),
            move_type: MoveType::Normal,
            piece: Piece { piece_type, color },
            captured: None,
        }
    }

    fn make_capture(from: &str, to: &str, attacker: PieceType, victim: PieceType, color: Color) -> Move {
        Move {
            from: Square::from_algebraic(from).unwrap(),
            to: Square::from_algebraic(to).unwrap(),
            move_type: MoveType::Capture,
            piece: Piece { piece_type: attacker, color },
            captured: Some(Piece { piece_type: victim, color: color.opposite() }),
        }
    }

    #[test]
    fn test_new_table_is_empty() {
        let table = CounterMoveTable::new();

        // Test a few representative PieceTo values.
        let prev1 = PieceTo::of(&make_move("e2", "e4", PieceType::Pawn, Color::White));
        let prev2 = PieceTo::of(&make_move("d2", "d4", PieceType::Pawn, Color::White));
        let prev3 = PieceTo::of(&make_move("g1", "f3", PieceType::Knight, Color::Black));

        assert!(table.get(prev1).is_none());
        assert!(table.get(prev2).is_none());
        assert!(table.get(prev3).is_none());
    }

    #[test]
    fn test_store_and_retrieve() {
        let mut table = CounterMoveTable::new();
        let prev = PieceTo::of(&make_move("e2", "e4", PieceType::Pawn, Color::White));
        let counter = make_move("g1", "f3", PieceType::Knight, Color::Black);

        table.store(prev, counter);

        assert_eq!(table.get(prev), Some(counter));
    }

    #[test]
    fn test_no_store_for_captures() {
        let mut table = CounterMoveTable::new();
        let prev = PieceTo::of(&make_move("e2", "e4", PieceType::Pawn, Color::White));
        let capture = make_capture("d7", "d5", PieceType::Pawn, PieceType::Pawn, Color::Black);

        table.store(prev, capture);

        assert!(table.get(prev).is_none());
    }

    #[test]
    fn test_no_store_for_promotions() {
        let mut table = CounterMoveTable::new();
        let prev = PieceTo::of(&make_move("e2", "e4", PieceType::Pawn, Color::White));
        let promo = Move {
            from: Square::from_algebraic("e7").unwrap(),
            to: Square::from_algebraic("e8").unwrap(),
            move_type: MoveType::Promotion(PieceType::Queen),
            piece: Piece { piece_type: PieceType::Pawn, color: Color::Black },
            captured: None,
        };

        table.store(prev, promo);

        assert!(table.get(prev).is_none());
    }

    #[test]
    fn test_overwrite() {
        let mut table = CounterMoveTable::new();
        let prev = PieceTo::of(&make_move("e2", "e4", PieceType::Pawn, Color::White));
        let counter1 = make_move("g1", "f3", PieceType::Knight, Color::Black);
        let counter2 = make_move("b1", "c3", PieceType::Knight, Color::Black);

        table.store(prev, counter1);
        assert_eq!(table.get(prev), Some(counter1));

        table.store(prev, counter2);
        assert_eq!(table.get(prev), Some(counter2));
    }

    #[test]
    fn test_clear() {
        let mut table = CounterMoveTable::new();
        let prev = PieceTo::of(&make_move("e2", "e4", PieceType::Pawn, Color::White));
        let counter = make_move("g1", "f3", PieceType::Knight, Color::Black);

        table.store(prev, counter);
        assert!(table.get(prev).is_some());

        table.clear();
        assert!(table.get(prev).is_none());
    }

    #[test]
    fn test_different_prev_moves_independent() {
        let mut table = CounterMoveTable::new();
        let prev1 = PieceTo::of(&make_move("e2", "e4", PieceType::Pawn, Color::White));
        let prev2 = PieceTo::of(&make_move("d2", "d4", PieceType::Pawn, Color::White));
        let counter1 = make_move("g1", "f3", PieceType::Knight, Color::Black);
        let counter2 = make_move("b1", "c3", PieceType::Knight, Color::Black);

        table.store(prev1, counter1);
        table.store(prev2, counter2);

        assert_eq!(table.get(prev1), Some(counter1));
        assert_eq!(table.get(prev2), Some(counter2));
    }

    #[test]
    fn test_is_counter() {
        let mut table = CounterMoveTable::new();
        let prev = PieceTo::of(&make_move("e2", "e4", PieceType::Pawn, Color::White));
        let counter = make_move("g1", "f3", PieceType::Knight, Color::Black);
        let other = make_move("b1", "c3", PieceType::Knight, Color::Black);

        table.store(prev, counter);

        assert!(table.is_counter(prev, &counter));
        assert!(!table.is_counter(prev, &other));
    }
}
