//! Correction history: how far the static eval tends to be from the search's result, learnt per
//! pawn structure.
//!
//! The net misjudges some pawn structures consistently (a blocked chain it overrates, a passer
//! it underrates). After each searched node the difference between the search result and the
//! raw static eval is folded into a running average, kept per side to move and per pawn
//! structure (both sides' pawns, hashed). The search then prunes on `raw eval + average`, so
//! reverse futility, null move and futility decisions start from a better estimate. Used by
//! Stockfish (`correction_value`) and Ethereal (`pawn correction history`).

use crate::{Board, Color, PieceType};

use super::{MATE_SCORE, MAX_DEPTH, is_mate_score};

/// Entries per side to move (power of two).
const SIZE: usize = 16_384;
/// Corrections are stored in 1/GRAIN centipawns.
const GRAIN: i32 = 256;
/// Weights are out of WEIGHT_SCALE; a node of depth d counts with weight min(d + 1, 16).
const WEIGHT_SCALE: i32 = 256;
/// Largest correction, in centipawns.
const MAX_CP: i32 = 32;

pub struct CorrectionHistory {
    table: Box<[[i32; SIZE]; 2]>,
}

/// Index of `board`'s pawn structure.
#[inline]
fn pawn_index(board: &Board) -> usize {
    let white = board.piece_bitboard(Color::White, PieceType::Pawn).0;
    let black = board.piece_bitboard(Color::Black, PieceType::Pawn).0;
    let mix = white.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ black.wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    (mix >> (64 - SIZE.trailing_zeros())) as usize
}

impl CorrectionHistory {
    pub fn new() -> Self {
        Self {
            table: Box::new([[0; SIZE]; 2]),
        }
    }

    pub fn clear(&mut self) {
        self.table.iter_mut().for_each(|t| t.fill(0));
    }

    /// `raw` (the net's eval of `board`, side to move's view) plus the learnt correction,
    /// kept clear of the mate range.
    #[inline]
    pub fn correct(&self, board: &Board, raw: i32) -> i32 {
        let c = self.table[board.side_to_move() as usize][pawn_index(board)] / GRAIN;
        let bound = MATE_SCORE - MAX_DEPTH as i32 - 1;
        (raw + c).clamp(-bound, bound)
    }

    /// The search of `board` to `depth` found `score` where the net said `raw`.
    pub fn update(&mut self, board: &Board, depth: i32, score: i32, raw: i32) {
        if is_mate_score(score) {
            return;
        }
        let entry = &mut self.table[board.side_to_move() as usize][pawn_index(board)];
        let target = (score - raw).clamp(-MAX_CP, MAX_CP) * GRAIN;
        let weight = (depth + 1).min(16);
        *entry = (*entry * (WEIGHT_SCALE - weight) + target * weight) / WEIGHT_SCALE;
    }
}

impl Default for CorrectionHistory {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fresh_table_corrects_nothing() {
        let board = Board::starting_position();
        assert_eq!(CorrectionHistory::new().correct(&board, 37), 37);
    }

    #[test]
    fn corrections_move_toward_the_search_and_stay_bounded() {
        let board = Board::starting_position();
        let mut ch = CorrectionHistory::new();
        for _ in 0..200 {
            ch.update(&board, 15, 100, 20); // the search keeps finding +80 over the eval
        }
        let c = ch.correct(&board, 20) - 20;
        assert!((MAX_CP - 2..=MAX_CP).contains(&c), "correction {c}");
        // The other side to move and other pawn structures are untouched.
        let other =
            Board::from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1").unwrap();
        assert_eq!(ch.correct(&other, 5), 5);
        // Mate scores teach nothing.
        let mut m = CorrectionHistory::new();
        m.update(&board, 10, MATE_SCORE - 3, 0);
        assert_eq!(m.correct(&board, 0), 0);
    }
}
