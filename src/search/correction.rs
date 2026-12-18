//! Correction history: how far the static eval tends to be from the search's result, learnt per
//! pawn structure and per side's non-pawn pieces.
//!
//! The net misjudges some structures consistently (a blocked chain it overrates, a passer it
//! underrates, a piece setup it likes too much). After each searched node the difference
//! between the search result and the raw static eval is folded into running averages, kept per
//! side to move in three tables: one keyed by both sides' pawns, one by White's knights,
//! bishops, rooks and queens, one by Black's (all hashed). The search then prunes on
//! `raw eval + weighted sum of the three averages`, so reverse futility, null move and
//! futility decisions start from a better estimate. Used by Stockfish (`correction_value`,
//! with pawn and per-colour non-pawn tables) and Ethereal (`pawn correction history`).

use crate::{Board, Color, PieceType};

use super::params::tp;
use super::{MATE_SCORE, MAX_DEPTH, is_mate_score};

/// Entries per side to move (power of two).
const SIZE: usize = 16_384;
/// Corrections are stored in 1/GRAIN centipawns.
const GRAIN: i32 = 256;
/// Weights are out of WEIGHT_SCALE; a node of depth d counts with weight min(d + 1, 16).
const WEIGHT_SCALE: i32 = 256;
/// Largest correction, in centipawns.
const MAX_CP: i32 = 32;

/// The pawn and non-pawn weights (`CORR_PAWN_WEIGHT`, `CORR_NONPAWN_WEIGHT`) are out of this.
const CORR_WEIGHT_SCALE: i32 = 64;

type Table = Box<[[i32; SIZE]; 2]>;

pub struct CorrectionHistory {
    /// Keyed by both sides' pawns.
    pawn: Table,
    /// Keyed by White's knights, bishops, rooks and queens.
    white: Table,
    /// Keyed by Black's knights, bishops, rooks and queens.
    black: Table,
}

/// Table slot for a 64-bit key.
#[inline]
fn slot(mix: u64) -> usize {
    (mix >> (64 - SIZE.trailing_zeros())) as usize
}

/// Index of `board`'s pawn structure.
#[inline]
fn pawn_index(board: &Board) -> usize {
    let white = board.piece_bitboard(Color::White, PieceType::Pawn).0;
    let black = board.piece_bitboard(Color::Black, PieceType::Pawn).0;
    slot(white.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ black.wrapping_mul(0xC2B2_AE3D_27D4_EB4F))
}

/// Index of `color`'s non-pawn pieces (knights, bishops, rooks, queens and where they stand).
#[inline]
fn non_pawn_index(board: &Board, color: Color) -> usize {
    let mut mix = 0u64;
    for piece in [
        PieceType::Knight,
        PieceType::Bishop,
        PieceType::Rook,
        PieceType::Queen,
    ] {
        mix = (mix ^ board.piece_bitboard(color, piece).0)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .rotate_left(29);
    }
    slot(mix.wrapping_mul(0xD6E8_FEB8_6659_FD93))
}

/// Move `entry` toward `target` (1/GRAIN units) with weight out of WEIGHT_SCALE.
#[inline]
fn blend(entry: &mut i32, target: i32, weight: i32) {
    *entry = (*entry * (WEIGHT_SCALE - weight) + target * weight) / WEIGHT_SCALE;
}

impl CorrectionHistory {
    pub fn new() -> Self {
        Self {
            pawn: Box::new([[0; SIZE]; 2]),
            white: Box::new([[0; SIZE]; 2]),
            black: Box::new([[0; SIZE]; 2]),
        }
    }

    pub fn clear(&mut self) {
        for table in [&mut self.pawn, &mut self.white, &mut self.black] {
            table.iter_mut().for_each(|t| t.fill(0));
        }
    }

    /// `raw` (the net's eval of `board`, side to move's view) plus the learnt correction,
    /// kept clear of the mate range. The correction is the pawn entry times `CORR_PAWN_WEIGHT`
    /// plus both non-pawn entries times `CORR_NONPAWN_WEIGHT`, over 64.
    #[inline]
    pub fn correct(&self, board: &Board, raw: i32) -> i32 {
        let stm = board.side_to_move() as usize;
        let sum = tp!(CORR_PAWN_WEIGHT) * self.pawn[stm][pawn_index(board)]
            + tp!(CORR_NONPAWN_WEIGHT)
                * (self.white[stm][non_pawn_index(board, Color::White)]
                    + self.black[stm][non_pawn_index(board, Color::Black)]);
        let c = sum / (CORR_WEIGHT_SCALE * GRAIN);
        let bound = MATE_SCORE - MAX_DEPTH as i32 - 1;
        (raw + c).clamp(-bound, bound)
    }

    /// The search of `board` to `depth` found `score` where the net said `raw`.
    pub fn update(&mut self, board: &Board, depth: i32, score: i32, raw: i32) {
        if is_mate_score(score) {
            return;
        }
        let stm = board.side_to_move() as usize;
        let target = (score - raw).clamp(-MAX_CP, MAX_CP) * GRAIN;
        let weight = (depth + 1).min(16);
        blend(&mut self.pawn[stm][pawn_index(board)], target, weight);
        blend(
            &mut self.white[stm][non_pawn_index(board, Color::White)],
            target,
            weight,
        );
        blend(
            &mut self.black[stm][non_pawn_index(board, Color::Black)],
            target,
            weight,
        );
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
    use crate::search::params::{CORR_NONPAWN_WEIGHT, CORR_PAWN_WEIGHT};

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
        // All three tables sit at the cap, so the sum is the cap times the weights.
        let full = MAX_CP * (CORR_PAWN_WEIGHT + 2 * CORR_NONPAWN_WEIGHT) / CORR_WEIGHT_SCALE;
        let c = ch.correct(&board, 20) - 20;
        assert!((full - 3..=full).contains(&c), "correction {c}, cap {full}");
        // The other side to move is untouched.
        let other =
            Board::from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1").unwrap();
        assert_eq!(ch.correct(&other, 5), 5);
        // Mate scores teach nothing.
        let mut m = CorrectionHistory::new();
        m.update(&board, 10, MATE_SCORE - 3, 0);
        assert_eq!(m.correct(&board, 0), 0);
    }

    #[test]
    fn non_pawn_slots_follow_that_colours_pieces_only() {
        let start = Board::starting_position();
        // A white knight move changes White's slot and nothing else.
        let nf3 =
            Board::from_fen("rnbqkbnr/pppppppp/8/8/8/5N2/PPPPPPPP/RNBQKB1R b KQkq - 1 1").unwrap();
        assert_ne!(
            non_pawn_index(&start, Color::White),
            non_pawn_index(&nf3, Color::White)
        );
        assert_eq!(
            non_pawn_index(&start, Color::Black),
            non_pawn_index(&nf3, Color::Black)
        );
        assert_eq!(pawn_index(&start), pawn_index(&nf3));
        // A pawn push changes the pawn slot and neither non-pawn slot.
        let e4 =
            Board::from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1").unwrap();
        assert_ne!(pawn_index(&start), pawn_index(&e4));
        for color in [Color::White, Color::Black] {
            assert_eq!(non_pawn_index(&start, color), non_pawn_index(&e4, color));
        }
    }

    #[test]
    fn non_pawn_tables_share_what_the_pawn_table_cannot() {
        // Same pawns, different white knight square: the pawn slot is shared, so the position
        // that was never trained still inherits the pawn table's share and none of the
        // non-pawn share of White's table (Black's pieces are the same, so Black's is shared).
        let a = Board::from_fen("4k3/pppppppp/8/8/8/8/PPPPPPPP/RNB1K3 w - - 0 1").unwrap();
        let b = Board::from_fen("4k3/pppppppp/8/8/8/8/PPPPPPPP/R1BNK3 w - - 0 1").unwrap();
        let mut ch = CorrectionHistory::new();
        for _ in 0..200 {
            ch.update(&a, 15, 100, 20);
        }
        let stm = a.side_to_move() as usize;
        assert_eq!(pawn_index(&a), pawn_index(&b));
        assert_ne!(
            non_pawn_index(&a, Color::White),
            non_pawn_index(&b, Color::White)
        );
        assert_eq!(ch.white[stm][non_pawn_index(&b, Color::White)], 0);
        let (ca, cb) = (ch.correct(&a, 20) - 20, ch.correct(&b, 20) - 20);
        assert!(0 < cb && cb < ca, "trained {ca}, sibling {cb}");
        // clear forgets all three tables.
        ch.clear();
        assert_eq!(ch.correct(&a, 20), 20);
    }
}
