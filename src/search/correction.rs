//! Correction history: how far the static eval tends to be from the search's result, learnt per
//! pawn structure and per side's pieces.
//!
//! The net misjudges some structures consistently (a blocked chain it overrates, a passer it
//! underrates, a piece set-up it does not understand). After each searched node the difference
//! between the search result and the raw static eval is folded into running averages, kept per
//! side to move in three tables: the pawn structure (both sides' pawns, hashed), White's pieces
//! other than pawns, and Black's. The correction is their weighted sum, and each table learns
//! from what the sum still misses, so tables that see the same error share it instead of each
//! adding it in full. The search then prunes on `raw eval + correction`, so reverse futility,
//! null move and futility decisions start from a better estimate. Used by Stockfish
//! (`correction_value`) and many other engines.

use crate::{Board, Color, PieceType};

use super::{MATE_SCORE, MAX_DEPTH, is_mate_score};

/// Entries per table and side to move (power of two).
const SIZE: usize = 16_384;
/// Corrections are stored in 1/GRAIN centipawns.
const GRAIN: i32 = 256;
/// Weights are out of WEIGHT_SCALE; a node of depth d counts with weight min(d + 1, 16).
const WEIGHT_SCALE: i32 = 256;
/// Largest correction, in centipawns.
const MAX_CP: i32 = 32;
/// The weight of each table in the sum, out of TABLE_WEIGHT_UNIT.
const PAWN_WEIGHT: i32 = 128;
const PIECE_WEIGHT: i32 = 128;
const TABLE_WEIGHT_UNIT: i32 = 128;

/// One table: a value per side to move and key.
type Table = Box<[[i32; SIZE]; 2]>;

pub struct CorrectionHistory {
    pawns: Table,
    white_pieces: Table,
    black_pieces: Table,
}

/// `board`'s indices into the three tables.
#[derive(Clone, Copy)]
struct Keys {
    pawns: usize,
    white_pieces: usize,
    black_pieces: usize,
}

impl Keys {
    #[inline]
    fn of(board: &Board) -> Self {
        Self {
            pawns: pawn_index(board),
            white_pieces: piece_index(board, Color::White),
            black_pieces: piece_index(board, Color::Black),
        }
    }
}

/// Index of `board`'s pawn structure.
#[inline]
fn pawn_index(board: &Board) -> usize {
    let white = board.piece_bitboard(Color::White, PieceType::Pawn).0;
    let black = board.piece_bitboard(Color::Black, PieceType::Pawn).0;
    let mix = white.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ black.wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    (mix >> (64 - SIZE.trailing_zeros())) as usize
}

/// Index of where `color`'s pieces other than pawns stand (the king included).
#[inline]
fn piece_index(board: &Board, color: Color) -> usize {
    let squares = |piece| board.piece_bitboard(color, piece).0;
    let mix = squares(PieceType::Knight).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ squares(PieceType::Bishop).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        ^ squares(PieceType::Rook).wrapping_mul(0x1656_67B1_9E37_79F9)
        ^ squares(PieceType::Queen).wrapping_mul(0x85EB_CA77_C2B2_AE63)
        ^ squares(PieceType::King).wrapping_mul(0x27D4_EB2F_1656_67C5);
    // A second round: a product's top bits say little about a piece on the last squares.
    let mix = (mix ^ (mix >> 32)).wrapping_mul(0xD6E8_FEB8_6659_FD93);
    (mix >> (64 - SIZE.trailing_zeros())) as usize
}

impl CorrectionHistory {
    pub fn new() -> Self {
        Self {
            pawns: Box::new([[0; SIZE]; 2]),
            white_pieces: Box::new([[0; SIZE]; 2]),
            black_pieces: Box::new([[0; SIZE]; 2]),
        }
    }

    pub fn clear(&mut self) {
        for table in [
            &mut self.pawns,
            &mut self.white_pieces,
            &mut self.black_pieces,
        ] {
            table.iter_mut().for_each(|t| t.fill(0));
        }
    }

    /// The weighted sum of the three entries, in 1/GRAIN centipawns.
    #[inline]
    fn sum(&self, side: usize, keys: Keys) -> i32 {
        (self.pawns[side][keys.pawns] * PAWN_WEIGHT
            + (self.white_pieces[side][keys.white_pieces]
                + self.black_pieces[side][keys.black_pieces])
                * PIECE_WEIGHT)
            / TABLE_WEIGHT_UNIT
    }

    /// `raw` (the net's eval of `board`, side to move's view) plus the learnt correction,
    /// kept clear of the mate range.
    #[inline]
    pub fn correct(&self, board: &Board, raw: i32) -> i32 {
        let sum = self.sum(board.side_to_move() as usize, Keys::of(board));
        let c = (sum / GRAIN).clamp(-MAX_CP, MAX_CP);
        let bound = MATE_SCORE - MAX_DEPTH as i32 - 1;
        (raw + c).clamp(-bound, bound)
    }

    /// The search of `board` to `depth` found `score` where the net said `raw`.
    pub fn update(&mut self, board: &Board, depth: i32, score: i32, raw: i32) {
        if is_mate_score(score) {
            return;
        }
        let side = board.side_to_move() as usize;
        let keys = Keys::of(board);
        let target = (score - raw).clamp(-MAX_CP, MAX_CP) * GRAIN;
        // What the sum still misses. With the pawn table alone, this update is the running
        // average `entry * (1 - w) + target * w`.
        let error = target - self.sum(side, keys);
        let weight = (depth + 1).min(16);
        for entry in [
            &mut self.pawns[side][keys.pawns],
            &mut self.white_pieces[side][keys.white_pieces],
            &mut self.black_pieces[side][keys.black_pieces],
        ] {
            *entry = ((*entry * WEIGHT_SCALE + error * weight) / WEIGHT_SCALE)
                .clamp(-MAX_CP * GRAIN, MAX_CP * GRAIN);
        }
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
        // The other side to move and other positions are untouched.
        let other =
            Board::from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1").unwrap();
        assert_eq!(ch.correct(&other, 5), 5);
        // Mate scores teach nothing.
        let mut m = CorrectionHistory::new();
        m.update(&board, 10, MATE_SCORE - 3, 0);
        assert_eq!(m.correct(&board, 0), 0);
    }

    #[test]
    fn each_table_carries_its_share_to_positions_with_the_same_key() {
        let fen = |f: &str| Board::from_fen(f).unwrap();
        let mut ch = CorrectionHistory::new();
        let start = Board::starting_position();
        for _ in 0..200 {
            ch.update(&start, 15, 100, 20);
        }
        let full = ch.correct(&start, 0);
        assert!((MAX_CP - 2..=MAX_CP).contains(&full), "all three: {full}");
        // The same pawns and Black pieces, a White knight elsewhere: two of the three.
        let white_moved = fen("rnbqkbnr/pppppppp/8/8/8/5N2/PPPPPPPP/RNBQKB1R w KQkq - 0 1");
        let two = ch.correct(&white_moved, 0);
        assert!((19..=22).contains(&two), "pawns and black pieces: {two}");
        // A knight of each side elsewhere: the pawn table alone.
        let both_moved = fen("rnbqkb1r/pppppppp/5n2/8/8/5N2/PPPPPPPP/RNBQKB1R w KQkq - 0 1");
        let one = ch.correct(&both_moved, 0);
        assert!((9..=11).contains(&one), "pawns: {one}");
        ch.clear();
        assert_eq!(ch.correct(&start, 0), 0);
    }
}
