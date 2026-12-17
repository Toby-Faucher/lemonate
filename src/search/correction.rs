//! Correction history: how far the static eval tends to be from the search's result, learnt per
//! pawn structure.
//!
//! The net misjudges some pawn structures consistently (a blocked chain it overrates, a passer
//! it underrates). After each searched node the difference between the search result and the
//! raw static eval is folded into a running average, kept per side to move and per pawn
//! structure (both sides' pawns, hashed). The search then prunes on `raw eval + average`, so
//! reverse futility, null move and futility decisions start from a better estimate. Used by
//! Stockfish (`correction_value`) and Ethereal (`pawn correction history`).
//!
//! A second table, the continuation correction history, is keyed by the last two moves on the
//! searched line (the opponent's move and our own move before it) instead of the pawns. It
//! learns what the pawn table cannot see: the net misjudging the position that a particular
//! pair of moves leads to (a recapture sequence, a pinned piece that has just moved). It learns
//! the part of the miss the pawn table has not already explained, so the two add.

use crate::{Board, Color, PieceType};

use super::history::PieceTo;
use super::{MATE_SCORE, MAX_DEPTH, is_mate_score};

/// Entries per side to move (power of two).
const SIZE: usize = 16_384;
/// Corrections are stored in 1/GRAIN centipawns.
const GRAIN: i32 = 256;
/// Weights are out of WEIGHT_SCALE; a node of depth d counts with weight min(d + 1, 16).
const WEIGHT_SCALE: i32 = 256;
/// Largest correction, in centipawns.
const MAX_CP: i32 = 32;
/// Largest continuation correction, in centipawns.
const CONT_MAX_CP: i32 = 16;
/// Rows and columns of the continuation table: every (piece, to).
const CONT_SIZE: usize = 12 * 64;

/// The two moves before a position on the searched line: ours two plies back, then the
/// opponent's one ply back.
pub type MovePair = (PieceTo, PieceTo);

pub struct CorrectionHistory {
    table: Box<[[i32; SIZE]; 2]>,
    /// Continuation corrections [our earlier move][the opponent's last move], in 1/GRAIN cp.
    cont: Box<[[i16; CONT_SIZE]; CONT_SIZE]>,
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
        // The continuation table is built on the heap: a stack array of 1.2 MB overflows a
        // test thread's stack in debug builds.
        let rows = vec![[0; CONT_SIZE]; CONT_SIZE].into_boxed_slice();
        Self {
            table: Box::new([[0; SIZE]; 2]),
            cont: rows.try_into().expect("12 * 64 rows"),
        }
    }

    pub fn clear(&mut self) {
        self.table.iter_mut().for_each(|t| t.fill(0));
        self.cont.iter_mut().for_each(|row| row.fill(0));
    }

    /// `raw` (the net's eval of `board`, side to move's view) plus the learnt corrections (the
    /// pawn structure's, and the last two moves' when `moves` has them), kept clear of the
    /// mate range.
    #[inline]
    pub fn correct(&self, board: &Board, raw: i32, moves: Option<MovePair>) -> i32 {
        let pawn = self.table[board.side_to_move() as usize][pawn_index(board)];
        let cont = moves.map_or(0, |(ours, theirs)| {
            self.cont[ours.index()][theirs.index()] as i32
        });
        let bound = MATE_SCORE - MAX_DEPTH as i32 - 1;
        (raw + (pawn + cont) / GRAIN).clamp(-bound, bound)
    }

    /// The search of `board` to `depth` found `score` where the net said `raw`.
    pub fn update(
        &mut self,
        board: &Board,
        depth: i32,
        score: i32,
        raw: i32,
        moves: Option<MovePair>,
    ) {
        if is_mate_score(score) {
            return;
        }
        let weight = (depth + 1).min(16);
        let entry = &mut self.table[board.side_to_move() as usize][pawn_index(board)];
        let target = (score - raw).clamp(-MAX_CP, MAX_CP) * GRAIN;
        let before = *entry;
        *entry = (before * (WEIGHT_SCALE - weight) + target * weight) / WEIGHT_SCALE;
        if let Some((ours, theirs)) = moves {
            // What the pawn table (as it stood) left unexplained.
            let rest = (score - raw) * GRAIN - before;
            let target = rest.clamp(-CONT_MAX_CP * GRAIN, CONT_MAX_CP * GRAIN);
            let entry = &mut self.cont[ours.index()][theirs.index()];
            *entry =
                ((*entry as i32 * (WEIGHT_SCALE - weight) + target * weight) / WEIGHT_SCALE) as i16;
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
    use crate::board::{Move, MoveType};
    use crate::types::{Piece, Square};

    #[test]
    fn a_fresh_table_corrects_nothing() {
        let board = Board::starting_position();
        assert_eq!(CorrectionHistory::new().correct(&board, 37, None), 37);
    }

    #[test]
    fn corrections_move_toward_the_search_and_stay_bounded() {
        let board = Board::starting_position();
        let mut ch = CorrectionHistory::new();
        for _ in 0..200 {
            ch.update(&board, 15, 100, 20, None); // the search keeps finding +80 over the eval
        }
        let c = ch.correct(&board, 20, None) - 20;
        assert!((MAX_CP - 2..=MAX_CP).contains(&c), "correction {c}");
        // The other side to move and other pawn structures are untouched.
        let other =
            Board::from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1").unwrap();
        assert_eq!(ch.correct(&other, 5, None), 5);
        // Mate scores teach nothing.
        let mut m = CorrectionHistory::new();
        m.update(&board, 10, MATE_SCORE - 3, 0, None);
        assert_eq!(m.correct(&board, 0, None), 0);
    }

    fn pair(a: (&str, &str), b: (&str, &str)) -> MovePair {
        fn mv(from: &str, to: &str, piece_type: PieceType, color: Color) -> PieceTo {
            PieceTo::of(&Move {
                from: Square::from_algebraic(from).unwrap(),
                to: Square::from_algebraic(to).unwrap(),
                move_type: MoveType::Normal,
                piece: Piece { piece_type, color },
                captured: None,
            })
        }
        (
            mv(a.0, a.1, PieceType::Knight, Color::White),
            mv(b.0, b.1, PieceType::Pawn, Color::Black),
        )
    }

    #[test]
    fn the_move_pair_learns_what_the_pawns_left_over_and_only_for_that_pair() {
        let board = Board::starting_position();
        let line = pair(("g1", "f3"), ("d7", "d5"));
        let elsewhere = pair(("b1", "c3"), ("d7", "d5"));
        let mut ch = CorrectionHistory::new();
        for _ in 0..400 {
            ch.update(&board, 15, 100, 20, Some(line)); // +80 over the eval, past the pawn cap
        }
        // The pawn table saturates at MAX_CP; the pair adds the rest, up to its own cap.
        let both = ch.correct(&board, 20, Some(line)) - 20;
        let pawn_only = ch.correct(&board, 20, None) - 20;
        assert!(
            (MAX_CP - 2..=MAX_CP).contains(&pawn_only),
            "pawn {pawn_only}"
        );
        assert!(
            (MAX_CP + CONT_MAX_CP - 3..=MAX_CP + CONT_MAX_CP).contains(&both),
            "both {both}"
        );
        // Another pair of moves, or none, sees the pawn correction alone.
        assert_eq!(ch.correct(&board, 20, Some(elsewhere)) - 20, pawn_only);
        ch.clear();
        assert_eq!(ch.correct(&board, 20, Some(line)), 20);
    }

    #[test]
    fn a_pair_learns_nothing_the_pawns_already_explain() {
        let board = Board::starting_position();
        let line = pair(("g1", "f3"), ("d7", "d5"));
        let mut ch = CorrectionHistory::new();
        for _ in 0..400 {
            ch.update(&board, 15, 30, 20, Some(line)); // +10, inside the pawn table's range
        }
        let both = ch.correct(&board, 20, Some(line)) - 20;
        let pawn_only = ch.correct(&board, 20, None) - 20;
        assert!((9..=10).contains(&pawn_only), "pawn {pawn_only}");
        // At most the rounding of the two tables' integer arithmetic.
        assert!((0..=1).contains(&(both - pawn_only)), "both {both}");
    }
}
