//! Material scaling of the net's score, Stockfish style: one number, computed from the
//! material on the board, multiplies the final score.
//!
//! Measured on self-play, the net overrates thin endgames (pawnless positions it scores
//! +150..199 cp ended drawn 99.6% of the time) while crowded boards are more decisive than
//! the score says. The scale is `(BASE + npm / NPM_DIV + PAWN * pawns) / 1024`, with `npm` the
//! non-pawn material of both sides in centipawns. It depends only on the total material, so
//! it is the same for both colours, and the multiplication is monotone in the score. Scores in
//! the mate range are left alone.

use crate::{Board, Color, PieceType};

use super::is_mate_score;
use super::params::tp;

/// The scale is out of this.
const SCALE_ONE: i32 = 1024;

/// Non-pawn material of both sides in centipawns and the number of pawns on the board.
#[inline]
fn material(board: &Board) -> (i32, i32) {
    let count = |pt: PieceType| {
        (board.piece_bitboard(Color::White, pt).count_pieces()
            + board.piece_bitboard(Color::Black, pt).count_pieces()) as i32
    };
    let npm = 300 * (count(PieceType::Knight) + count(PieceType::Bishop))
        + 500 * count(PieceType::Rook)
        + 900 * count(PieceType::Queen);
    (npm, count(PieceType::Pawn))
}

/// `score` scaled for a position with `npm` centipawns of non-pawn material and `pawns` pawns.
/// Mate-range scores are returned unchanged. The scale is never negative, so the result is
/// monotone in `score` and odd (`f(-s) == -f(s)`).
#[inline]
pub(super) fn scale_score(score: i32, npm: i32, pawns: i32) -> i32 {
    if is_mate_score(score) {
        return score;
    }
    let scale =
        (tp!(MAT_SCALE_BASE) + npm / tp!(MAT_SCALE_NPM_DIV) + tp!(MAT_SCALE_PAWN) * pawns).max(0);
    (score as i64 * scale as i64 / SCALE_ONE as i64) as i32
}

/// `score` (the net's eval of `board`, either side's view) scaled by the material on `board`.
#[inline]
pub(super) fn scale_material(board: &Board, score: i32) -> i32 {
    let (npm, pawns) = material(board);
    scale_score(score, npm, pawns)
}

/// A margin is in 64ths of itself: 64 leaves it alone.
pub(super) const MARGIN_ONE: i32 = 64;

/// The game phase (`eval::phase`: knight and bishop 1, rook 2, queen 4, at most 24) at which
/// the pruning margins are the tuned ones.
const PHASE_MARGIN_MID: i32 = 16;

/// The phase of the start position, as in `eval::phase`.
const MAX_GAME_PHASE: i32 = 24;

/// Game phase of `board`, 0 (bare kings and pawns) to 24 (all pieces).
#[inline]
fn game_phase(board: &Board) -> i32 {
    let count = |pt: PieceType| {
        (board.piece_bitboard(Color::White, pt).count_pieces()
            + board.piece_bitboard(Color::Black, pt).count_pieces()) as i32
    };
    let phase = count(PieceType::Knight)
        + count(PieceType::Bishop)
        + 2 * count(PieceType::Rook)
        + 4 * count(PieceType::Queen);
    phase.min(MAX_GAME_PHASE)
}

/// Factor, in 64ths, for the reverse futility and futility margins at `phase`: exactly
/// `MARGIN_ONE` at `PHASE_MARGIN_MID`, wider in the endgame (the eval is further from the
/// search score there) and narrower with all the pieces on. Never below half.
#[inline]
pub(super) fn margin_factor_at(phase: i32) -> i32 {
    (MARGIN_ONE + tp!(PHASE_MARGIN_SLOPE) * (PHASE_MARGIN_MID - phase)).max(MARGIN_ONE / 2)
}

/// `margin_factor_at` for the phase of `board`.
#[inline]
pub(super) fn margin_factor(board: &Board) -> i32 {
    margin_factor_at(game_phase(board))
}

/// `margin` scaled by `factor` (in 64ths).
#[inline]
pub(super) fn scale_margin(margin: i32, factor: i32) -> i32 {
    margin * factor / MARGIN_ONE
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::{INFINITY, MATE_SCORE};

    const START: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

    fn board(fen: &str) -> Board {
        Board::from_fen(fen).unwrap()
    }

    #[test]
    fn material_of_the_start_position() {
        assert_eq!(material(&board(START)), (6200, 16));
    }

    #[test]
    fn the_start_position_is_scaled_by_about_one() {
        let scaled = scale_material(&board(START), 1000);
        assert!((950..=1050).contains(&scaled), "{scaled}");
    }

    #[test]
    fn thin_endings_shrink_and_crowded_boards_do_not() {
        let thin = scale_material(&board("8/8/4k3/8/8/4K3/4R3/4r3 w - - 0 1"), 300);
        let full = scale_material(&board(START), 300);
        assert!(thin < full && thin < 300, "{thin} {full}");
    }

    #[test]
    fn scaling_is_monotone_in_the_raw_score() {
        for fen in [
            START,
            "8/8/4k3/8/8/4K3/4R3/4r3 w - - 0 1",
            "8/5k2/8/8/3P4/8/8/4K3 w - - 0 1",
        ] {
            let b = board(fen);
            let mut prev = i32::MIN;
            for raw in -3000..=3000 {
                let s = scale_material(&b, raw);
                assert!(s >= prev, "{fen}: {raw} -> {s} after {prev}");
                prev = s;
            }
        }
    }

    #[test]
    fn mate_and_draw_scores_are_unchanged() {
        let b = board("8/8/4k3/8/8/4K3/4R3/4r3 w - - 0 1");
        assert_eq!(scale_material(&b, 0), 0);
        for s in [
            MATE_SCORE,
            -MATE_SCORE,
            MATE_SCORE - 7,
            -(MATE_SCORE - 100),
            MATE_SCORE - 499,
            INFINITY,
        ] {
            assert_eq!(scale_material(&b, s), s);
            assert_eq!(scale_material(&board(START), s), s);
        }
    }

    #[test]
    fn scaling_is_the_same_for_both_colours() {
        // Each pair is a position and its colour mirror (ranks flipped, colours swapped).
        for (a, b) in [
            (
                "8/5k2/8/8/3P4/8/8/4K2R w - - 0 1",
                "4k2r/8/8/3p4/8/8/5K2/8 b - - 0 1",
            ),
            (
                "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 4 5",
                "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R b KQkq - 4 5",
            ),
        ] {
            let (ba, bb) = (board(a), board(b));
            assert_eq!(material(&ba), material(&bb));
            for raw in [-250, -17, 0, 3, 99, 640] {
                assert_eq!(scale_material(&ba, raw), scale_material(&bb, raw));
                assert_eq!(scale_material(&ba, -raw), -scale_material(&bb, raw));
            }
        }
    }

    #[test]
    fn game_phase_counts_pieces_like_the_eval() {
        assert_eq!(game_phase(&board(START)), 24);
        assert_eq!(game_phase(&board("8/8/4k3/8/8/4K3/4R3/4r3 w - - 0 1")), 4);
        assert_eq!(
            game_phase(&board("4k3/pppppppp/8/8/8/8/PPPPPPPP/4K3 w - - 0 1")),
            0
        );
    }

    #[test]
    fn margins_are_the_tuned_ones_in_the_middlegame() {
        assert_eq!(margin_factor_at(PHASE_MARGIN_MID), MARGIN_ONE);
        assert_eq!(scale_margin(149 * 3, MARGIN_ONE), 149 * 3);
    }

    #[test]
    fn margins_widen_as_the_pieces_come_off() {
        let opening = margin_factor(&board(START));
        let endgame = margin_factor(&board("8/8/4k3/8/8/4K3/4R3/4r3 w - - 0 1"));
        assert!(
            opening < MARGIN_ONE && MARGIN_ONE < endgame,
            "{opening} {endgame}"
        );
        assert!(opening >= MARGIN_ONE / 2);
        for phase in 0..24 {
            assert!(margin_factor_at(phase) >= margin_factor_at(phase + 1));
        }
    }
}
