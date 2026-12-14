//! Endgame class map: the score of a thin ending is shrunk toward 0 by a per-class factor.
//!
//! Measured on self-play, the net overrates thin endgames: pawnless positions it scores
//! +150..199 cp ended drawn 99.6% of the time, and positions of at most 9 men with 1-3 pawns
//! scored +200..399 cp were drawn 82%. A crowded board is more decisive than its score says.
//!
//! The classes, checked in this order (the first match wins, the factor is out of 1000):
//! - no pawns: `EGC_NO_PAWN`;
//! - 1-3 pawns, at most 9 men: `EGC_THIN_PAWNS`, or the smaller of that and `EGC_OCB` when
//!   the only pieces are one bishop each on opposite colours;
//! - anything else: unchanged.
//!
//! Every factor is in (0, 1], so the result is monotone in the score, odd (the same for both
//! colours) and never larger than the score in magnitude. Mate-range scores are left alone.

use crate::{Board, Color, PieceType};

use super::is_mate_score;
use super::params::tp;

/// A factor of this means "unchanged".
const ONE: i32 = 1000;
/// Most men (both sides, kings included) in the thin-pawn class.
const THIN_MEN: u32 = 9;

/// Endgame class of a position, from its material only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Class {
    NoPawn,
    ThinPawns,
    /// Thin pawns, and only opposite-coloured bishops besides the kings.
    OppositeBishops,
    Other,
}

/// Class of `board`.
#[inline]
pub(super) fn classify(board: &Board) -> Class {
    let count = |pt: PieceType| {
        board.piece_bitboard(Color::White, pt).count_pieces()
            + board.piece_bitboard(Color::Black, pt).count_pieces()
    };
    let pawns = count(PieceType::Pawn);
    if pawns == 0 {
        return Class::NoPawn;
    }
    let men = board.color_bitboard(Color::White).count_pieces()
        + board.color_bitboard(Color::Black).count_pieces();
    if pawns > 3 || men > THIN_MEN {
        return Class::Other;
    }
    if count(PieceType::Knight) + count(PieceType::Rook) + count(PieceType::Queen) == 0
        && opposite_bishops(board)
    {
        return Class::OppositeBishops;
    }
    Class::ThinPawns
}

/// One bishop each, on squares of different colours.
#[inline]
fn opposite_bishops(board: &Board) -> bool {
    let white = board.piece_bitboard(Color::White, PieceType::Bishop);
    let black = board.piece_bitboard(Color::Black, PieceType::Bishop);
    if white.count_pieces() != 1 || black.count_pieces() != 1 {
        return false;
    }
    let shade = |mut bb: crate::Bitboard| bb.next().map(|sq| (sq.file() + sq.rank()) % 2);
    shade(white) != shade(black)
}

/// The factor of `class` out of 1000.
#[inline]
pub(super) fn factor(class: Class) -> i32 {
    let f = match class {
        Class::NoPawn => tp!(EGC_NO_PAWN),
        Class::ThinPawns => tp!(EGC_THIN_PAWNS),
        Class::OppositeBishops => tp!(EGC_THIN_PAWNS).min(tp!(EGC_OCB)),
        Class::Other => ONE,
    };
    f.clamp(1, ONE)
}

/// `score` shrunk by the factor of `class`. Mate-range scores are returned unchanged.
#[inline]
pub(super) fn shrink(score: i32, class: Class) -> i32 {
    if is_mate_score(score) {
        return score;
    }
    score * factor(class) / ONE
}

/// `score` (the net's eval of `board`, either side's view) shrunk by the class of `board`.
#[inline]
pub(super) fn scale_endgame(board: &Board, score: i32) -> i32 {
    shrink(score, classify(board))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::{INFINITY, MATE_SCORE};

    fn board(fen: &str) -> Board {
        Board::from_fen(fen).unwrap()
    }

    #[test]
    fn classes() {
        let c = |fen| classify(&board(fen));
        assert_eq!(c("8/8/4k3/8/8/4K3/4R3/4r3 w - - 0 1"), Class::NoPawn);
        assert_eq!(c("8/5k2/8/8/3P4/8/8/4K2R w - - 0 1"), Class::ThinPawns);
        // Nine men with three pawns is still thin, ten is not.
        assert_eq!(c("r3k2r/8/8/2ppp3/8/8/8/R3K2R w - - 0 1"), Class::ThinPawns);
        assert_eq!(c("r3k2r/8/8/2ppp3/8/8/8/RN2K2R w - - 0 1"), Class::Other);
        // Four pawns is not thin.
        assert_eq!(c("8/5k2/3pp3/3pp3/8/8/8/R3K2R w - - 0 1"), Class::Other);
        // Opposite-coloured bishops (c8 is light, c1 dark) and a pawn each.
        assert_eq!(
            c("2b5/4k3/p7/8/8/P7/4K3/2B5 w - - 0 1"),
            Class::OppositeBishops
        );
        // Same-coloured bishops are an ordinary thin ending.
        assert_eq!(c("5b2/4k3/p7/8/8/P7/4K3/2B5 w - - 0 1"), Class::ThinPawns);
        assert_eq!(
            c("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
            Class::Other
        );
    }

    #[test]
    fn factors_are_in_zero_exclusive_one_inclusive() {
        for class in [
            Class::NoPawn,
            Class::ThinPawns,
            Class::OppositeBishops,
            Class::Other,
        ] {
            assert!((1..=ONE).contains(&factor(class)), "{class:?}");
        }
        assert_eq!(factor(Class::Other), ONE);
    }

    #[test]
    fn thin_endings_shrink_toward_zero_and_others_do_not() {
        let nopawn = board("8/8/4k3/8/8/4K3/4R3/4r3 w - - 0 1");
        let other = board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        assert!(scale_endgame(&nopawn, 180) < 180 && scale_endgame(&nopawn, 180) > 0);
        assert!(scale_endgame(&nopawn, -180) > -180);
        assert_eq!(scale_endgame(&other, 180), 180);
    }

    #[test]
    fn scaling_is_monotone_in_the_raw_score() {
        for fen in [
            "8/8/4k3/8/8/4K3/4R3/4r3 w - - 0 1",
            "8/5k2/8/8/3P4/8/8/4K2R w - - 0 1",
            "2b5/4k3/p7/8/8/P7/4K3/2B5 w - - 0 1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        ] {
            let b = board(fen);
            let mut prev = i32::MIN;
            for raw in -3000..=3000 {
                let s = scale_endgame(&b, raw);
                assert!(s >= prev, "{fen}: {raw} -> {s} after {prev}");
                prev = s;
            }
        }
    }

    #[test]
    fn mate_and_draw_scores_are_unchanged() {
        for fen in [
            "8/8/4k3/8/8/4K3/4R3/4r3 w - - 0 1",
            "8/5k2/8/8/3P4/8/8/4K2R w - - 0 1",
        ] {
            let b = board(fen);
            assert_eq!(scale_endgame(&b, 0), 0);
            for s in [
                MATE_SCORE,
                -MATE_SCORE,
                MATE_SCORE - 7,
                -(MATE_SCORE - 100),
                MATE_SCORE - 499,
                INFINITY,
            ] {
                assert_eq!(scale_endgame(&b, s), s);
            }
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
                "8/8/4k3/8/8/4K3/4R3/4r3 w - - 0 1",
                "4R3/4r3/4k3/8/8/4K3/8/8 b - - 0 1",
            ),
            (
                "5b2/4k3/pp6/8/8/P7/4K3/5B2 w - - 0 1",
                "5b2/4k3/p7/8/8/PP6/4K3/5B2 b - - 0 1",
            ),
        ] {
            let (ba, bb) = (board(a), board(b));
            assert_eq!(classify(&ba), classify(&bb), "{a}");
            for raw in [-250, -17, 0, 3, 99, 640] {
                assert_eq!(scale_endgame(&ba, raw), scale_endgame(&bb, raw));
                assert_eq!(scale_endgame(&ba, -raw), -scale_endgame(&bb, raw));
            }
        }
    }
}
