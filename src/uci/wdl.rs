//! Win/draw/loss estimate for `UCI_ShowWDL`: a logistic model of the search score and the
//! material left on the board, fitted on Lemonate's own games (`examples/wdl_fit.rs`,
//! `research/wdl/README.md`).
//!
//! The chance that the side to move wins at score `s` (centipawns, the number printed after
//! `score cp`) with material `m` is
//!
//! ```text
//! win(s, m) = 1 / (1 + exp((a(m) - s) / b(m)))
//! ```
//!
//! `a(m)` is the score at which the win chance is one half and `b(m)` how fast it rises, both
//! quadratic in `x = m / 58`. The loss chance is `win(-s, m)` and the rest is the draw chance,
//! so a drawn-looking position (score near 0, little material) reports mostly draws. Material
//! counts pawns 1, knights and bishops 3, rooks 5 and queens 9, both sides together (78 at the
//! start), clamped to 17..=78 as the fit only saw positions in that range.

use crate::board::Board;
use crate::search::{is_mate_score, mate_in};
use crate::types::{Color, PieceType};

/// Coefficients of `a(m)` and `b(m)`, highest power of `x = m / 58` first.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Model {
    pub a: [f64; 3],
    pub b: [f64; 3],
}

/// The model in use: fitted by `examples/wdl_fit.rs`, see `research/wdl/README.md`.
pub const MODEL: Model = Model {
    a: [142.7630, -379.7453, 341.6693],
    b: [-167.3954, 357.7342, -3.4412],
};

/// Smallest and largest material the model distinguishes.
pub const MATERIAL_MIN: u32 = 17;
pub const MATERIAL_MAX: u32 = 78;

/// Material of both sides together in pawns (pawn 1, knight and bishop 3, rook 5, queen 9).
pub fn material(board: &Board) -> u32 {
    const VALUES: [(PieceType, u32); 5] = [
        (PieceType::Pawn, 1),
        (PieceType::Knight, 3),
        (PieceType::Bishop, 3),
        (PieceType::Rook, 5),
        (PieceType::Queen, 9),
    ];
    let mut total = 0;
    for color in [Color::White, Color::Black] {
        for (piece_type, value) in VALUES {
            total += value * board.piece_bitboard(color, piece_type).count_pieces();
        }
    }
    total
}

impl Model {
    fn params(&self, material: u32) -> (f64, f64) {
        let x = f64::from(material.clamp(MATERIAL_MIN, MATERIAL_MAX)) / 58.0;
        let a = (self.a[0] * x + self.a[1]) * x + self.a[2];
        let b = (self.b[0] * x + self.b[1]) * x + self.b[2];
        (a, b)
    }

    /// The chance, 0 to 1, that the side with score `score` wins.
    pub fn win_chance(&self, score: f64, material: u32) -> f64 {
        let (a, b) = self.params(material);
        1.0 / (1.0 + ((a - score) / b).exp())
    }

    /// `[win, draw, loss]` per mille for the side to move at `score` (centipawns). They sum to
    /// 1000. A mate score is a certain win or loss.
    pub fn wdl(&self, score: i32, material: u32) -> [u16; 3] {
        if is_mate_score(score) && mate_in(score).is_some() {
            return if score > 0 {
                [1000, 0, 0]
            } else {
                [0, 0, 1000]
            };
        }
        let s = f64::from(score);
        let win = (1000.0 * self.win_chance(s, material)).round() as i32;
        let loss = (1000.0 * self.win_chance(-s, material)).round() as i32;
        // Rounding both can overshoot 1000 by one.
        let win = win.clamp(0, 1000);
        let loss = loss.clamp(0, 1000 - win);
        [win as u16, (1000 - win - loss) as u16, loss as u16]
    }
}

/// `[win, draw, loss]` per mille from the model in use.
pub fn wdl(score: i32, material: u32) -> [u16; 3] {
    MODEL.wdl(score, material)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_MODEL: Model = Model {
        a: [-30.0, 90.0, -20.0],
        b: [10.0, -20.0, 60.0],
    };

    #[test]
    fn the_three_numbers_always_sum_to_a_thousand() {
        for material in [0, 17, 40, 78, 200] {
            for score in (-3000..=3000).step_by(7) {
                let [w, d, l] = TEST_MODEL.wdl(score, material);
                assert_eq!(w + d + l, 1000, "score {score} material {material}");
            }
        }
    }

    #[test]
    fn a_better_score_never_lowers_the_win_and_never_raises_the_loss() {
        let mut last = TEST_MODEL.wdl(-2000, 60);
        for score in -1999..=2000 {
            let now = TEST_MODEL.wdl(score, 60);
            assert!(now[0] >= last[0] && now[2] <= last[2], "score {score}");
            last = now;
        }
    }

    #[test]
    fn swapping_the_sign_of_the_score_swaps_wins_and_losses() {
        for score in [0, 1, 37, 120, 400, 1500] {
            let [w, d, l] = TEST_MODEL.wdl(score, 50);
            let [w2, d2, l2] = TEST_MODEL.wdl(-score, 50);
            assert_eq!((w, d, l), (l2, d2, w2), "score {score}");
        }
    }

    #[test]
    fn mate_scores_are_certain() {
        use crate::search::MATE_SCORE;
        assert_eq!(wdl(MATE_SCORE - 5, 40), [1000, 0, 0]);
        assert_eq!(wdl(-(MATE_SCORE - 5), 40), [0, 0, 1000]);
    }

    #[test]
    fn material_counts_both_sides_in_pawns() {
        assert_eq!(material(&Board::starting_position()), 78);
        let kings = Board::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        assert_eq!(material(&kings), 0);
        let rook_vs_minor = Board::from_fen("4k3/8/8/3b4/8/8/8/R3K3 w - - 0 1").unwrap();
        assert_eq!(material(&rook_vs_minor), 8);
    }

    #[test]
    fn the_model_in_use_is_well_formed_over_the_material_it_was_fitted_on() {
        for material in MATERIAL_MIN..=MATERIAL_MAX {
            let (a, b) = MODEL.params(material);
            // a < 0 would let wins and losses overlap; b <= 0 turns the curve round.
            assert!(a > 0.0 && b > 0.0, "material {material}: a {a} b {b}");
        }
    }

    #[test]
    fn the_model_in_use_reads_as_chess() {
        // Level score: even chances, more draws with less material.
        let [w, d, l] = wdl(0, 70);
        assert_eq!(w, l);
        let [_, d_few, _] = wdl(0, 20);
        assert!(d_few > d + 200 && d_few > 600, "{d} {d_few}");
        // A big edge is a win with little left to draw or lose.
        let [w, d, l] = wdl(800, 60);
        assert!(w > 950 && d < 50 && l < 10, "{w} {d} {l}");
        // A pawn up in the middlegame: better than level but far from won.
        let [w, d, l] = wdl(100, 60);
        assert!((350..650).contains(&w) && d > 150 && l < w, "{w} {d} {l}");
        // Material outside the fitted range reads as the nearest edge of it.
        assert_eq!(wdl(50, 5), wdl(50, MATERIAL_MIN));
        assert_eq!(wdl(50, 500), wdl(50, MATERIAL_MAX));
    }
}
