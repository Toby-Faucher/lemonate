//! Search constants that SPSA can tune (`bench/spsa.py`).
//!
//! Each row of the table below is `NAME = default, min, max, c_end;`. In a normal build every
//! row is a plain `pub const NAME: i32`, so the search compiles to exactly what hard-coded
//! numbers would give. Built with `--features tune`, every row is also a UCI spin option named
//! `NAME` (stored in an atomic and read with a relaxed load), and the engine answers the extra
//! command `spsa` with one line per row in OpenBench's format:
//! `NAME, int, default, min, max, c_end, r_end`.
//!
//! Search code reads a value with `tp!(NAME)`: the const in a normal build, the current option
//! value in a tune build.
//!
//! `c_end` is the perturbation size SPSA ends with, in the parameter's own units: roughly the
//! change one would expect to be measurable in a few thousand games. `R_END` (shared) sets the
//! final learning rate `a_end = r_end * c_end^2`, OpenBench's convention.
//!
//! `bench/spsa.py patch` rewrites the defaults in this table from a finished run, so keep one
//! row per line in exactly this shape.

/// Final learning rate shared by every parameter (OpenBench's default).
pub const R_END: f64 = 0.002;

/// One tunable parameter.
#[derive(Debug, Clone, Copy)]
pub struct Spec {
    pub name: &'static str,
    pub default: i32,
    pub min: i32,
    pub max: i32,
    pub c_end: f64,
}

macro_rules! tunables {
    ($( $(#[$doc:meta])* $name:ident = $default:literal, $min:literal, $max:literal, $c:literal; )*) => {
        $( $(#[$doc])* pub const $name: i32 = $default; )*

        /// Every tunable, in table order.
        pub static SPECS: &[Spec] = &[
            $( Spec { name: stringify!($name), default: $default, min: $min, max: $max, c_end: $c }, )*
        ];

        /// Current values of the tunables (tune build only).
        #[cfg(feature = "tune")]
        pub mod live {
            use std::sync::atomic::AtomicI32;
            $( pub static $name: AtomicI32 = AtomicI32::new(super::$name); )*

            /// The atomic behind `name`, if it is a tunable.
            pub fn by_name(name: &str) -> Option<&'static AtomicI32> {
                match name {
                    $( stringify!($name) => Some(&$name), )*
                    _ => None,
                }
            }
        }
    };
}

tunables! {
    /// LMR: constant term of the reduction, in hundredths of a ply.
    LMR_BASE = 11, -100, 150, 10.0;
    /// LMR: the reduction is `ln(depth) * ln(moves) / (LMR_DIVISOR / 100)`.
    LMR_DIVISOR = 163, 120, 400, 15.0;
    /// LMR: shallowest depth at which late moves are reduced.
    LMR_MIN_DEPTH = 2, 1, 6, 0.5;
    /// LMR: a non-PV late move whose line has already left the first-choice move this many
    /// times (the discrepancy count) is reduced `DISC_LMR_EXTRA` more.
    DISC_LMR_THRESHOLD = 3, 1, 10, 0.5;
    /// LMR: extra plies of reduction on a line at or past `DISC_LMR_THRESHOLD` discrepancies.
    DISC_LMR_EXTRA = 1, 0, 3, 0.5;
    /// LMR: a quiet move's combined history score worth one ply less reduction.
    HIST_LMR_DIV = 16384, 4096, 49152, 2000.0;
    /// Null move: base reduction (plus `depth / NULL_MOVE_DEPTH_DIV`).
    NULL_MOVE_REDUCTION = 3, 1, 5, 0.5;
    /// Null move: the reduction grows by one ply every this many plies of depth.
    NULL_MOVE_DEPTH_DIV = 5, 3, 12, 0.6;
    /// Reverse futility: margin per ply of depth.
    REVERSE_FUTILITY_MARGIN = 87, 40, 200, 8.0;
    /// Reverse futility: margin removed when the static eval is improving.
    RFP_IMPROVING_MARGIN = 52, 0, 120, 6.0;
    /// Reverse futility: deepest node where it applies.
    REVERSE_FUTILITY_MAX_DEPTH = 6, 3, 10, 0.5;
    /// Futility: margin per ply of depth.
    FUTILITY_MARGIN_BASE = 149, 50, 300, 10.0;
    /// Futility: deepest node where quiet moves are pruned.
    FUTILITY_MAX_DEPTH = 3, 1, 6, 0.5;
    /// Late move pruning: quiet moves tried before the rest are skipped is `LMP_BASE + depth^2`.
    LMP_BASE = 3, 1, 8, 0.5;
    /// Late move pruning: deepest node where it applies.
    LMP_MAX_DEPTH = 4, 2, 8, 0.5;
    /// SEE pruning: a capture is skipped when its exchange value is below `-margin * depth`.
    SEE_PRUNE_MARGIN = 71, 30, 150, 6.0;
    /// Aspiration window: initial half-width in centipawns.
    ASPIRATION_WINDOW = 46, 10, 120, 4.0;
    /// ProbCut: how far above beta the reduced capture search must score to cut.
    PROBCUT_MARGIN = 211, 100, 350, 12.0;
    /// Singular extensions: verification beta is `hash score - margin * depth / 16`.
    SINGULAR_BETA_MARGIN = 32, 8, 80, 3.0;
    /// Singular extensions: extend twice when the alternatives fail this far below that beta.
    DOUBLE_EXT_MARGIN = 20, 0, 60, 3.0;
    /// History: bonus for the cutoff move is `mul * depth^2 / 32`.
    HISTORY_BONUS_MUL = 29, 8, 96, 3.0;
    /// History: penalty for quiets tried before the cutoff is `mul * depth^2 / 32`.
    HISTORY_MALUS_MUL = 31, 8, 96, 3.0;
    /// Quiescence delta pruning: slack added to the captured piece's value.
    QS_DELTA_MARGIN = 230, 50, 400, 12.0;
    /// Material scaling of the static eval: constant term of the scale, out of 1024.
    MAT_SCALE_BASE = 700, 300, 1000, 40.0;
    /// Material scaling: the non-pawn material (both sides, N=B=300, R=500, Q=900) is divided
    /// by this and added to the scale.
    MAT_SCALE_NPM_DIV = 32, 8, 128, 3.0;
    /// Material scaling: added to the scale for every pawn on the board.
    MAT_SCALE_PAWN = 8, 0, 32, 1.0;
    /// Time: node-fraction factor on the soft limit is `1 + (NF_REF/100 - f) * NF_SLOPE/100`,
    /// `f` being the share of root nodes under the best move; this is the share (in hundredths)
    /// at which the factor is 1. Needs a timed SPSA, not a node or depth one.
    NF_REF = 60, 30, 90, 5.0;
    /// Time: node-fraction factor slope, per unit of share, in hundredths (0 switches it off).
    NF_SLOPE = 100, 0, 250, 12.0;
    /// Time: shallowest iteration whose best-move share scales the soft limit.
    NF_MIN_DEPTH = 8, 4, 14, 1.0;
}

/// Read a tunable: the const in a normal build, the live UCI value in a tune build.
#[cfg(not(feature = "tune"))]
macro_rules! tp {
    ($name:ident) => {
        $crate::search::params::$name
    };
}

/// Read a tunable: the const in a normal build, the live UCI value in a tune build.
#[cfg(feature = "tune")]
macro_rules! tp {
    ($name:ident) => {
        $crate::search::params::live::$name.load(::std::sync::atomic::Ordering::Relaxed)
    };
}

pub(crate) use tp;

/// LMR reduction for one (depth, move count) cell in 1/1024 ply, from the base and divisor in
/// hundredths. The whole plies (`cell >> 10`) are the classic clamped table.
/// With base 0 and divisor 200 (the pre-SPSA values) it is bit for bit the original `ln(d) * ln(m) / 2.0` formula:
/// adding `0.0` changes nothing but the sign of a zero, which truncates to 0 either way.
pub fn lmr_cell(depth: usize, move_count: usize, base: i32, divisor: i32) -> i32 {
    let ln_depth = (depth as f64).ln();
    let ln_move_count = (move_count as f64).ln();
    let exact = ln_depth * ln_move_count / (divisor as f64 / 100.0) + base as f64 / 100.0;
    let reduction = (exact as i32).min(depth as i32 - 1).max(1);
    // The fraction of a ply the whole-ply cell dropped (none when the cell was clamped), so
    // the history adjustment can tip a reduction over a whole ply before it is rounded down.
    let frac = if exact.is_finite() && reduction == exact as i32 && exact >= 0.0 {
        ((exact - reduction as f64) * 1024.0) as i32
    } else {
        0
    };
    reduction * 1024 + frac
}

/// The `uci` option lines for the tunables (tune build only).
#[cfg(feature = "tune")]
pub fn uci_options() -> String {
    SPECS
        .iter()
        .map(|s| {
            format!(
                "option name {} type spin default {} min {} max {}\n",
                s.name, s.default, s.min, s.max
            )
        })
        .collect()
}

/// The reply to the `spsa` command: one OpenBench input line per tunable.
pub fn spsa_lines() -> String {
    SPECS
        .iter()
        .map(|s| {
            format!(
                "{}, int, {:.1}, {:.1}, {:.1}, {}, {}\n",
                s.name, s.default as f64, s.min as f64, s.max as f64, s.c_end, R_END
            )
        })
        .collect()
}

/// Set a tunable from `setoption` (tune build only). The value is clamped to its range.
/// Returns false for a name that is not a tunable.
#[cfg(feature = "tune")]
pub fn set(name: &str, value: i32) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(spec) = SPECS.iter().find(|s| s.name.eq_ignore_ascii_case(name)) else {
        return false;
    };
    let atomic = live::by_name(spec.name).expect("every spec has a live value");
    atomic.store(value.clamp(spec.min, spec.max), Relaxed);
    if spec.name.starts_with("LMR_") {
        super::rebuild_lmr_table();
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_lie_inside_their_ranges_and_steps_are_sane() {
        for s in SPECS {
            assert!(
                s.min <= s.default && s.default <= s.max,
                "{} default out of range",
                s.name
            );
            assert!(
                s.c_end > 0.0 && s.c_end < (s.max - s.min) as f64 / 2.0,
                "{} c_end",
                s.name
            );
        }
    }

    #[test]
    fn names_are_unique() {
        let mut names: Vec<_> = SPECS.iter().map(|s| s.name).collect();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), SPECS.len());
    }

    #[test]
    fn spsa_lines_have_the_openbench_shape() {
        let text = spsa_lines();
        assert_eq!(text.lines().count(), SPECS.len());
        assert!(
            text.lines()
                .any(|l| l == "LMR_DIVISOR, int, 163.0, 120.0, 400.0, 15, 0.002"),
            "{text}"
        );
    }

    #[test]
    fn lmr_cell_at_base_0_divisor_200_is_the_original_formula() {
        for depth in 0..129usize {
            for move_count in 0..256usize {
                let original = ((depth as f64).ln() * (move_count as f64).ln() / 2.0) as i32;
                let original = original.min(depth as i32 - 1).max(1);
                assert_eq!(
                    lmr_cell(depth, move_count, 0, 200) >> 10,
                    original,
                    "d={depth} m={move_count}"
                );
            }
        }
    }
}
