//! Adaptive aspiration half-width for the primary line.
//!
//! The window opens around the previous iteration's score. How wide it should be depends on how
//! much that score has been moving: after steady iterations a narrow window rarely fails, while
//! a score that swings needs room. The width follows the larger of the last two absolute score
//! changes between completed, non-mate iterations.

use super::params::tp;

/// Score changes between the latest completed iterations of one search.
#[derive(Clone, Copy, Debug, Default)]
pub struct ScoreTrend {
    /// Score of the last completed non-mate iteration.
    last: Option<i32>,
    /// Absolute changes between consecutive such scores, newest first.
    changes: [Option<i32>; 2],
}

impl ScoreTrend {
    /// Record the score of a completed iteration. A mate score ends the trend: the scores
    /// around it are not comparable, so the next window starts from the default again.
    pub fn record(&mut self, score: i32, is_mate: bool) {
        if is_mate {
            *self = Self::default();
            return;
        }
        if let Some(last) = self.last {
            self.changes = [Some((score - last).abs()), self.changes[0]];
        }
        self.last = Some(score);
    }

    /// Half-width of the first window: the default without a change on record, else
    /// `ASPIRATION_WINDOW / 2 + the larger recent change`, kept in
    /// `[ASPIRATION_MIN, ASPIRATION_MAX]`.
    pub fn half_width(&self) -> i32 {
        match self.changes.into_iter().flatten().max() {
            None => tp!(ASPIRATION_WINDOW),
            Some(change) => (tp!(ASPIRATION_WINDOW) / 2 + change)
                .clamp(tp!(ASPIRATION_MIN), tp!(ASPIRATION_MAX)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trend(scores: &[i32]) -> ScoreTrend {
        let mut t = ScoreTrend::default();
        for &s in scores {
            t.record(s, false);
        }
        t
    }

    #[test]
    fn no_history_uses_the_default_window() {
        assert_eq!(ScoreTrend::default().half_width(), tp!(ASPIRATION_WINDOW));
        // One score is not a change yet.
        assert_eq!(trend(&[30]).half_width(), tp!(ASPIRATION_WINDOW));
    }

    #[test]
    fn a_stable_score_narrows_to_the_minimum() {
        assert_eq!(
            trend(&[20, 20, 21]).half_width(),
            tp!(ASPIRATION_WINDOW) / 2 + 1
        );
        assert_eq!(
            trend(&[20, 20, 20]).half_width(),
            tp!(ASPIRATION_WINDOW) / 2
        );
        assert_eq!(trend(&[20, 20, 20]).half_width(), tp!(ASPIRATION_MIN));
    }

    #[test]
    fn a_volatile_score_widens_up_to_the_maximum() {
        assert_eq!(
            trend(&[0, 30]).half_width(),
            tp!(ASPIRATION_WINDOW) / 2 + 30
        );
        // The larger of the last two changes counts, not the latest alone.
        assert_eq!(
            trend(&[0, 40, 42]).half_width(),
            tp!(ASPIRATION_WINDOW) / 2 + 40
        );
        // An older swing drops out after two more iterations.
        assert_eq!(
            trend(&[0, 40, 42, 43]).half_width(),
            tp!(ASPIRATION_WINDOW) / 2 + 2
        );
        assert_eq!(trend(&[0, 500]).half_width(), tp!(ASPIRATION_MAX));
        assert_eq!(trend(&[0, -500]).half_width(), tp!(ASPIRATION_MAX));
    }

    #[test]
    fn a_mate_score_resets_the_trend() {
        let mut t = trend(&[0, 400]);
        assert_eq!(t.half_width(), tp!(ASPIRATION_MAX));
        t.record(99_990, true);
        assert_eq!(t.half_width(), tp!(ASPIRATION_WINDOW));
        // The first score after the mate is a fresh start, not a change from the mate.
        t.record(10, false);
        assert_eq!(t.half_width(), tp!(ASPIRATION_WINDOW));
        t.record(15, false);
        assert_eq!(t.half_width(), tp!(ASPIRATION_WINDOW) / 2 + 5);
    }
}
