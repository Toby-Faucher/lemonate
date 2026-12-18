//! Time Management
//!
//! Controls search time allocation and termination.
//! Supports various time control modes: fixed depth, fixed time, and game clocks.
//!
//! # Implementation Notes
//! - Use soft and hard time limits for iterative deepening
//! - Support sudden death and increment time controls
//! - Allow early termination when best move is stable

use std::cell::Cell;
use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicBool, AtomicU64, Ordering},
};
use std::time::{Duration, Instant};

use crate::board::Move;

use super::SearchResult;

/// Which side of an aspiration window a root search failed on (UCI `score ... lowerbound` /
/// `upperbound`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScoreBound {
    /// Fail high: the true score is at least this.
    Lower,
    /// Fail low: the true score is at most this.
    Upper,
}

/// What the search reports while it runs (UCI `info` stream).
#[derive(Clone, Copy, Debug)]
pub enum InfoEvent<'a> {
    /// A completed iterative-deepening iteration.
    Iteration(&'a SearchResult),
    /// A root search that failed outside its aspiration window and is searched again.
    Bound(&'a SearchResult, ScoreBound),
    /// The root move now being searched (1-based `number` in this iteration's order).
    CurrMove { depth: u8, mv: Move, number: usize },
}

/// Receives the search's [`InfoEvent`]s (UCI `info` stream).
#[derive(Clone)]
pub struct InfoSink(Arc<dyn Fn(InfoEvent<'_>) + Send + Sync>);

impl InfoSink {
    /// A sink for completed iterations only; the other events are dropped.
    pub fn new(f: impl Fn(&SearchResult) + Send + Sync + 'static) -> Self {
        Self::with_events(move |event| {
            if let InfoEvent::Iteration(result) = event {
                f(result)
            }
        })
    }

    /// A sink for every [`InfoEvent`].
    pub fn with_events(f: impl Fn(InfoEvent<'_>) + Send + Sync + 'static) -> Self {
        Self(Arc::new(f))
    }

    pub fn emit(&self, result: &SearchResult) {
        (self.0)(InfoEvent::Iteration(result))
    }

    pub fn emit_event(&self, event: InfoEvent<'_>) {
        (self.0)(event)
    }
}

impl std::fmt::Debug for InfoSink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("InfoSink")
    }
}

/// Shared state of a `go ponder` search. While pondering, the clock does not run: the search
/// goes on until `ponderhit` or `stop`. `ponderhit` turns it into a normal timed search whose
/// clock starts at that moment, since that is when the GUI starts our clock.
#[derive(Debug, Default)]
pub struct Ponder {
    hit_at: OnceLock<Instant>,
}

impl Ponder {
    pub fn new() -> Self {
        Self::default()
    }

    /// The opponent played the expected move: start the clock now.
    pub fn hit(&self) {
        let _ = self.hit_at.set(Instant::now());
    }

    /// True until [`hit`](Self::hit) is called.
    pub fn is_pondering(&self) -> bool {
        self.hit_at.get().is_none()
    }

    /// Time since `ponderhit`, zero while still pondering.
    fn clock(&self) -> Duration {
        self.hit_at.get().map_or(Duration::ZERO, |t| t.elapsed())
    }
}

/// Nodes an SMP worker searches between adding them to the shared node
/// counter (see `SearchLimits::shared_nodes`).
pub const SHARED_NODE_BATCH: u64 = 1024;

/// Local nodes between two reads of the game clock while the hard limit is far off. The
/// stop flags and the node limit are checked on every call; only the clock waits. At the
/// engine's speed this is about a tenth of a millisecond.
pub const CLOCK_POLL_NODES: u64 = 128;

/// Time left before the hard limit under which the clock is read more often: every
/// `NEAR_POLL_NODES` nodes while above `TINY_LEFT`, on every call below it.
const NEAR_LEFT: Duration = Duration::from_millis(50);
const TINY_LEFT: Duration = Duration::from_millis(5);
const NEAR_POLL_NODES: u64 = 16;

/// Local nodes to search before the next clock read, given the time left before the hard limit.
fn poll_interval(left: Duration) -> u64 {
    if left > NEAR_LEFT {
        CLOCK_POLL_NODES
    } else if left > TINY_LEFT {
        NEAR_POLL_NODES
    } else {
        1
    }
}

/// Default number of moves to assume remaining in sudden death.
const DEFAULT_MOVES_TO_GO: u32 = 30;

/// Fraction of remaining time to use as base allocation.
const TIME_FRACTION: f64 = 0.05;

/// Maximum fraction of remaining time for hard limit.
const MAX_TIME_FRACTION: f64 = 0.25;

/// Soft limit as fraction of hard limit.
const SOFT_LIMIT_FRACTION: f64 = 0.6;

/// Consecutive iterations with the same best move before the soft limit shrinks.
const STABLE_ITERATIONS: u32 = 4;

/// Soft limit multiplier once the best move is stable.
const STABLE_SCALE: f64 = 0.7;

/// Soft limit multiplier when the best move changed on the last iteration.
const CHANGED_SCALE: f64 = 1.3;

/// Score drop (centipawns) versus the previous iteration that buys extra time.
const SCORE_DROP_CP: i32 = 30;

/// Soft limit multiplier when the score dropped by at least `SCORE_DROP_CP`.
const SCORE_DROP_SCALE: f64 = 1.4;

/// Bounds of the node-fraction multiplier on the soft limit.
const NODE_SCALE_MIN: f64 = 0.5;
const NODE_SCALE_MAX: f64 = 2.0;

/// Soft-limit multiplier from the share of root nodes the best move took: 1 at `reference`
/// (hundredths), falling as the share rises and growing as it falls, `slope` (hundredths) per
/// unit of share. A move that owns most of the nodes is clear, so the search can stop sooner; a
/// move that has not earned its share is worth more time.
pub fn node_fraction_scale(fraction: f64, reference: i32, slope: i32) -> f64 {
    let scale = 1.0 + (f64::from(reference) / 100.0 - fraction) * (f64::from(slope) / 100.0);
    scale.clamp(NODE_SCALE_MIN, NODE_SCALE_MAX)
}

/// Nodes each root move has taken so far in this search (all iterations and re-searches).
#[derive(Clone, Debug, Default)]
struct RootEffort {
    moves: Vec<(Move, u64)>,
    total: u64,
}

impl RootEffort {
    fn same(a: &Move, b: &Move) -> bool {
        a.from == b.from && a.to == b.to && a.move_type == b.move_type
    }

    fn add(&mut self, mv: &Move, nodes: u64) {
        self.total += nodes;
        match self.moves.iter_mut().find(|(m, _)| Self::same(m, mv)) {
            Some((_, n)) => *n += nodes,
            None => self.moves.push((*mv, nodes)),
        }
    }

    /// The share of all root nodes that went under `mv`; `None` before any node was recorded.
    fn fraction(&self, mv: &Move) -> Option<f64> {
        if self.total == 0 {
            return None;
        }
        let nodes = self
            .moves
            .iter()
            .find(|(m, _)| Self::same(m, mv))
            .map_or(0, |(_, n)| *n);
        Some(nodes as f64 / self.total as f64)
    }

    fn clear(&mut self) {
        self.moves.clear();
        self.total = 0;
    }
}

/// Minimum time to allocate (1 millisecond).
const MIN_TIME_MS: u64 = 1;

/// Time control mode for the search.
#[derive(Clone, Debug)]
pub enum TimeControl {
    /// Search to a fixed depth.
    FixedDepth(u8),
    /// Search for a fixed amount of time.
    FixedTime(Duration),
    /// Game clock with remaining time and optional increment.
    GameClock {
        /// Remaining time on our clock.
        remaining: Duration,
        /// Time increment per move (0 for sudden death).
        increment: Duration,
        /// Estimated moves until time control (None for sudden death).
        moves_to_go: Option<u32>,
    },
    /// Infinite search until stopped.
    Infinite,
}

/// Search limits and constraints.
#[derive(Clone, Debug)]
pub struct SearchLimits {
    /// Time control mode.
    pub time_control: TimeControl,
    /// Maximum depth to search (optional).
    pub max_depth: Option<u8>,
    /// Maximum nodes to search (optional).
    pub max_nodes: Option<u64>,
    /// Soft node budget (optional): no new iteration starts once this many nodes are searched.
    /// An iteration already running still finishes (up to `max_nodes`, the hard cap).
    pub soft_nodes: Option<u64>,
    /// Restrict the root search to these moves (UCI `searchmoves`, optional).
    pub root_moves: Option<Vec<Move>>,
    /// Shared stop flag allowing another thread to halt the search
    /// (UCI `stop` command, optional).
    pub stop_signal: Option<Arc<AtomicBool>>,
    /// Helper-only stop flag for Lazy SMP: set by the coordinator when
    /// worker 0 finishes its search, so helpers stop promptly instead of
    /// running to their own limits. Fresh per parallel search and never
    /// shared with the next search; the UCI `stop_signal` above is left
    /// alone (optional).
    pub smp_stop_signal: Option<Arc<AtomicBool>>,
    /// Shared node counter for Lazy SMP node limits: when present (and
    /// `max_nodes` is set), `max_nodes` limits the sum across workers
    /// rather than each worker. Workers add their nodes in batches of
    /// `SHARED_NODE_BATCH`. Created fresh per parallel search (optional).
    pub shared_nodes: Option<Arc<AtomicU64>>,
    /// Time reserved for GUI and communication latency, taken off the budget (UCI
    /// `Move Overhead`). Applies to `movetime` and game-clock searches.
    pub overhead_ms: u64,
    /// Scale the soft limit by the share of root nodes spent on the best move (UCI
    /// `NodeFraction`). Game-clock searches only; off restores the stability/score-drop scaling alone.
    pub node_fraction: bool,
    /// Called after every completed iteration, for streaming `info` lines (optional).
    pub info_sink: Option<InfoSink>,
    /// Number of best root moves to search and report (UCI `MultiPV`); 1 is a normal search.
    pub multipv: usize,
    /// Set for `go ponder`: time limits wait for `ponderhit` (optional).
    pub ponder: Option<Arc<Ponder>>,
}

impl SearchLimits {
    /// Create limits for a fixed depth search.
    pub fn depth(depth: u8) -> Self {
        Self {
            time_control: TimeControl::FixedDepth(depth),
            max_depth: Some(depth),
            max_nodes: None,
            soft_nodes: None,
            root_moves: None,
            stop_signal: None,
            smp_stop_signal: None,
            shared_nodes: None,
            overhead_ms: 0,
            node_fraction: true,
            info_sink: None,
            multipv: 1,
            ponder: None,
        }
    }

    /// Create limits for a fixed time search.
    pub fn movetime(time_ms: u64) -> Self {
        Self {
            time_control: TimeControl::FixedTime(Duration::from_millis(time_ms)),
            max_depth: None,
            max_nodes: None,
            soft_nodes: None,
            root_moves: None,
            stop_signal: None,
            smp_stop_signal: None,
            shared_nodes: None,
            overhead_ms: 0,
            node_fraction: true,
            info_sink: None,
            multipv: 1,
            ponder: None,
        }
    }

    /// Create limits for infinite search.
    pub fn infinite() -> Self {
        Self {
            time_control: TimeControl::Infinite,
            max_depth: None,
            max_nodes: None,
            soft_nodes: None,
            root_moves: None,
            stop_signal: None,
            smp_stop_signal: None,
            shared_nodes: None,
            overhead_ms: 0,
            node_fraction: true,
            info_sink: None,
            multipv: 1,
            ponder: None,
        }
    }

    /// Create limits for a game clock.
    pub fn game_clock(remaining_ms: u64, increment_ms: u64, moves_to_go: Option<u32>) -> Self {
        Self {
            time_control: TimeControl::GameClock {
                remaining: Duration::from_millis(remaining_ms),
                increment: Duration::from_millis(increment_ms),
                moves_to_go,
            },
            max_depth: None,
            max_nodes: None,
            soft_nodes: None,
            root_moves: None,
            stop_signal: None,
            smp_stop_signal: None,
            shared_nodes: None,
            overhead_ms: 0,
            node_fraction: true,
            info_sink: None,
            multipv: 1,
            ponder: None,
        }
    }

    /// Add a node limit to existing limits.
    pub fn with_nodes(mut self, nodes: u64) -> Self {
        self.max_nodes = Some(nodes);
        self
    }

    /// Add a soft node budget: the search stops starting iterations once it has searched `nodes`
    /// nodes, so every iteration it begins is a complete one. `max_nodes` stays a hard cap;
    /// without one, it is set to 4x the soft budget.
    pub fn with_soft_nodes(mut self, nodes: u64) -> Self {
        self.soft_nodes = Some(nodes);
        if self.max_nodes.is_none() {
            self.max_nodes = Some(nodes.saturating_mul(4));
        }
        self
    }

    /// Add a depth limit to existing limits.
    pub fn with_depth(mut self, depth: u8) -> Self {
        self.max_depth = Some(depth);
        self
    }

    /// Restrict the root search to the given moves.
    pub fn with_root_moves(mut self, moves: Vec<Move>) -> Self {
        self.root_moves = Some(moves);
        self
    }

    /// Reserve `ms` milliseconds for communication latency.
    pub fn with_overhead(mut self, ms: u64) -> Self {
        self.overhead_ms = ms;
        self
    }

    /// Turn the node-fraction time factor on or off (UCI `NodeFraction`).
    pub fn with_node_fraction(mut self, on: bool) -> Self {
        self.node_fraction = on;
        self
    }

    /// Report every completed iteration to `sink`.
    pub fn with_info_sink(mut self, sink: InfoSink) -> Self {
        self.info_sink = Some(sink);
        self
    }

    /// Install a shared stop flag checked by the search.
    pub fn with_stop_signal(mut self, signal: Arc<AtomicBool>) -> Self {
        self.stop_signal = Some(signal);
        self
    }

    /// Install the helper-only SMP stop flag (see `smp_stop_signal`).
    pub fn with_smp_stop_signal(mut self, signal: Arc<AtomicBool>) -> Self {
        self.smp_stop_signal = Some(signal);
        self
    }

    /// Install the shared SMP node counter (see `shared_nodes`).
    pub fn with_shared_nodes(mut self, counter: Arc<AtomicU64>) -> Self {
        self.shared_nodes = Some(counter);
        self
    }

    /// Search and report the `n` best root moves (at least 1).
    pub fn with_multipv(mut self, n: usize) -> Self {
        self.multipv = n.max(1);
        self
    }

    /// Ponder: keep searching without a clock until `ponder.hit()`.
    pub fn with_ponder(mut self, ponder: Arc<Ponder>) -> Self {
        self.ponder = Some(ponder);
        self
    }
}

impl Default for SearchLimits {
    fn default() -> Self {
        Self::infinite()
    }
}

/// Manages time allocation and search termination.
pub struct TimeManager {
    /// When the search started.
    start_time: Instant,
    /// Soft time limit (prefer to stop here).
    soft_limit: Duration,
    /// Hard time limit (must stop here).
    hard_limit: Duration,
    /// Original soft limit (before adjustments).
    base_soft_limit: Duration,
    /// Original hard limit (before adjustments).
    base_hard_limit: Duration,
    /// Whether the search has been stopped.
    stopped: bool,
    /// Nodes searched (for node limit checking).
    nodes_searched: u64,
    /// Node limit (if any).
    node_limit: Option<u64>,
    /// Soft node budget (if any): gates starting an iteration, not the running one.
    soft_node_limit: Option<u64>,
    /// Whether time limits apply (false for depth/infinite).
    use_time_limit: bool,
    /// Whether this is a game-clock search (only these scale the soft limit per iteration).
    dynamic_soft: bool,
    /// Whether the node-fraction factor applies (see `SearchLimits::node_fraction`).
    node_fraction: bool,
    /// Nodes per root move, for the node-fraction factor.
    root_effort: RootEffort,
    /// Shared stop flag set by another thread (UCI `stop`).
    stop_signal: Option<Arc<AtomicBool>>,
    /// Helper-only stop flag set by the SMP coordinator when worker 0
    /// finishes (Lazy SMP early stop).
    smp_stop_signal: Option<Arc<AtomicBool>>,
    /// Shared SMP node counter; `node_limit` then bounds the sum across
    /// workers, flushed in batches of `SHARED_NODE_BATCH`.
    shared_nodes: Option<Arc<AtomicU64>>,
    /// Nodes searched locally since the last flush to `shared_nodes`.
    unflushed_nodes: u64,
    /// `go ponder` state: the time limits count from `ponderhit`.
    ponder: Option<Arc<Ponder>>,
    /// The next local node count at which `should_stop` reads the clock.
    next_clock_read: Cell<u64>,
    /// The hard limit has passed. Latched: time does not run backwards.
    expired: Cell<bool>,
    /// A ponder search that has not yet seen its `ponderhit`.
    awaiting_ponderhit: Cell<bool>,
}

impl TimeManager {
    /// Create a new time manager with the given limits.
    pub fn new(limits: &SearchLimits) -> Self {
        let overhead = Duration::from_millis(limits.overhead_ms);
        let (soft_limit, hard_limit, use_time_limit) = match &limits.time_control {
            TimeControl::FixedDepth(_) => {
                // No time limit for fixed depth.
                (Duration::MAX, Duration::MAX, false)
            }
            TimeControl::FixedTime(duration) => {
                // Soft limit is a fraction of the specified time, after the reserve.
                let hard = duration
                    .saturating_sub(overhead)
                    .max(Duration::from_millis(MIN_TIME_MS));
                let soft_ms = (hard.as_millis() as f64 * SOFT_LIMIT_FRACTION) as u64;
                let soft = Duration::from_millis(soft_ms.max(MIN_TIME_MS));
                (soft, hard, true)
            }
            TimeControl::GameClock {
                remaining,
                increment,
                moves_to_go,
            } => {
                let usable = remaining.saturating_sub(overhead);
                let (soft, hard) = Self::calculate_time_budget(usable, *increment, *moves_to_go);
                (soft, hard, true)
            }
            TimeControl::Infinite => {
                // No time limit for infinite search.
                (Duration::MAX, Duration::MAX, false)
            }
        };

        Self {
            start_time: Instant::now(),
            soft_limit,
            hard_limit,
            base_soft_limit: soft_limit,
            base_hard_limit: hard_limit,
            stopped: false,
            nodes_searched: 0,
            node_limit: limits.max_nodes,
            soft_node_limit: limits.soft_nodes,
            use_time_limit,
            dynamic_soft: matches!(limits.time_control, TimeControl::GameClock { .. }),
            node_fraction: limits.node_fraction,
            root_effort: RootEffort::default(),
            stop_signal: limits.stop_signal.clone(),
            smp_stop_signal: limits.smp_stop_signal.clone(),
            shared_nodes: limits.shared_nodes.clone(),
            unflushed_nodes: 0,
            ponder: limits.ponder.clone(),
            next_clock_read: Cell::new(0),
            expired: Cell::new(false),
            awaiting_ponderhit: Cell::new(limits.ponder.as_ref().is_some_and(|p| p.is_pondering())),
        }
    }

    /// Start the clock for a new search.
    pub fn start(&mut self) {
        self.start_time = Instant::now();
        self.stopped = false;
        self.nodes_searched = 0;
        self.unflushed_nodes = 0;
        self.root_effort.clear();
        self.next_clock_read.set(0);
        self.expired.set(false);
        self.awaiting_ponderhit
            .set(self.ponder.as_ref().is_some_and(|p| p.is_pondering()));
    }

    /// Check if we should stop searching.
    ///
    /// Call this periodically during search, as often as every node. The stop flags and the
    /// node limit are checked on every call; the game clock only once per
    /// [`CLOCK_POLL_NODES`] local nodes (more often near the hard limit), because reading it
    /// costs about as much as searching a node. Expiry latches. Use
    /// [`should_stop_now`](Self::should_stop_now) where a stale answer is not acceptable.
    #[inline]
    pub fn should_stop(&self) -> bool {
        self.stop_requested() || self.hard_limit_passed(false)
    }

    /// [`should_stop`](Self::should_stop) with a fresh read of the clock: for the boundaries of
    /// the root search, which are rare.
    pub fn should_stop_now(&self) -> bool {
        self.stop_requested() || self.hard_limit_passed(true)
    }

    /// The stop flags and the node limit: no clock read, safe on every node.
    #[inline]
    fn stop_requested(&self) -> bool {
        // Check stop flag first (fastest).
        if self.stopped {
            return true;
        }

        // Check shared stop signal from another thread.
        if let Some(signal) = &self.stop_signal
            && signal.load(Ordering::Relaxed)
        {
            return true;
        }

        // Check the helper-only signal: worker 0 has finished.
        if let Some(signal) = &self.smp_stop_signal
            && signal.load(Ordering::Relaxed)
        {
            return true;
        }

        // Check node limit (local, plus the shared SMP total when present).
        self.limit_reached()
    }

    /// Whether the hard time limit has passed, reading the clock only when it is due (or
    /// when `force`d).
    #[inline]
    fn hard_limit_passed(&self, force: bool) -> bool {
        if !self.use_time_limit {
            return false;
        }
        if self.expired.get() {
            return true;
        }
        if force || self.nodes_searched >= self.next_clock_read.get() || self.ponderhit_seen() {
            return self.read_clock();
        }
        false
    }

    /// True once, on the first look after `ponderhit`: its clock starts at that moment, so
    /// the countdown that was armed against a clock stuck at zero must not delay the first read.
    #[inline]
    fn ponderhit_seen(&self) -> bool {
        if !self.awaiting_ponderhit.get() {
            return false;
        }
        let hit = self.ponder.as_ref().is_some_and(|p| !p.is_pondering());
        if hit {
            self.awaiting_ponderhit.set(false);
        }
        hit
    }

    /// Read the clock, latch expiry, and arm the countdown to the next read: far from the hard
    /// limit that is `CLOCK_POLL_NODES` nodes away, and it shrinks as the limit nears so the
    /// overrun stays a small fraction of a tiny limit.
    #[inline(never)]
    fn read_clock(&self) -> bool {
        let now = self.clock();
        if now >= self.hard_limit {
            self.expired.set(true);
            return true;
        }
        let interval = poll_interval(self.hard_limit - now);
        self.next_clock_read.set(self.nodes_searched + interval);
        false
    }

    /// Check if the node limit has been reached.
    ///
    /// Cheap (no clock read): safe to call on every node.
    #[inline]
    pub fn limit_reached(&self) -> bool {
        match self.node_limit {
            Some(limit) => {
                self.nodes_searched >= limit
                    || self
                        .shared_nodes
                        .as_ref()
                        .is_some_and(|shared| shared.load(Ordering::Relaxed) >= limit)
            }
            None => false,
        }
    }

    /// Check if we can start another iteration of iterative deepening.
    ///
    /// Returns true if we have enough time for another iteration.
    /// Uses the soft limit to make this decision.
    #[inline]
    pub fn can_start_iteration(&self) -> bool {
        if self.stopped {
            return false;
        }

        if let Some(signal) = &self.stop_signal
            && signal.load(Ordering::Relaxed)
        {
            return false;
        }

        if let Some(signal) = &self.smp_stop_signal
            && signal.load(Ordering::Relaxed)
        {
            return false;
        }

        if self.limit_reached() {
            return false;
        }

        if self
            .soft_node_limit
            .is_some_and(|soft| self.nodes_searched >= soft)
        {
            return false;
        }

        if !self.use_time_limit {
            return true;
        }

        // Use soft limit for iteration decisions.
        self.clock() < self.soft_limit
    }

    /// Signal that the search should stop immediately.
    pub fn stop(&mut self) {
        self.stopped = true;
    }

    /// Install a shared stop flag checked by the search.
    pub fn set_stop_signal(&mut self, signal: Arc<AtomicBool>) {
        self.stop_signal = Some(signal);
    }

    /// Check if the search has been manually stopped.
    #[inline]
    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    /// Get elapsed time since search start.
    #[inline]
    pub fn elapsed(&self) -> Duration {
        self.start_time.elapsed()
    }

    /// Time the limits count: since the start, or since `ponderhit` for a ponder search
    /// (zero while still pondering, so no time limit fires).
    #[inline]
    fn clock(&self) -> Duration {
        match &self.ponder {
            None => self.elapsed(),
            Some(p) => p.clock(),
        }
    }

    /// Get elapsed time in milliseconds.
    #[inline]
    pub fn elapsed_ms(&self) -> u128 {
        self.elapsed().as_millis()
    }

    /// Update node count for node limit checking.
    ///
    /// With a shared SMP counter, nodes are flushed to it in batches of
    /// `SHARED_NODE_BATCH` so the atomic is touched rarely; without one
    /// this is a single local add, exactly as before.
    #[inline]
    pub fn add_nodes(&mut self, nodes: u64) {
        self.nodes_searched += nodes;
        if let Some(shared) = &self.shared_nodes {
            self.unflushed_nodes += nodes;
            if self.unflushed_nodes >= SHARED_NODE_BATCH {
                shared.fetch_add(self.unflushed_nodes, Ordering::Relaxed);
                self.unflushed_nodes = 0;
            }
        }
    }

    /// Get the current node count.
    #[inline]
    pub fn nodes(&self) -> u64 {
        self.nodes_searched
    }

    /// Calculate time allocation for a game clock.
    ///
    /// Uses a simple but effective formula:
    /// - Base time = remaining / moves_to_go
    /// - Add a fraction of the increment
    /// - Soft limit = base time * SOFT_LIMIT_FRACTION
    /// - Hard limit = min(base time, remaining * MAX_TIME_FRACTION)
    ///
    /// # Arguments
    /// * `remaining` - Time remaining on clock
    /// * `increment` - Time increment per move
    /// * `moves_to_go` - Moves until time control (None for sudden death)
    fn calculate_time_budget(
        remaining: Duration,
        increment: Duration,
        moves_to_go: Option<u32>,
    ) -> (Duration, Duration) {
        let remaining_ms = remaining.as_millis() as f64;
        let increment_ms = increment.as_millis() as f64;

        // Estimate moves remaining.
        // At least one move: `movestogo 0` must not divide by zero.
        let moves = moves_to_go.unwrap_or(DEFAULT_MOVES_TO_GO).max(1) as f64;

        // Base allocation: remaining time divided by expected moves.
        let base_time_ms = remaining_ms * TIME_FRACTION + remaining_ms / moves;

        // Add increment (use most of it, save a bit for overhead).
        let with_increment_ms = base_time_ms + increment_ms * 0.9;

        // Hard limit: don't use more than MAX_TIME_FRACTION of remaining time.
        let max_time_ms = remaining_ms * MAX_TIME_FRACTION;
        let hard_limit_ms = with_increment_ms.min(max_time_ms).max(MIN_TIME_MS as f64);

        // Soft limit: fraction of hard limit.
        let soft_limit_ms = (hard_limit_ms * SOFT_LIMIT_FRACTION).max(MIN_TIME_MS as f64);

        (
            Duration::from_millis(soft_limit_ms as u64),
            Duration::from_millis(hard_limit_ms as u64),
        )
    }

    /// Adjust time allocation based on position complexity.
    ///
    /// Spend more time on complex/critical positions.
    /// Factor > 1.0 increases time, < 1.0 decreases time.
    pub fn adjust_for_complexity(&mut self, factor: f32) {
        if !self.use_time_limit {
            return;
        }

        let factor = factor.clamp(0.5, 2.0) as f64;

        // Adjust soft limit (main control for iterations).
        let new_soft_ms = (self.base_soft_limit.as_millis() as f64 * factor) as u64;
        self.soft_limit = Duration::from_millis(new_soft_ms.max(MIN_TIME_MS));

        // Adjust hard limit (but don't exceed original hard limit).
        let new_hard_ms = (self.base_hard_limit.as_millis() as f64 * factor) as u64;
        let capped_hard_ms = new_hard_ms.min(self.base_hard_limit.as_millis() as u64);
        self.hard_limit = Duration::from_millis(capped_hard_ms.max(MIN_TIME_MS));
    }

    /// Adjust time allocation based on best move stability.
    ///
    /// If best move hasn't changed across iterations, we can stop earlier.
    /// More consecutive iterations with the same best move = more reduction.
    pub fn adjust_for_stability(&mut self, same_move_count: u32) {
        if !self.use_time_limit || same_move_count < 4 {
            return;
        }

        // Reduce soft limit based on stability.
        // 4 iterations same move: 90% time
        // 5 iterations same move: 80% time
        // 6+ iterations same move: 70% time
        let factor = match same_move_count {
            4 => 0.9,
            5 => 0.8,
            _ => 0.7,
        };

        let new_soft_ms = (self.soft_limit.as_millis() as f64 * factor) as u64;
        self.soft_limit = Duration::from_millis(new_soft_ms.max(MIN_TIME_MS));
    }

    /// Multiplier for the soft limit from the last iteration's behaviour.
    ///
    /// `stable_iters` counts consecutive iterations (including the last) with the same
    /// best move; `changed` is true when the last iteration switched best move;
    /// `score_drop` is previous score minus current score in centipawns.
    fn dynamic_scale(stable_iters: u32, changed: bool, score_drop: i32) -> f64 {
        let mut scale = 1.0;
        if changed {
            scale *= CHANGED_SCALE;
        } else if stable_iters >= STABLE_ITERATIONS {
            scale *= STABLE_SCALE;
        }
        if score_drop >= SCORE_DROP_CP {
            scale *= SCORE_DROP_SCALE;
        }
        scale
    }

    /// Rescale the soft limit after a finished iteration (game-clock searches only).
    ///
    /// Always derived from the base soft limit and never above the hard limit, so
    /// repeated calls do not compound.
    ///
    /// `node_scale` is the node-fraction multiplier (see [`TimeManager::node_scale`]); it
    /// combines with the stability and score-drop factors by product.
    pub fn adjust_after_iteration(
        &mut self,
        stable_iters: u32,
        changed: bool,
        score_drop: i32,
        node_scale: f64,
    ) {
        if !self.dynamic_soft {
            return;
        }

        let scale = Self::dynamic_scale(stable_iters, changed, score_drop) * node_scale;
        let scaled = self.base_soft_limit.mul_f64(scale);
        self.soft_limit = scaled
            .min(self.hard_limit)
            .max(Duration::from_millis(MIN_TIME_MS).min(self.hard_limit));
    }

    /// Record that the root move `mv` took `nodes` more nodes (game-clock searches with the
    /// node-fraction factor on; a no-op otherwise).
    pub fn record_root_effort(&mut self, mv: &Move, nodes: u64) {
        if self.dynamic_soft && self.node_fraction {
            self.root_effort.add(mv, nodes);
        }
    }

    /// The node-fraction multiplier for the soft limit after an iteration at `depth` whose
    /// best move is `best`: 1 when the factor is off, the search is not a game-clock one, `depth`
    /// is below `min_depth` (shares are noisy there) or no root node was recorded.
    pub fn node_scale(
        &self,
        best: &Move,
        depth: u8,
        min_depth: i32,
        reference: i32,
        slope: i32,
    ) -> f64 {
        if !self.dynamic_soft || !self.node_fraction || i32::from(depth) < min_depth {
            return 1.0;
        }
        match self.root_effort.fraction(best) {
            Some(fraction) => node_fraction_scale(fraction, reference, slope),
            None => 1.0,
        }
    }

    /// Get the soft time limit.
    pub fn soft_limit(&self) -> Duration {
        self.soft_limit
    }

    /// Get the hard time limit.
    pub fn hard_limit(&self) -> Duration {
        self.hard_limit
    }

    /// Reset adjustments to base values.
    pub fn reset_adjustments(&mut self) {
        self.soft_limit = self.base_soft_limit;
        self.hard_limit = self.base_hard_limit;
    }
}

impl Default for TimeManager {
    fn default() -> Self {
        Self {
            start_time: Instant::now(),
            soft_limit: Duration::MAX,
            hard_limit: Duration::MAX,
            base_soft_limit: Duration::MAX,
            base_hard_limit: Duration::MAX,
            stopped: false,
            nodes_searched: 0,
            node_limit: None,
            soft_node_limit: None,
            use_time_limit: false,
            dynamic_soft: false,
            node_fraction: false,
            root_effort: RootEffort::default(),
            stop_signal: None,
            smp_stop_signal: None,
            shared_nodes: None,
            unflushed_nodes: 0,
            ponder: None,
            next_clock_read: Cell::new(0),
            expired: Cell::new(false),
            awaiting_ponderhit: Cell::new(false),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn a_ponder_search_has_no_clock_until_ponderhit() {
        let ponder = Arc::new(Ponder::new());
        let limits = SearchLimits::movetime(20).with_ponder(Arc::clone(&ponder));
        let mut tm = TimeManager::new(&limits);
        // The search started 40 ms ago: twice its movetime.
        tm.start_time = Instant::now() - Duration::from_millis(40);
        assert!(
            !tm.should_stop() && tm.can_start_iteration(),
            "time ran while pondering"
        );
        ponder.hit();
        assert!(
            !tm.should_stop(),
            "the clock must start at ponderhit, not at go"
        );

        // The same search 40 ms after its ponderhit.
        let late = Arc::new(Ponder::new());
        let _ = late.hit_at.set(Instant::now() - Duration::from_millis(40));
        let limits = SearchLimits::movetime(20).with_ponder(late);
        assert!(TimeManager::new(&limits).should_stop());
    }

    #[test]
    fn test_fixed_depth_no_time_limit() {
        let limits = SearchLimits::depth(10);
        let tm = TimeManager::new(&limits);

        assert!(!tm.use_time_limit);
        assert!(tm.can_start_iteration());
        assert!(!tm.should_stop());
    }

    #[test]
    fn test_infinite_no_time_limit() {
        let limits = SearchLimits::infinite();
        let tm = TimeManager::new(&limits);

        assert!(!tm.use_time_limit);
        assert!(tm.can_start_iteration());
        assert!(!tm.should_stop());
    }

    #[test]
    fn test_fixed_time() {
        let limits = SearchLimits::movetime(100); // 100ms
        let mut tm = TimeManager::new(&limits);

        assert!(tm.use_time_limit);
        assert!(tm.can_start_iteration());
        assert!(!tm.should_stop());

        // Wait for time to expire; the clock is next read after a poll interval of nodes.
        thread::sleep(Duration::from_millis(110));
        tm.add_nodes(CLOCK_POLL_NODES);
        assert!(tm.should_stop());
    }

    /// A manager with a 1 s limit that has read the clock once, at node 0.
    fn polled_manager() -> TimeManager {
        let tm = TimeManager::new(&SearchLimits::movetime(1000));
        assert!(!tm.should_stop());
        assert_eq!(tm.next_clock_read.get(), CLOCK_POLL_NODES);
        tm
    }

    #[test]
    fn the_clock_is_read_once_per_poll_interval_of_nodes() {
        let mut tm = polled_manager();
        // The limit passes (as if the clock had run on); nothing reads the clock yet.
        tm.hard_limit = Duration::ZERO;
        assert!(!tm.should_stop());
        tm.add_nodes(CLOCK_POLL_NODES - 1);
        assert!(!tm.should_stop());
        // The poll interval is up.
        tm.add_nodes(1);
        assert!(tm.should_stop());
    }

    #[test]
    fn a_root_boundary_reads_the_clock_at_once() {
        let mut tm = polled_manager();
        tm.hard_limit = Duration::ZERO;
        assert!(!tm.should_stop());
        assert!(tm.should_stop_now());
        // Expiry latched: the plain check now says so too, with no new nodes.
        assert!(tm.should_stop());
    }

    #[test]
    fn expiry_latches() {
        let mut tm = polled_manager();
        tm.hard_limit = Duration::ZERO;
        tm.add_nodes(CLOCK_POLL_NODES);
        assert!(tm.should_stop());
        // Even if the limit were raised again, the search that timed out stays stopped.
        tm.hard_limit = Duration::from_secs(3600);
        tm.add_nodes(10 * CLOCK_POLL_NODES);
        assert!(tm.should_stop());
        // A new search starts clean.
        tm.start();
        assert!(!tm.should_stop());
    }

    #[test]
    fn the_stop_flags_and_the_node_limit_need_no_clock_read() {
        let signal = Arc::new(AtomicBool::new(false));
        let limits = SearchLimits::movetime(1000)
            .with_stop_signal(Arc::clone(&signal))
            .with_nodes(10_000);
        let mut tm = TimeManager::new(&limits);
        assert!(!tm.should_stop());
        assert_eq!(tm.next_clock_read.get(), CLOCK_POLL_NODES);
        // Far from the next clock read, a stop request is still seen on the very next call.
        signal.store(true, Ordering::Relaxed);
        assert!(tm.should_stop());
        signal.store(false, Ordering::Relaxed);
        tm.add_nodes(10_000 - 1);
        assert!(!tm.should_stop());
        tm.add_nodes(1);
        assert!(tm.should_stop());
    }

    #[test]
    fn the_clock_is_read_more_often_near_the_hard_limit() {
        let ms = Duration::from_millis;
        // Far: every CLOCK_POLL_NODES nodes. Near (under 50 ms left): every few nodes.
        // Tiny (under 5 ms left): on every call.
        assert_eq!(poll_interval(Duration::MAX), CLOCK_POLL_NODES);
        assert_eq!(poll_interval(ms(1000)), CLOCK_POLL_NODES);
        assert_eq!(poll_interval(ms(51)), CLOCK_POLL_NODES);
        assert_eq!(poll_interval(ms(50)), NEAR_POLL_NODES);
        assert_eq!(poll_interval(ms(6)), NEAR_POLL_NODES);
        assert_eq!(poll_interval(ms(5)), 1);
        assert_eq!(poll_interval(Duration::ZERO), 1);
        // And the countdown follows it.
        assert_eq!(polled_manager().next_clock_read.get(), CLOCK_POLL_NODES);
    }

    #[test]
    fn ponderhit_is_seen_before_the_next_poll_is_due() {
        let ponder = Arc::new(Ponder::new());
        let limits = SearchLimits::movetime(1000).with_ponder(Arc::clone(&ponder));
        let mut tm = TimeManager::new(&limits);
        assert!(!tm.should_stop());
        // The opponent moved: the clock starts now. Make the budget already spent, and check
        // that the very next call reads it although the poll interval is not up.
        ponder.hit();
        tm.hard_limit = Duration::ZERO;
        assert!(tm.should_stop());
    }

    #[test]
    fn movestogo_zero_budgets_like_one_move() {
        // The API still accepts Some(0); it must not divide by zero (an infinite base that only
        // the 25% cap hid). It now budgets as for one move to go.
        let zero = TimeManager::new(&SearchLimits::game_clock(60_000, 0, Some(0)));
        let one = TimeManager::new(&SearchLimits::game_clock(60_000, 0, Some(1)));
        assert_eq!(zero.soft_limit(), one.soft_limit());
        assert_eq!(zero.hard_limit(), one.hard_limit());
    }

    #[test]
    fn test_game_clock_allocation() {
        // 1 minute remaining, 1 second increment, 20 moves to go.
        let limits = SearchLimits::game_clock(60_000, 1_000, Some(20));
        let tm = TimeManager::new(&limits);

        assert!(tm.use_time_limit);

        // Should allocate reasonable time (not too little, not too much).
        let soft_ms = tm.soft_limit().as_millis();
        let hard_ms = tm.hard_limit().as_millis();

        assert!(soft_ms > 0, "Soft limit should be positive");
        assert!(hard_ms > soft_ms, "Hard limit should exceed soft limit");
        assert!(
            hard_ms <= 15_000,
            "Hard limit should not exceed 25% of remaining: {}",
            hard_ms
        );
    }

    #[test]
    fn test_game_clock_sudden_death() {
        // 30 seconds remaining, no increment, sudden death.
        let limits = SearchLimits::game_clock(30_000, 0, None);
        let tm = TimeManager::new(&limits);

        let hard_ms = tm.hard_limit().as_millis();

        // Should be conservative in sudden death.
        assert!(
            hard_ms <= 7_500,
            "Should be conservative in sudden death: {}",
            hard_ms
        );
    }

    #[test]
    fn test_game_clock_with_increment() {
        // 10 seconds remaining, 5 second increment.
        let limits = SearchLimits::game_clock(10_000, 5_000, None);
        let tm = TimeManager::new(&limits);

        let hard_ms = tm.hard_limit().as_millis();

        // Should use some of the increment.
        assert!(
            hard_ms > 500,
            "Should use some of the increment: {}",
            hard_ms
        );
    }

    #[test]
    fn test_stop_signal() {
        let limits = SearchLimits::infinite();
        let mut tm = TimeManager::new(&limits);

        assert!(!tm.should_stop());
        assert!(!tm.is_stopped());

        tm.stop();

        assert!(tm.should_stop());
        assert!(tm.is_stopped());
        assert!(!tm.can_start_iteration());
    }

    #[test]
    fn test_node_limit() {
        let limits = SearchLimits::infinite().with_nodes(1000);
        let mut tm = TimeManager::new(&limits);

        assert!(!tm.should_stop());

        tm.add_nodes(500);
        assert!(!tm.should_stop());
        assert_eq!(tm.nodes(), 500);

        tm.add_nodes(500);
        assert!(tm.should_stop());
        assert_eq!(tm.nodes(), 1000);
    }

    #[test]
    fn test_smp_stop_signal_halts_helpers() {
        let smp_stop = Arc::new(AtomicBool::new(false));
        let limits = SearchLimits::depth(10).with_smp_stop_signal(Arc::clone(&smp_stop));
        let tm = TimeManager::new(&limits);
        assert!(!tm.should_stop() && tm.can_start_iteration());

        smp_stop.store(true, Ordering::Relaxed);
        assert!(tm.should_stop());
        assert!(!tm.can_start_iteration());
    }

    #[test]
    fn test_shared_nodes_flush_in_batches_and_bound_the_total() {
        let shared = Arc::new(AtomicU64::new(0));
        let limits = SearchLimits::infinite()
            .with_nodes(2 * SHARED_NODE_BATCH)
            .with_shared_nodes(Arc::clone(&shared));
        let mut first = TimeManager::new(&limits);
        let mut second = TimeManager::new(&limits);

        // A partial batch stays local until it fills.
        first.add_nodes(SHARED_NODE_BATCH - 1);
        assert_eq!(shared.load(Ordering::Relaxed), 0);
        assert!(!first.limit_reached() && !second.limit_reached());

        // The batch that fills flushes; the other worker then sees the total.
        first.add_nodes(1);
        assert_eq!(shared.load(Ordering::Relaxed), SHARED_NODE_BATCH);
        assert!(!second.limit_reached());

        second.add_nodes(2 * SHARED_NODE_BATCH);
        assert_eq!(shared.load(Ordering::Relaxed), 3 * SHARED_NODE_BATCH);
        assert!(first.limit_reached() && first.should_stop());
        assert!(!first.can_start_iteration());
    }

    #[test]
    fn test_elapsed_time() {
        let limits = SearchLimits::infinite();
        let tm = TimeManager::new(&limits);

        thread::sleep(Duration::from_millis(10));

        let elapsed = tm.elapsed_ms();
        assert!(
            elapsed >= 10,
            "Elapsed should be at least 10ms: {}",
            elapsed
        );
    }

    #[test]
    fn test_start_resets_timer() {
        let limits = SearchLimits::infinite();
        let mut tm = TimeManager::new(&limits);

        thread::sleep(Duration::from_millis(20));
        let elapsed1 = tm.elapsed_ms();

        tm.start();
        let elapsed2 = tm.elapsed_ms();

        assert!(elapsed1 >= 20);
        assert!(elapsed2 < 10, "Timer should be reset: {}", elapsed2);
    }

    #[test]
    fn test_start_clears_stop_flag() {
        let limits = SearchLimits::infinite();
        let mut tm = TimeManager::new(&limits);

        tm.stop();
        assert!(tm.is_stopped());

        tm.start();
        assert!(!tm.is_stopped());
    }

    #[test]
    fn test_adjust_for_complexity() {
        let limits = SearchLimits::movetime(1000);
        let mut tm = TimeManager::new(&limits);

        let original_soft = tm.soft_limit();

        // Increase complexity.
        tm.adjust_for_complexity(1.5);
        assert!(tm.soft_limit() > original_soft);

        // Reset and decrease complexity.
        tm.reset_adjustments();
        tm.adjust_for_complexity(0.5);
        assert!(tm.soft_limit() < original_soft);
    }

    #[test]
    fn test_adjust_for_stability() {
        let limits = SearchLimits::movetime(1000);
        let mut tm = TimeManager::new(&limits);

        let original_soft = tm.soft_limit();

        // Few iterations - no change.
        tm.adjust_for_stability(2);
        assert_eq!(tm.soft_limit(), original_soft);

        // Many iterations with same move - should reduce.
        tm.adjust_for_stability(6);
        assert!(tm.soft_limit() < original_soft);
    }

    #[test]
    fn dynamic_scale_shrinks_when_stable_and_grows_when_changed() {
        let base = TimeManager::new(&SearchLimits::game_clock(60_000, 0, None));
        let base_soft = base.soft_limit();

        let mut stable = TimeManager::new(&SearchLimits::game_clock(60_000, 0, None));
        stable.adjust_after_iteration(4, false, 0, 1.0);
        assert!(stable.soft_limit() < base_soft);

        let mut few = TimeManager::new(&SearchLimits::game_clock(60_000, 0, None));
        few.adjust_after_iteration(3, false, 0, 1.0);
        assert_eq!(few.soft_limit(), base_soft);

        let mut changed = TimeManager::new(&SearchLimits::game_clock(60_000, 0, None));
        changed.adjust_after_iteration(1, true, 0, 1.0);
        assert!(changed.soft_limit() > base_soft);

        let mut dropped = TimeManager::new(&SearchLimits::game_clock(60_000, 0, None));
        dropped.adjust_after_iteration(2, false, SCORE_DROP_CP, 1.0);
        assert!(dropped.soft_limit() > base_soft);
    }

    #[test]
    fn dynamic_scale_is_capped_by_the_hard_limit_and_does_not_compound() {
        let mut tm = TimeManager::new(&SearchLimits::game_clock(60_000, 0, None));
        let base_soft = tm.soft_limit();
        tm.hard_limit = base_soft + Duration::from_millis(1);
        tm.adjust_after_iteration(1, true, 100, 1.0);
        assert_eq!(tm.soft_limit(), tm.hard_limit());

        let mut tm = TimeManager::new(&SearchLimits::game_clock(60_000, 0, None));
        tm.adjust_after_iteration(1, true, 0, 1.0);
        let once = tm.soft_limit();
        tm.adjust_after_iteration(1, true, 0, 1.0);
        assert_eq!(tm.soft_limit(), once);
    }

    #[test]
    fn dynamic_scale_ignores_non_clock_searches() {
        for limits in [
            SearchLimits::movetime(1000),
            SearchLimits::depth(10),
            SearchLimits::infinite(),
            SearchLimits::infinite().with_nodes(1000),
        ] {
            let mut tm = TimeManager::new(&limits);
            let soft = tm.soft_limit();
            tm.adjust_after_iteration(1, true, 100, 1.0);
            assert_eq!(tm.soft_limit(), soft);
            tm.adjust_after_iteration(10, false, 0, 1.0);
            assert_eq!(tm.soft_limit(), soft);
        }
    }

    #[test]
    fn test_limits_with_depth() {
        let limits = SearchLimits::movetime(1000).with_depth(10);

        assert_eq!(limits.max_depth, Some(10));
        assert!(matches!(limits.time_control, TimeControl::FixedTime(_)));
    }

    #[test]
    fn test_limits_with_nodes() {
        let limits = SearchLimits::infinite().with_nodes(50000);

        assert_eq!(limits.max_nodes, Some(50000));
        assert!(matches!(limits.time_control, TimeControl::Infinite));
    }

    #[test]
    fn soft_nodes_gate_iterations_and_leave_the_hard_cap() {
        let limits = SearchLimits::infinite().with_soft_nodes(1000);
        assert_eq!(limits.soft_nodes, Some(1000));
        assert_eq!(limits.max_nodes, Some(4000));
        // An explicit hard cap wins, whichever order the builders run in.
        assert_eq!(
            SearchLimits::infinite()
                .with_nodes(2500)
                .with_soft_nodes(1000)
                .max_nodes,
            Some(2500)
        );
        let mut tm = TimeManager::new(&limits);
        tm.start();
        tm.add_nodes(999);
        assert!(tm.can_start_iteration() && !tm.should_stop());
        tm.add_nodes(1);
        assert!(
            !tm.can_start_iteration(),
            "budget reached: no new iteration"
        );
        assert!(!tm.should_stop(), "but the running one may finish");
        tm.add_nodes(3000);
        assert!(tm.should_stop(), "the hard cap still stops it");
    }

    #[test]
    fn test_can_start_iteration_respects_soft_limit() {
        let limits = SearchLimits::movetime(50); // 50ms
        let tm = TimeManager::new(&limits);

        assert!(tm.can_start_iteration());

        // Wait past soft limit (60% of 50ms = 30ms).
        thread::sleep(Duration::from_millis(35));
        assert!(!tm.can_start_iteration());
    }

    #[test]
    fn test_minimum_time_allocation() {
        // Very short time - should still allocate at least MIN_TIME_MS.
        let limits = SearchLimits::game_clock(10, 0, Some(100));
        let tm = TimeManager::new(&limits);

        assert!(tm.soft_limit().as_millis() >= MIN_TIME_MS as u128);
        assert!(tm.hard_limit().as_millis() >= MIN_TIME_MS as u128);
    }

    #[test]
    fn overhead_is_taken_off_a_fixed_time_budget() {
        let tm = TimeManager::new(&SearchLimits::movetime(100).with_overhead(30));
        assert_eq!(tm.hard_limit, Duration::from_millis(70));
    }

    #[test]
    fn overhead_larger_than_the_budget_still_leaves_one_millisecond() {
        let tm = TimeManager::new(&SearchLimits::movetime(20).with_overhead(5_000));
        assert_eq!(tm.hard_limit, Duration::from_millis(MIN_TIME_MS));
    }

    #[test]
    fn overhead_shrinks_a_game_clock_budget() {
        let plain = TimeManager::new(&SearchLimits::game_clock(10_000, 0, None));
        let reserved =
            TimeManager::new(&SearchLimits::game_clock(10_000, 0, None).with_overhead(1_000));
        let (_, expected_hard) =
            TimeManager::calculate_time_budget(Duration::from_millis(9_000), Duration::ZERO, None);
        assert_eq!(reserved.hard_limit, expected_hard);
        assert!(reserved.hard_limit < plain.hard_limit);
    }

    #[test]
    fn no_overhead_changes_nothing() {
        let tm = TimeManager::new(&SearchLimits::movetime(100));
        assert_eq!(tm.hard_limit, Duration::from_millis(100));
    }

    fn root_move(to: usize) -> Move {
        Move {
            to: crate::Square::from_index(to),
            ..Move::NONE
        }
    }

    #[test]
    fn the_node_fraction_factor_is_one_at_the_reference_and_falls_as_the_share_rises() {
        assert_eq!(node_fraction_scale(0.6, 60, 100), 1.0);
        let high = node_fraction_scale(0.9, 60, 100);
        let low = node_fraction_scale(0.2, 60, 100);
        assert!((high - 0.7).abs() < 1e-9, "{high}");
        assert!((low - 1.4).abs() < 1e-9, "{low}");
        // Slope 0 switches it off.
        assert_eq!(node_fraction_scale(0.95, 60, 0), 1.0);
        assert_eq!(node_fraction_scale(0.01, 60, 0), 1.0);
    }

    #[test]
    fn the_node_fraction_factor_is_clamped() {
        assert_eq!(node_fraction_scale(1.0, 30, 250), NODE_SCALE_MIN);
        assert_eq!(node_fraction_scale(0.0, 90, 250), NODE_SCALE_MAX);
    }

    #[test]
    fn root_effort_is_the_share_of_all_recorded_nodes() {
        let mut effort = RootEffort::default();
        assert_eq!(effort.fraction(&root_move(1)), None);
        effort.add(&root_move(1), 300);
        effort.add(&root_move(2), 100);
        effort.add(&root_move(1), 100); // a later iteration adds to the same move
        assert_eq!(effort.fraction(&root_move(1)), Some(0.8));
        assert_eq!(effort.fraction(&root_move(2)), Some(0.2));
        assert_eq!(effort.fraction(&root_move(3)), Some(0.0));
        effort.clear();
        assert_eq!(effort.fraction(&root_move(1)), None);
    }

    fn clock_manager_with_effort(best_nodes: u64, other_nodes: u64) -> TimeManager {
        let mut tm = TimeManager::new(&SearchLimits::game_clock(60_000, 0, None));
        tm.record_root_effort(&root_move(1), best_nodes);
        tm.record_root_effort(&root_move(2), other_nodes);
        tm
    }

    #[test]
    fn a_dominant_best_move_shortens_the_soft_limit_and_a_contested_one_lengthens_it() {
        let base = TimeManager::new(&SearchLimits::game_clock(60_000, 0, None)).soft_limit();
        let best = root_move(1);

        let mut dominant = clock_manager_with_effort(950, 50);
        let scale = dominant.node_scale(&best, 12, 8, 60, 100);
        assert!(scale < 1.0, "{scale}");
        dominant.adjust_after_iteration(2, false, 0, scale);
        assert!(dominant.soft_limit() < base);

        let mut contested = clock_manager_with_effort(300, 700);
        let scale = contested.node_scale(&best, 12, 8, 60, 100);
        assert!(scale > 1.0, "{scale}");
        contested.adjust_after_iteration(2, false, 0, scale);
        assert!(contested.soft_limit() > base);
    }

    #[test]
    fn the_node_fraction_factor_multiplies_the_stability_and_score_factors() {
        let base = TimeManager::new(&SearchLimits::game_clock(60_000, 0, None)).soft_limit();
        let mut tm = TimeManager::new(&SearchLimits::game_clock(60_000, 0, None));
        tm.adjust_after_iteration(4, false, 0, 0.5);
        let expected = base.mul_f64(STABLE_SCALE * 0.5);
        assert_eq!(tm.soft_limit(), expected);
    }

    #[test]
    fn node_scale_is_one_when_the_factor_cannot_apply() {
        let best = root_move(1);
        // Too shallow.
        assert_eq!(
            clock_manager_with_effort(950, 50).node_scale(&best, 7, 8, 60, 100),
            1.0
        );
        // No nodes recorded yet.
        let empty = TimeManager::new(&SearchLimits::game_clock(60_000, 0, None));
        assert_eq!(empty.node_scale(&best, 12, 8, 60, 100), 1.0);
        // Option off.
        let mut off =
            TimeManager::new(&SearchLimits::game_clock(60_000, 0, None).with_node_fraction(false));
        off.record_root_effort(&best, 950);
        off.record_root_effort(&root_move(2), 50);
        assert_eq!(off.node_scale(&best, 12, 8, 60, 100), 1.0);
        // Not a game-clock search.
        for limits in [SearchLimits::movetime(1000), SearchLimits::depth(12)] {
            let mut tm = TimeManager::new(&limits);
            tm.record_root_effort(&best, 950);
            tm.record_root_effort(&root_move(2), 50);
            assert_eq!(tm.node_scale(&best, 12, 8, 60, 100), 1.0);
        }
    }

    #[test]
    fn start_forgets_the_root_effort_of_the_last_search() {
        let mut tm = clock_manager_with_effort(950, 50);
        tm.start();
        assert_eq!(tm.node_scale(&root_move(1), 12, 8, 60, 100), 1.0);
    }

    #[test]
    fn the_node_fraction_option_defaults_on() {
        assert!(SearchLimits::game_clock(1000, 0, None).node_fraction);
        assert!(
            !SearchLimits::game_clock(1000, 0, None)
                .with_node_fraction(false)
                .node_fraction
        );
    }
}
