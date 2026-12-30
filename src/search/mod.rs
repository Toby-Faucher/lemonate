//! Search Module
//!
//! Implements the chess search algorithm using negamax with alpha-beta pruning,
//! enhanced with modern techniques for competitive play.
//!
//! # Architecture Overview
//!
//! ```text
//! SearchEngine
//! ├── iterative_deepening()     - Main entry point, searches depth 1, 2, 3...
//! │   └── negamax()             - Core recursive search with alpha-beta
//! │       ├── probe TT          - Check transposition table
//! │       ├── null_move_prune() - Try null move for early cutoff
//! │       ├── MoveOrderer       - Order moves for best cutoffs
//! │       │   ├── Hash move
//! │       │   ├── MVV-LVA captures
//! │       │   ├── Killer moves
//! │       │   └── History heuristic
//! │       ├── Late Move Reductions
//! │       ├── Futility Pruning
//! │       └── quiescence()      - Extend captures at leaf nodes
//! │           └── Stand pat + capture search
//! ├── TranspositionTable        - Hash table of searched positions
//! ├── KillerMoveTable           - Quiet moves causing cutoffs by ply
//! ├── HistoryTable              - Success tracking for quiet moves
//! └── TimeManager               - Time allocation and termination
//! ```

mod correction;
mod eval_scale;
mod fixed_list;
mod history;
mod killer_moves;
mod large_buffer;
mod move_ordering;
pub mod params;
mod smp;
mod time_manager;
mod transposition;

pub use history::{ContinuationHistory, HistoryTable, PawnHistory, PieceTo};
pub use killer_moves::KillerMoveTable;
pub use move_ordering::{
    MAX_MOVES, MoveOrderer, SEE_PIECE_VALUES, ScoredMove, ScoredMoves, is_good_capture,
    order_captures_into, see, take_best,
};
pub use smp::{MAX_THREADS, parallel_search};
pub use time_manager::{
    InfoEvent, InfoSink, Ponder, SHARED_NODE_BATCH, ScoreBound, SearchLimits, TimeControl,
    TimeManager,
};
pub use transposition::{EntryType, SharedTT, TranspositionEntry, TranspositionTable};

use crate::Board;
use crate::board::BoardState;
use crate::board::{Move, MoveType};
use crate::nnue::NnueStack;
use crate::syzygy::SyzygyConfig;
use crate::types::PieceType;
use crate::types::castling::CastlingRights;
use correction::CorrectionHistory;
use fixed_list::FixedList;
use params::tp;
use std::sync::Arc;

/// Mate score constant (high value indicating checkmate).
pub const MATE_SCORE: i32 = 100_000;

/// Value representing infinity for alpha-beta bounds.
pub const INFINITY: i32 = MATE_SCORE + 1000;

/// Score of a tablebase win at the root (less the ply it is found at): above any evaluation,
/// below the mate range, so it never prints or ages as a mate.
pub const TB_WIN_SCORE: i32 = MATE_SCORE - 1000;
const _: () = assert!(TB_WIN_SCORE - MAX_DEPTH as i32 > 30_000);
const _: () = assert!(TB_WIN_SCORE < MATE_SCORE - 500);

/// Maximum search depth.
pub const MAX_DEPTH: u8 = 128;

/// Minimum depth for null move pruning.
pub const NULL_MOVE_MIN_DEPTH: i32 = 3;

/// Minimum depth for internal iterative reduction (no hash move).
pub const IIR_MIN_DEPTH: i32 = 4;

/// Singular extensions: minimum depth at which the hash move is tested.
pub const SINGULAR_MIN_DEPTH: i32 = 7;

/// Singular extensions: the hash entry must be at least `depth - SINGULAR_DEPTH_MARGIN` deep.
pub const SINGULAR_DEPTH_MARGIN: i32 = 3;

/// Double extensions allowed along one line, so a chain of them cannot explode the search.
pub const MAX_DOUBLE_EXTS: u8 = 6;

/// Late move reductions: the first this many moves are never reduced.
pub const LMR_FULL_DEPTH_MOVES: usize = 3;

/// Precomputed LMR table indexed by [depth][move_count], from `params::lmr_cell`;
/// see the `lmr_table_matches_formula` test.
#[cfg(not(feature = "tune"))]
static LMR_TABLE: std::sync::LazyLock<[[i32; 256]; 129]> = std::sync::LazyLock::new(|| {
    let mut table = [[0i32; 256]; 129];
    for (depth, row) in table.iter_mut().enumerate() {
        for (move_count, cell) in row.iter_mut().enumerate() {
            *cell = params::lmr_cell(depth, move_count, params::LMR_BASE, params::LMR_DIVISOR);
        }
    }
    table
});

/// Tune build: the LMR table follows the `LMR_BASE` / `LMR_DIVISOR` options. It is filled on
/// first use and rebuilt by `setoption` (never during a search).
#[cfg(feature = "tune")]
static LMR_TABLE: [[std::sync::atomic::AtomicI32; 256]; 129] =
    [const { [const { std::sync::atomic::AtomicI32::new(0) }; 256] }; 129];

#[cfg(feature = "tune")]
static LMR_INIT: std::sync::Once = std::sync::Once::new();

/// Recompute the tune build's LMR table from the current options.
#[cfg(feature = "tune")]
pub(crate) fn rebuild_lmr_table() {
    use std::sync::atomic::Ordering::Relaxed;
    let (base, divisor) = (tp!(LMR_BASE), tp!(LMR_DIVISOR));
    for (depth, row) in LMR_TABLE.iter().enumerate() {
        for (move_count, cell) in row.iter().enumerate() {
            cell.store(params::lmr_cell(depth, move_count, base, divisor), Relaxed);
        }
    }
}

/// Search time after which `currmove` and aspiration-bound `info` lines are reported.
const INFO_EXTRAS_MS: u128 = 3000;

/// Discrepancy count of the line through a move: the parent's count, plus one when the move
/// was not the first one tried at its node (`move_count` > 1, counted from 1). Saturates.
fn next_discrepancies(parent: u8, move_count: usize) -> u8 {
    parent.saturating_add(u8::from(move_count > 1))
}

/// LMR table entry in 1/1024 ply (`d` <= 128, `m` <= 255).
#[inline]
fn lmr_lookup(d: usize, m: usize) -> i32 {
    #[cfg(not(feature = "tune"))]
    {
        LMR_TABLE[d][m]
    }
    #[cfg(feature = "tune")]
    {
        LMR_INIT.call_once(rebuild_lmr_table);
        LMR_TABLE[d][m].load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// ProbCut: shallowest node where it is tried.
pub const PROBCUT_MIN_DEPTH: i32 = 5;

/// ProbCut: plies removed from the verification search.
pub const PROBCUT_REDUCTION: i32 = 4;

/// Continuation scores used where there is no earlier move (root, after a null move).
static NO_CONTINUATION: history::PieceToScores = [0; 12 * 64];

/// Marks a ply whose static eval is unusable (side to move in check).
const NO_EVAL: i32 = i32::MIN;

/// SEE pruning: deepest node at which losing captures are skipped.
pub const SEE_PRUNE_MAX_DEPTH: i32 = 5;

/// Capture gap pruning: deepest node where a capture that cannot close the gap to alpha is skipped.
const CAPTURE_GAP_MAX_DEPTH: i32 = 5;
/// Capture gap pruning: margin on top of the captured piece, `BASE + PER_DEPTH * depth`.
const CAPTURE_GAP_MARGIN_BASE: i32 = 100;
const CAPTURE_GAP_MARGIN_PER_DEPTH: i32 = 150;

/// Minimum depth at which aspiration windows are used.
const ASPIRATION_MIN_DEPTH: u8 = 5;

/// Maximum ply tracked in the principal variation table.
pub const PV_SIZE: usize = MAX_DEPTH as usize + 1;

/// Check whether two moves share from/to/type (root restriction matching).
#[inline]
fn is_same_move(a: &Move, b: &Move) -> bool {
    a.from == b.from && a.to == b.to && a.move_type == b.move_type
}

/// Check if a score is a mate score.
#[inline]
pub fn is_mate_score(score: i32) -> bool {
    score.abs() > MATE_SCORE - 500
}

/// Convert mate score to moves until mate.
#[inline]
pub fn mate_in(score: i32) -> Option<i32> {
    if is_mate_score(score) {
        Some((MATE_SCORE - score.abs() + 1) / 2)
    } else {
        None
    }
}

/// Search statistics for debugging and UCI info.
#[derive(Clone, Default, Debug)]
pub struct SearchStats {
    /// Total nodes searched.
    pub nodes: u64,
    /// Quiescence nodes searched.
    pub qnodes: u64,
    /// Transposition table hits.
    pub tt_hits: u64,
    /// Transposition table cutoffs.
    pub tt_cutoffs: u64,
    /// Null move cutoffs.
    pub null_cutoffs: u64,
    /// Beta cutoffs (fail high).
    pub beta_cutoffs: u64,
    /// Alpha improvements.
    pub alpha_improvements: u64,
    /// Current search depth.
    pub depth: u8,
    /// Selective depth (max ply reached).
    pub seldepth: u8,
    /// Transposition table fill in permille (0-1000), sampled when the iteration finished.
    pub hashfull: u16,
    /// Successful Syzygy probes (UCI `tbhits`).
    pub tb_hits: u64,
}

impl SearchStats {
    /// Reset all statistics.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// All nodes visited: main search plus quiescence. This is what UCI reports and what
    /// `go nodes` limits.
    pub fn total_nodes(&self) -> u64 {
        self.nodes + self.qnodes
    }

    /// Nodes (main search plus quiescence) per second.
    pub fn nps(&self, elapsed_ms: u128) -> u64 {
        if elapsed_ms == 0 {
            return 0;
        }
        (self.total_nodes() as u128 * 1000 / elapsed_ms) as u64
    }
}

/// Result of a search operation.
#[derive(Clone, Debug, Default)]
pub struct SearchResult {
    /// Best move found.
    pub best_move: Option<Move>,
    /// Score of the position (from side to move's perspective).
    pub score: i32,
    /// Depth searched.
    pub depth: u8,
    /// Principal variation (best line).
    pub pv: Vec<Move>,
    /// Search statistics.
    pub stats: SearchStats,
    /// With `MultiPV` above 1: the best root moves, best first (`lines[0]` is the line above).
    /// Empty for a normal search.
    pub lines: Vec<PvLine>,
}

/// One root move's line in a `MultiPV` search.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PvLine {
    /// Depth this line was searched to (an iteration cut short keeps the previous one's).
    pub depth: u8,
    /// Score from the side to move's perspective.
    pub score: i32,
    /// The line, starting with its root move.
    pub pv: Vec<Move>,
}

/// The main search engine.
pub struct SearchEngine {
    /// Transposition table.
    tt: TranspositionTable,
    /// Shared transposition table for Lazy SMP workers. When `Some`, all
    /// TT probes/stores go here instead of `tt`, so the single-threaded
    /// path (`None`) stays bit-identical to before.
    shared: Option<Arc<SharedTT>>,
    /// Killer move table.
    killers: KillerMoveTable,
    /// History heuristic table.
    history: HistoryTable,
    /// Continuation history (replies to the moves one and two plies back).
    continuation: ContinuationHistory,
    /// Pawn history (quiet moves by pawn structure).
    pawn_history: PawnHistory,
    /// The pawn-history bucket of the position at each ply of the searched line.
    pawn_bucket: [u16; PV_SIZE + 2],
    /// The move made at each ply of the searched line, as continuation-history context
    /// (`None` for a null move).
    played: [Option<PieceTo>; PV_SIZE + 2],
    /// Learnt static-eval corrections per pawn structure.
    correction: CorrectionHistory,
    /// NNUE accumulators along the line being searched.
    nnue: NnueStack,
    /// Time manager.
    time_manager: TimeManager,
    /// Search statistics.
    stats: SearchStats,
    /// Principal variation table (triangular, fixed size, no allocation).
    pv: [[Move; PV_SIZE]; PV_SIZE],
    /// Valid prefix lengths per ply in `pv`.
    pv_len: [u8; PV_SIZE],
    /// Root move restriction from UCI `searchmoves` (None = all moves).
    root_moves: Option<Vec<Move>>,
    /// Per-ply reusable move buffers (capacity retained, no per-node alloc).
    move_buffers: Vec<Vec<Move>>,
    /// Hashes of the positions on the line being searched, preceded by the game history
    /// back to the last irreversible move. `path_root` is where the search proper starts.
    path: Vec<u64>,
    path_root: usize,
    /// First path index a repetition may match: the position just after the latest null move
    /// on the line (0 when there is none). A position before a null move was never really
    /// followed by the line, so repeating it is no draw.
    null_floor: usize,
    /// Where completed iterations are reported (UCI `info` stream), if anywhere.
    info_sink: Option<InfoSink>,
    /// `currmove` and aspiration-bound lines are reported only once the search has run this
    /// long, so short searches print one line per iteration as before.
    info_extras_ms: u128,
    /// Static eval at each ply of the line being searched (`NO_EVAL` when in check), used to
    /// tell whether the side to move is improving on its position two plies ago.
    eval_stack: [i32; PV_SIZE + 2],
    /// Root moves to search and report per iteration (UCI `MultiPV`).
    multipv: usize,
    /// Double extensions taken along the line down to each ply (see `MAX_DOUBLE_EXTS`).
    double_exts: [u8; PV_SIZE + 2],
    /// Discrepancies on the line down to each ply: how many of the moves made so far were not
    /// the first move tried at their node (see `next_discrepancies`). Slot `p` is the count for
    /// the line through the move being searched at ply `p`; the child at `p + 1` reads it.
    discrepancies: [u8; PV_SIZE + 2],
    /// MultiPV lines of the last finished iteration.
    prev_lines: Vec<PvLine>,
    /// Syzygy tablebases for this search (from `SearchLimits`).
    syzygy: Option<SyzygyConfig>,
    /// Probe WDL in the search at nodes with at most this many pieces; 0 = never (no tables,
    /// or the root itself was resolved by the tables).
    tb_max_pieces: u32,
    /// The root move to search first: the last finished iteration's choice, or the move that has
    /// since raised alpha at the root. The root's TT entry cannot stand in for it: a failed-low
    /// search stores whichever move had the highest upper bound there.
    root_hint: Option<Move>,
    /// The last root move of the running iteration to raise alpha, with its score and line. A
    /// move searched before it (the previous choice comes first) is proven no better, so when
    /// the clock cuts the iteration short this is the move to play.
    root_raise: Option<PvLine>,
    /// Nodes spent under each root move so far in this search, over all iterations.
    root_effort: Vec<(Move, u64)>,
}

impl SearchEngine {
    /// Create a new search engine.
    pub fn new() -> Self {
        Self {
            tt: TranspositionTable::default(),
            shared: None,
            killers: KillerMoveTable::new(),
            history: HistoryTable::new(),
            continuation: ContinuationHistory::new(),
            pawn_history: PawnHistory::new(),
            pawn_bucket: [0; PV_SIZE + 2],
            played: [None; PV_SIZE + 2],
            correction: CorrectionHistory::new(),
            nnue: NnueStack::new(MAX_DEPTH as usize + 2),
            time_manager: TimeManager::default(),
            stats: SearchStats::default(),
            pv: [[Move::NONE; PV_SIZE]; PV_SIZE],
            pv_len: [0; PV_SIZE],
            root_moves: None,
            move_buffers: Vec::new(),
            path: Vec::new(),
            path_root: 0,
            null_floor: 0,
            info_sink: None,
            info_extras_ms: INFO_EXTRAS_MS,
            eval_stack: [NO_EVAL; PV_SIZE + 2],
            multipv: 1,
            double_exts: [0; PV_SIZE + 2],
            discrepancies: [0; PV_SIZE + 2],
            prev_lines: Vec::new(),
            syzygy: None,
            tb_max_pieces: 0,
            root_hint: None,
            root_raise: None,
            root_effort: Vec::new(),
        }
    }

    /// Create a search engine with custom transposition table size.
    pub fn with_hash_size(size_mb: usize) -> Self {
        Self {
            tt: TranspositionTable::new(size_mb),
            ..Self::new()
        }
    }

    /// Clear all search state for a new game.
    ///
    /// Only the thread-local state (including the private TT) is cleared.
    /// The shared SMP table, when present, is managed by the search
    /// coordinator (cleared once per game, not once per worker).
    pub fn new_game(&mut self) {
        self.tt.clear();
        self.killers.clear();
        self.history.clear();
        self.continuation.clear();
        self.pawn_history.clear();
        self.correction.clear();
        self.stats.reset();
        self.pv_len = [0; PV_SIZE];
        for buf in &mut self.move_buffers {
            buf.clear();
        }
    }

    /// Point this engine at a shared SMP transposition table. All TT
    /// probes/stores then go to the shared table instead of the private
    /// one. Set to `None` to restore single-threaded behavior.
    pub fn set_shared_tt(&mut self, tt: Option<Arc<SharedTT>>) {
        self.shared = tt;
    }

    /// Probe the active transposition table (shared when set, else private). `board` is the
    /// position `hash` belongs to: the shared table rebuilds the hash move on it.
    #[inline]
    fn tt_probe(&self, hash: u64, board: &Board) -> Option<TranspositionEntry> {
        if let Some(shared) = &self.shared {
            shared.probe(hash, board)
        } else {
            self.tt.probe(hash, board)
        }
    }

    /// Prefetch the active transposition table slot for `hash`.
    #[inline]
    fn tt_prefetch(&self, hash: u64) {
        match &self.shared {
            Some(shared) => shared.prefetch(hash),
            None => self.tt.prefetch(hash),
        }
    }

    /// Store into the active transposition table (shared when set, else private).
    #[inline]
    fn tt_store(
        &mut self,
        hash: u64,
        score: i32,
        depth: u8,
        entry_type: EntryType,
        best_move: Option<Move>,
        eval: Option<i32>,
    ) {
        if let Some(shared) = &self.shared {
            shared.store(hash, score, depth, entry_type, best_move, eval);
        } else {
            self.tt
                .store(hash, score, depth, entry_type, best_move, eval);
        }
    }

    /// Fill of the active transposition table in permille.
    fn tt_hashfull(&self) -> u16 {
        match &self.shared {
            Some(shared) => shared.hashfull(),
            None => self.tt.hashfull(),
        }
    }

    /// Store a quiescence result in the active table (see `store_qs`). Mate-range scores are
    /// skipped: quiescence does not track mate distance.
    #[inline]
    fn tt_store_qs(&mut self, hash: u64, score: i32, entry_type: EntryType, eval: Option<i32>) {
        if score.abs() >= MATE_SCORE - MAX_DEPTH as i32 {
            return;
        }
        if let Some(shared) = &self.shared {
            shared.store_qs(hash, score, entry_type, eval);
        } else {
            self.tt.store_qs(hash, score, entry_type, eval);
        }
    }

    /// Bump the age of the active transposition table.
    fn tt_new_search(&mut self) {
        if let Some(shared) = &self.shared {
            shared.new_search();
        } else {
            self.tt.new_search();
        }
    }

    /// Search for the best move with the given limits.
    ///
    /// This is the main entry point for the search.
    pub fn search(&mut self, board: &Board, limits: SearchLimits) -> SearchResult {
        self.search_from_depth(board, limits, 1)
    }

    /// Search starting iterative deepening at `start_depth` instead of 1.
    ///
    /// Used by Lazy SMP helpers: staggering starting depths diversifies
    /// the workers. A `start_depth` of 1 behaves exactly like [`search`](Self::search).
    pub fn search_from_depth(
        &mut self,
        board: &Board,
        limits: SearchLimits,
        start_depth: u8,
    ) -> SearchResult {
        // Create and start time manager.
        self.time_manager = TimeManager::new(&limits);
        self.time_manager.start();

        // Store max depth from limits.
        let max_depth = limits.max_depth;

        // Store root move restriction (UCI searchmoves).
        self.root_moves = limits.root_moves.clone();
        self.info_sink = limits.info_sink.clone();
        self.multipv = limits.multipv.max(1);
        self.prev_lines.clear();
        self.syzygy = limits.syzygy.clone();

        // Age history table for fresh search.
        self.history.age();

        // Clear killers for new search.
        self.killers.clear();

        // Increment TT age.
        self.tt_new_search();

        // Reset statistics.
        self.stats.reset();

        // Run iterative deepening.
        self.iterative_deepening(board, max_depth, start_depth)
    }

    /// Worker entry point for Lazy SMP searches sharing one table.
    ///
    /// Identical to [`search_from_depth`](Self::search_from_depth) except
    /// it does NOT bump the shared table age — the coordinator bumps it
    /// exactly once per search so replacement stays equivalent to the
    /// single-threaded table.
    pub(crate) fn search_worker(
        &mut self,
        board: &Board,
        limits: SearchLimits,
        start_depth: u8,
    ) -> SearchResult {
        // Create and start time manager.
        self.time_manager = TimeManager::new(&limits);
        self.time_manager.start();

        // Store max depth from limits.
        let max_depth = limits.max_depth;

        // Store root move restriction (UCI searchmoves).
        self.root_moves = limits.root_moves.clone();
        self.info_sink = limits.info_sink.clone();
        self.multipv = limits.multipv.max(1);
        self.prev_lines.clear();
        self.syzygy = limits.syzygy.clone();

        // Age history table for fresh search.
        self.history.age();

        // Clear killers for new search.
        self.killers.clear();

        // NOTE: no tt_new_search() here — see doc comment above.

        // Reset statistics.
        self.stats.reset();

        // Run iterative deepening.
        self.iterative_deepening(board, max_depth, start_depth)
    }

    /// Iterative deepening search.
    ///
    /// Searches to increasing depths until time runs out.
    /// Each iteration uses results from previous iterations for move ordering.
    fn iterative_deepening(
        &mut self,
        board: &Board,
        max_depth: Option<u8>,
        start_depth: u8,
    ) -> SearchResult {
        let mut result = SearchResult::default();
        let mut board = board.clone();
        board.enable_history();
        self.seed_path(&board);
        self.nnue.reset(&board);
        self.tb_max_pieces = self.syzygy.as_ref().map_or(0, SyzygyConfig::max_pieces);
        if self.tb_max_pieces > 0 {
            self.tb_filter_root(&mut board);
        }

        let max_depth = max_depth.unwrap_or(MAX_DEPTH).max(1);
        // Helpers with a stagger above the cap still search the cap.
        let start_depth = start_depth.clamp(1, max_depth);

        self.root_hint = None;
        self.root_effort.clear();

        // Best-move stability and score trend, for scaling the soft time limit.
        let mut stable_iters = 0u32;

        for depth in start_depth..=max_depth {
            // Check if we should stop before starting new iteration.
            if depth > 1 && !self.time_manager.can_start_iteration() {
                break;
            }

            self.stats.depth = depth;

            // Reset PV lengths for this iteration.
            self.pv_len = [0; PV_SIZE];
            self.root_hint = result.best_move;
            self.root_raise = None;

            // Search at this depth.
            // Aspiration window from the previous iteration's score once the
            // score is stable enough (depth >= 5) and not a mate score.
            let (score, best_move) = if depth >= ASPIRATION_MIN_DEPTH
                && result.depth > 0
                && !is_mate_score(result.score)
            {
                self.aspiration_search(&mut board, depth, result.score)
            } else {
                // Full window search.
                let score = self.negamax(&mut board, depth as i32, -INFINITY, INFINITY, 0, None);
                let best_move = match self.pv_first_move() {
                    Some(mv) => Some(mv),
                    None => self.get_hash_move(&board),
                };
                (score, best_move)
            };

            // Check if search was stopped (a fresh clock read at an iteration boundary). An
            // interrupted iteration is dropped, except a first one that finished at least one root
            // move: its score and move are real, and the search has nothing better. One that
            // finished none has no score (-INFINITY).
            // A later one still gives its move when a root move raised alpha: the previous choice
            // is searched first, so a new move was found better than it at this depth. The depth
            // and statistics stay those of the last finished iteration.
            if self.should_stop_now() && (depth > 1 || self.pv_first_move().is_none()) {
                if result.depth > 0
                    && let Some(line) = self.root_raise.take()
                {
                    result.best_move = line.pv.first().copied();
                    result.score = line.score;
                    result.pv = line.pv;
                }
                break;
            }

            // Scale the soft limit by best-move stability and score drop (game clock only).
            if result.depth > 0 {
                let changed = best_move != result.best_move;
                stable_iters = if changed { 1 } else { stable_iters + 1 };
                let drop = if is_mate_score(score) || is_mate_score(result.score) {
                    0
                } else {
                    result.score - score
                };
                let node_scale = match best_move {
                    // The other MultiPV lines search the root again, which blurs the shares.
                    Some(mv) if self.multipv == 1 => {
                        TimeManager::node_share_scale(depth, self.root_share(mv))
                    }
                    _ => 1.0,
                };
                self.time_manager
                    .adjust_after_iteration(stable_iters, changed, drop, node_scale);
            } else {
                stable_iters = 1;
            }

            // Update result with this iteration's findings.
            result.score = score;
            result.depth = depth;
            result.best_move = best_move;
            result.pv = if self.pv_len[0] > 0 {
                self.pv[0][..self.pv_len[0] as usize].to_vec()
            } else {
                self.extract_pv(&mut board, depth)
            };
            if self.multipv > 1 {
                result.lines = self.search_other_lines(&mut board, depth, &result);
            }
            result.stats = self.stats.clone();
            result.stats.hashfull = self.tt_hashfull();

            // Stream the finished iteration to the GUI while the search is still running.
            if let Some(sink) = &self.info_sink {
                sink.emit(&result);
            }
        }

        // The stats were copied when the last iteration finished. Report every node searched,
        // including an iteration cut off by time or `stop`, so the final UCI line shows the
        // real node count and the stop time.
        result.stats.nodes = self.stats.nodes;
        result.stats.qnodes = self.stats.qnodes;

        // Out of time before even depth 1 produced a move (tiny clock, or a
        // search stopped immediately): still answer with a legal move rather
        // than let the GUI receive `bestmove 0000`. No legal move at all means
        // the game is over and the score from the search stands.
        if result.best_move.is_none() {
            let hash_move = self.get_hash_move(&board);
            let mut legal = board.generate_legal_moves();
            // Within `searchmoves`, if any of them is legal (as the search itself does).
            if let Some(r) = &self.root_moves
                && legal.iter().any(|m| r.iter().any(|rm| is_same_move(rm, m)))
            {
                legal.retain(|m| r.iter().any(|rm| is_same_move(rm, m)));
            }
            let fallback = hash_move
                .filter(|m| legal.contains(m))
                .or_else(|| legal.first().copied());
            if let Some(mv) = fallback {
                result.best_move = Some(mv);
                result.pv = vec![mv];
                result.score = 0;
                result.depth = result.depth.max(1);
            }
        }

        result
    }

    /// MultiPV: after the normal search of `depth` found `best` (line 1), search the root again
    /// without the moves already reported, once per further line. Returns every line, best
    /// first. A line the clock cut short keeps its result from the previous iteration.
    ///
    /// Line 1 is the normal search, so `MultiPV 1` searches exactly the same tree as before.
    fn search_other_lines(
        &mut self,
        board: &mut Board,
        depth: u8,
        best: &SearchResult,
    ) -> Vec<PvLine> {
        let previous = std::mem::take(&mut self.prev_lines);
        let base = self.root_moves.clone();
        let mut candidates = board.generate_legal_moves();
        let restricted = base.as_ref().is_some_and(|r| {
            candidates
                .iter()
                .any(|mv| r.iter().any(|rm| is_same_move(rm, mv)))
        });
        if let Some(r) = &base
            && restricted
        {
            candidates.retain(|mv| r.iter().any(|rm| is_same_move(rm, mv)));
        }

        let mut lines = vec![PvLine {
            depth,
            score: best.score,
            pv: best.pv.clone(),
        }];
        let mut reported: Vec<Move> = best.best_move.into_iter().collect();
        let mut stopped = false;
        while lines.len() < self.multipv {
            let rest: Vec<Move> = candidates
                .iter()
                .copied()
                .filter(|mv| !reported.iter().any(|r| is_same_move(r, mv)))
                .collect();
            if rest.is_empty() {
                break;
            }
            let first = rest[0];
            let previous_score = previous
                .iter()
                .find(|l| {
                    l.pv.first()
                        .is_some_and(|m| rest.iter().any(|r| is_same_move(r, m)))
                })
                .map(|l| l.score);
            self.root_moves = Some(rest);
            self.root_hint = None;
            self.pv_len = [0; PV_SIZE];
            let (score, mv) = match previous_score {
                Some(s) if depth >= ASPIRATION_MIN_DEPTH && !is_mate_score(s) => {
                    self.aspiration_search(board, depth, s)
                }
                _ => {
                    let score = self.negamax(board, depth as i32, -INFINITY, INFINITY, 0, None);
                    (score, self.pv_first_move())
                }
            };
            if self.should_stop_now() {
                stopped = true;
                break;
            }
            let pv = if self.pv_len[0] > 0 {
                self.pv[0][..self.pv_len[0] as usize].to_vec()
            } else {
                vec![mv.unwrap_or(first)]
            };
            reported.push(pv[0]);
            lines.push(PvLine { depth, score, pv });
        }
        self.root_moves = base;

        // Lines 2.. in score order; line 1 stays the normal search's choice.
        lines[1..].sort_by_key(|l| std::cmp::Reverse(l.score));
        if stopped {
            for line in previous {
                if lines.len() >= self.multipv {
                    break;
                }
                if line
                    .pv
                    .first()
                    .is_some_and(|m| !reported.iter().any(|r| is_same_move(r, m)))
                {
                    reported.push(line.pv[0]);
                    lines.push(line);
                }
            }
        }
        // Put line 1's move back in the root entry for the next iteration. Under `searchmoves`
        // its score is only a lower bound of the position.
        if let Some(mv) = best.best_move {
            let hash = board.position_hash();
            let bound = if restricted {
                EntryType::LowerBound
            } else {
                EntryType::Exact
            };
            self.tt_store(hash, best.score, depth, bound, Some(mv), None);
        }
        self.prev_lines = lines.clone();
        lines
    }

    /// Aspiration window search.
    ///
    /// Uses a narrow window around the previous score to get more cutoffs.
    /// Falls back to full window if score is outside the window.
    fn aspiration_search(
        &mut self,
        board: &mut Board,
        depth: u8,
        previous_score: i32,
    ) -> (i32, Option<Move>) {
        let mut delta = tp!(ASPIRATION_WINDOW);
        let mut alpha = (previous_score - delta).max(-INFINITY);
        let mut beta = (previous_score + delta).min(INFINITY);

        loop {
            let score = self.negamax(board, depth as i32, alpha, beta, 0, None);

            // Check for time out.
            if self.should_stop_now() {
                let best_move = match self.pv_first_move() {
                    Some(mv) => Some(mv),
                    None => self.get_hash_move(board),
                };
                return (score, best_move);
            }

            let full_window = alpha <= -INFINITY && beta >= INFINITY;
            if !full_window && (score <= alpha || score >= beta) {
                let bound = if score >= beta {
                    ScoreBound::Lower
                } else {
                    ScoreBound::Upper
                };
                self.report_bound(depth, score, bound);
            }
            if score <= alpha && !full_window {
                // Fail low - pull beta toward alpha and widen alpha.
                beta = (alpha + beta) / 2;
                alpha = (score - delta).max(-INFINITY);
            } else if score >= beta && !full_window {
                // Fail high - widen beta.
                beta = (score + delta).min(INFINITY);
            } else {
                // Score is within the window (or the window was full).
                let best_move = match self.pv_first_move() {
                    Some(mv) => Some(mv),
                    None => self.get_hash_move(board),
                };
                return (score, best_move);
            }

            delta *= 2;

            // Fall back to the open side(s) of the window if delta gets
            // large, or if a bound reaches mate range.
            if delta > 200 {
                alpha = -INFINITY;
                beta = INFINITY;
            } else {
                if alpha < -(MATE_SCORE - 500) {
                    alpha = -INFINITY;
                }
                if beta > MATE_SCORE - 500 {
                    beta = INFINITY;
                }
            }
        }
    }

    /// Whether `currmove` and bound lines are due: a sink is listening and the search has run
    /// [`INFO_EXTRAS_MS`]. Reads the clock, so it is called only at the root.
    fn info_extras_due(&self) -> bool {
        self.info_sink.is_some() && self.time_manager.elapsed_ms() >= self.info_extras_ms
    }

    /// Root move `mv` raised alpha: keep it for an interrupted iteration and search it first in a
    /// repeat of this one (see `root_raise`, `root_hint`).
    #[cold]
    #[inline(never)]
    fn record_root_raise(&mut self, mv: Move, score: i32) {
        self.root_hint = Some(mv);
        self.root_raise = Some(PvLine {
            depth: self.stats.depth,
            score,
            pv: self.pv[0][..self.pv_len[0] as usize].to_vec(),
        });
    }

    /// Add `nodes` to the count of root move `mv`.
    #[cold]
    #[inline(never)]
    fn record_root_effort(&mut self, mv: Move, nodes: u64) {
        match self.root_effort.iter_mut().find(|(m, _)| *m == mv) {
            Some((_, n)) => *n += nodes,
            None => self.root_effort.push((mv, nodes)),
        }
    }

    /// The share (0 to 1) of this search's root nodes that went under root move `mv`.
    fn root_share(&self, mv: Move) -> f64 {
        let total: u64 = self.root_effort.iter().map(|(_, n)| n).sum();
        let own = self
            .root_effort
            .iter()
            .find(|(m, _)| *m == mv)
            .map_or(0, |(_, n)| *n);
        own as f64 / total.max(1) as f64
    }

    /// Report the root move about to be searched (`currmove`), once the extras are due.
    /// Out of line and cold: it runs only at the root, and keeping it out of `negamax`'s
    /// move loop keeps that loop's code as it was.
    #[cold]
    #[inline(never)]
    fn report_currmove(&self, mv: Move, number: usize) {
        if !self.info_extras_due() {
            return;
        }
        if let Some(sink) = &self.info_sink {
            sink.emit_event(InfoEvent::CurrMove {
                depth: self.stats.depth,
                mv,
                number,
            });
        }
    }

    /// Report a root search that failed outside its aspiration window (`score ... lowerbound`
    /// or `upperbound`), with the line the failed search left in the PV table.
    #[cold]
    #[inline(never)]
    fn report_bound(&mut self, depth: u8, score: i32, bound: ScoreBound) {
        if !self.info_extras_due() {
            return;
        }
        let mut result = SearchResult {
            score,
            depth,
            pv: self.pv[0][..self.pv_len[0] as usize].to_vec(),
            stats: self.stats.clone(),
            ..SearchResult::default()
        };
        result.stats.hashfull = self.tt_hashfull();
        if let Some(sink) = &self.info_sink {
            sink.emit_event(InfoEvent::Bound(&result, bound));
        }
    }

    /// Negamax search with alpha-beta pruning.
    ///
    /// The core recursive search function.
    ///
    /// # Arguments
    /// * `board` - The current position
    /// * `depth` - Remaining depth to search
    /// * `alpha` - Lower bound (best score we can guarantee)
    /// * `beta` - Upper bound (opponent's best guarantee)
    /// * `ply` - Distance from root (for mate scoring)
    /// * `excluded` - Move to skip (singular verification search only); such a node
    ///   neither reads nor writes the transposition table and does no null move or IIR
    ///
    /// # Returns
    /// The score of the position from the current player's perspective.
    fn negamax(
        &mut self,
        board: &mut Board,
        mut depth: i32,
        mut alpha: i32,
        beta: i32,
        ply: u8,
        excluded: Option<Move>,
    ) -> i32 {
        // Save original alpha for TT entry type determination.
        let original_alpha = alpha;

        // This node starts with an empty PV. Without the reset a node that returns early
        // (leaf, cutoff, draw) or fails low keeps the PV length left by an earlier sibling,
        // and its parent would copy that stale tail into the reported line.
        if (ply as usize) < PV_SIZE {
            self.pv_len[ply as usize] = 0;
        }

        // Update selective depth.
        if ply > self.stats.seldepth {
            self.stats.seldepth = ply;
        }

        // Check for time limit periodically.
        if self.stats.nodes & 2047 == 0 && self.should_stop() {
            return 0;
        }

        let hash = board.position_hash();

        // Draws by rule. Checked before the TT probe so a stale stored score cannot
        // hide them, and before the horizon: the move that reached a leaf can complete a
        // repetition or the 50-move count, which quiescence does not check. Never at the
        // root: the engine must still pick a move there.
        if ply > 0 {
            if self.is_repetition(board, hash) || board.is_insufficient_material() {
                return 0;
            }
            if board.halfmove_clock() >= 100 {
                // Checkmate on the move that completes the count takes precedence over
                // the 50-move draw.
                if self.move_buffers.len() <= ply as usize {
                    self.move_buffers.resize_with(ply as usize + 1, Vec::new);
                }
                let buf = &mut self.move_buffers[ply as usize];
                board.generate_legal_moves_into(buf);
                return if buf.is_empty() && board.is_in_check() {
                    -MATE_SCORE + ply as i32
                } else {
                    0
                };
            }
        }

        // Leaf node - use quiescence search.
        if depth <= 0 {
            return self.quiescence(board, alpha, beta, ply);
        }

        // Enforce node limit exactly (the periodic check below can
        // overshoot by up to 2047 nodes). Checked before counting: a node
        // that only sees the limit and returns is not searched.
        if self.time_manager.limit_reached() {
            return 0;
        }
        self.stats.nodes += 1;
        self.time_manager.add_nodes(1);

        // Check for maximum ply.
        if ply >= MAX_DEPTH {
            return self.static_eval(board);
        }

        let is_pv = beta - alpha > 1;
        self.pawn_bucket[ply as usize] = PawnHistory::bucket(board) as u16;

        // TT probing - get hash move and potentially cutoff
        let mut hash_move: Option<Move> = None;
        let mut hash_entry: Option<TranspositionEntry> = None;
        if let Some(entry) = self.tt_probe(hash, board) {
            self.stats.tt_hits += 1;
            hash_move = entry.best_move;
            hash_entry = Some(entry);

            // TT cutoff for non-PV nodes with sufficient depth (never in a verification
            // search: the entry describes the position with the excluded move included).
            if !is_pv
                && excluded.is_none()
                && entry.depth >= depth as u8
                && let Some(score) = entry.get_score(alpha, beta, ply)
            {
                self.stats.tt_cutoffs += 1;
                return score;
            }
        }

        if ply == 0 && self.root_hint.is_some() {
            hash_move = self.root_hint;
        }

        // Syzygy WDL probe: exact for a position just after a capture or pawn move (the 50-move
        // count at 0) without castling rights. A win or loss cuts when it settles the window;
        // a draw always does. At a PV node that does not cut, a win is a floor for the score
        // and a loss a cap (`INFINITY` / `-INFINITY` when nothing was probed: no effect).
        let mut tb_floor = -INFINITY;
        let mut tb_cap = INFINITY;
        if ply > 0
            && excluded.is_none()
            && self.tb_max_pieces > 0
            && board.halfmove_clock() == 0
            && board.all_pieces().count_pieces() <= self.tb_max_pieces
            && board.castling_rights() == CastlingRights::none()
            && let Some(wdl) = self
                .syzygy
                .as_ref()
                .and_then(|tb| tb.tablebase.probe_wdl(board))
        {
            self.stats.tb_hits += 1;
            let (score, bound) = match wdl {
                2 => (TB_WIN_SCORE - ply as i32, EntryType::LowerBound),
                -2 => (-TB_WIN_SCORE + ply as i32, EntryType::UpperBound),
                // Cursed wins and blessed losses are draws under the 50-move rule; a nudge
                // keeps the side with the extra chances interested.
                w => (2 * w, EntryType::Exact),
            };
            let cuts = match bound {
                EntryType::Exact => true,
                EntryType::LowerBound => score >= beta,
                EntryType::UpperBound => score <= alpha,
            };
            if cuts {
                let tb_depth = (depth + 6).min(MAX_DEPTH as i32 - 1) as u8;
                self.tt_store(hash, score, tb_depth, bound, None, None);
                return score;
            }
            if is_pv {
                if bound == EntryType::LowerBound {
                    tb_floor = score;
                    alpha = alpha.max(score);
                } else {
                    tb_cap = score;
                }
            }
        }

        if self.move_buffers.len() <= ply as usize {
            self.move_buffers.resize_with(ply as usize + 1, Vec::new);
        }

        // A legal hash move is searched before any other move is generated: when it cuts, the
        // node never generates or scores the rest. It also proves the side to move is neither
        // mated nor stalemated. Not at the root (`searchmoves`, MultiPV) and not in a singular
        // verification, which excludes exactly that move.
        let hash_first = hash_move.filter(|&hm| {
            ply > 0
                && excluded.is_none()
                && board.is_legal_generated(hm, &mut self.move_buffers[ply as usize])
        });
        let mut generated = false;
        let in_check = board.is_in_check();
        if hash_first.is_none() {
            // The pruning below cuts most nodes without a hash move before any move is needed,
            // so there it is enough to know that this is no stalemate.
            if hash_move.is_none() && !in_check && ply > 0 {
                if !board.has_legal_move(&mut self.move_buffers[ply as usize]) {
                    return 0;
                }
            } else {
                if let Some(score) = self.generate_moves(board, ply) {
                    return score;
                }
                generated = true;
            }
        }

        // Static evaluation for pruning decisions. Every use is guarded by `!in_check`, so it is
        // not computed in check (`NO_EVAL`), and an eval stored with the TT entry is reused.
        let raw_eval = if in_check {
            NO_EVAL
        } else {
            hash_entry
                .and_then(|e| e.static_eval())
                .unwrap_or_else(|| self.static_eval(board))
        };
        // The raw eval is stored with this node's TT entry so the next visit can skip the
        // evaluation; pruning uses it corrected by the pawn-structure correction history.
        let tt_eval = (!in_check).then_some(raw_eval);
        let static_eval = if in_check {
            NO_EVAL
        } else {
            self.corrected_eval(board, raw_eval)
        };

        // Improving: the static eval is higher than it was two plies ago, so this side is
        // doing better than the line suggested. Pruning can be a little bolder when it is
        // not, and a little more careful when it is.
        self.eval_stack[ply as usize] = static_eval;
        let improving = ply >= 2
            && !in_check
            && self.eval_stack[ply as usize - 2] != NO_EVAL
            && static_eval > self.eval_stack[ply as usize - 2];

        // Reverse futility pruning: static eval far above beta at shallow depth.
        if !is_pv
            && !in_check
            && (1..=tp!(REVERSE_FUTILITY_MAX_DEPTH)).contains(&depth)
            && beta.abs() < MATE_SCORE - MAX_DEPTH as i32
            && self.can_null_move(board, ply)
        {
            let margin = tp!(REVERSE_FUTILITY_MARGIN) * depth
                - if improving {
                    tp!(RFP_IMPROVING_MARGIN)
                } else {
                    0
                };
            if static_eval - margin >= beta {
                return static_eval - margin;
            }
        }

        // Internal iterative reduction: with no hash move the ordering is
        // poor, so search one ply shallower (depth stays >= IIR_MIN_DEPTH - 1).
        if !in_check && depth >= IIR_MIN_DEPTH && hash_move.is_none() && excluded.is_none() {
            depth -= 1;
        }

        // Discrepancies on the line to this node (the parent's count). Children that are not
        // reached through the move loop (null move, ProbCut, verification) inherit it.
        let discrepancies = if ply == 0 {
            0
        } else {
            self.discrepancies[ply as usize - 1]
        };
        self.discrepancies[ply as usize] = discrepancies;

        // Null move pruning
        if !is_pv
            && excluded.is_none()
            && !in_check
            && depth >= NULL_MOVE_MIN_DEPTH
            && static_eval >= beta
            && self.can_null_move(board, ply)
            && let Some(score) = self.null_move_prune(board, depth, beta, ply)
        {
            return score;
        }

        // Singular extension: if every move except the hash move fails well below the hash
        // score, the hash move is the only good one here and is searched a ply deeper.
        // The verification reuses this ply's buffers and is stored nowhere.
        // Double extensions on the line so far (the parent's count); children read this ply's.
        let doubles = if ply == 0 {
            0
        } else {
            self.double_exts[ply as usize - 1]
        };
        let mut singular_ext = 0;
        if ply > 0
            && excluded.is_none()
            && depth >= SINGULAR_MIN_DEPTH
            && let (Some(hm), Some(entry)) = (hash_move, hash_entry)
            && entry.depth as i32 >= depth - SINGULAR_DEPTH_MARGIN
            && entry.entry_type != EntryType::UpperBound
            && !is_mate_score(entry.score)
            && (hash_first.is_some()
                || self.move_buffers[ply as usize]
                    .iter()
                    .any(|m| is_same_move(m, &hm)))
        {
            let tt_score = TranspositionTable::adjust_score_for_retrieval(entry.score, ply);
            let singular_beta = tt_score - tp!(SINGULAR_BETA_MARGIN) * depth / 16;
            let score = self.negamax(
                board,
                (depth - 1) / 2,
                singular_beta - 1,
                singular_beta,
                ply,
                Some(hm),
            );
            if self.should_stop() {
                return 0;
            }
            if score < singular_beta {
                // Only the hash move holds: extend it, by two plies when the rest are far worse.
                singular_ext = if !is_pv
                    && score < singular_beta - tp!(DOUBLE_EXT_MARGIN)
                    && doubles < MAX_DOUBLE_EXTS
                {
                    2
                } else {
                    1
                };
            } else if singular_beta >= beta {
                // Multi-cut: another move also beats beta without the hash move, so this node
                // will fail high whatever the hash move does.
                return singular_beta;
            } else if tt_score >= beta {
                // The hash move is expected to cut but is not the only good move: search it
                // a ply shallower and let the alternatives prove themselves.
                singular_ext = -1;
            }
        }
        self.double_exts[ply as usize] = doubles + u8::from(singular_ext == 2);

        // ProbCut: a reduced capture search that beats beta by a margin predicts a fail high.
        if !is_pv
            && excluded.is_none()
            && !in_check
            && depth >= PROBCUT_MIN_DEPTH
            && beta.abs() < MATE_SCORE - MAX_DEPTH as i32
            && {
                // ProbCut tries the captures, so it needs the move list.
                if !generated {
                    self.generate_moves(board, ply);
                    generated = true;
                }
                true
            }
            && let Some(score) = self.probcut(board, depth, beta, ply, static_eval, raw_eval)
        {
            return score;
        }

        // The rest of the moves are generated and ordered only once the hash move (if searched
        // first) has failed to cut. The orderer is a stack buffer (no heap allocation) holding
        // copies of the moves and killers, so the loop can use &mut tables.
        let mut orderer = MoveOrderer::empty();
        let mut ordered = false;
        let mut pending_hash = hash_first;

        // Enforce UCI `searchmoves` restriction at the root.
        // Pre-scan (instead of filtering a collected Vec): if nothing legal
        // matches, the restriction is ignored, as before. Cloned once per
        // root call so the loop holds no borrow of `self`.
        let restriction: Option<Vec<Move>> = if ply == 0 {
            self.root_moves.clone()
        } else {
            None
        };
        let restriction_active = match &restriction {
            Some(r) => self.move_buffers[ply as usize]
                .iter()
                .any(|mv| r.iter().any(|rm| is_same_move(rm, mv))),
            None => false,
        };

        let mut best_score = tb_floor;
        // The highest score a futility-pruned move could have (see the pruning below). It
        // bounds only what this node stores and learns from, never the score it returns.
        let mut pruned_bound = -INFINITY;
        let mut best_move = None;
        let mut move_count = 0;
        // Failed quiets for history updates (stack buffer, only the slots used are written).
        // Sized at MAX_MOVES so the cap can never bind (legal moves <= 218):
        // behavior is identical to the unbounded Vec.
        let mut quiets_tried: FixedList<Move, MAX_MOVES> = FixedList::new();

        // Search moves.
        loop {
            let mv = if let Some(hm) = pending_hash.take() {
                hm
            } else {
                if !ordered {
                    if !generated {
                        self.generate_moves(board, ply);
                        generated = true;
                    }
                    let killer_moves = self.killers.get_killers(ply);
                    let context = self.continuation_context(ply);
                    let [one, two] =
                        context.map(|c| c.map_or(&NO_CONTINUATION, |p| self.continuation.row(p)));
                    let pawn = self
                        .pawn_history
                        .row(self.pawn_bucket[ply as usize] as usize);
                    let rows = [one, two, pawn];
                    orderer.fill(
                        board,
                        &self.move_buffers[ply as usize],
                        hash_move,
                        killer_moves,
                        &self.history,
                        &rows,
                    );
                    ordered = true;
                }
                match orderer.next(board) {
                    Some(mv) => mv,
                    None => break,
                }
            };
            // The orderer still ranks the hash move first; it was already searched.
            if ordered && hash_first == Some(mv) {
                continue;
            }
            // Root restriction (pre-scanned above): skipped moves don't count.
            if restriction_active {
                let ok = match &restriction {
                    Some(r) => r.iter().any(|rm| is_same_move(rm, &mv)),
                    None => true,
                };
                if !ok {
                    continue;
                }
            }

            if excluded.is_some_and(|ex| is_same_move(&ex, &mv)) {
                continue;
            }

            move_count += 1;
            if ply == 0 {
                self.report_currmove(mv, move_count);
            }
            let is_capture = mv.captured.is_some();
            let is_tactical = self.is_tactical(&mv);

            // SEE pruning: a capture that loses material by more than a depth-scaled margin
            // is not worth searching in a non-PV node. The first move is always searched.
            if !is_pv
                && !in_check
                && is_capture
                && move_count > 1
                && depth <= SEE_PRUNE_MAX_DEPTH
                && best_score > -(MATE_SCORE - MAX_DEPTH as i32)
                && orderer
                    .losing_see()
                    .is_some_and(|see| see < -tp!(SEE_PRUNE_MARGIN) * depth)
            {
                continue;
            }

            // Capture gap pruning: a small capture in a non-PV node cannot make up a large
            // deficit. When the static eval plus the captured piece plus a depth-scaled margin
            // still does not reach alpha, skip the capture (promotions and checking captures are
            // kept, and so is the first move). A capture the SEE test above already skipped is
            // not looked at again.
            if !is_pv
                && !in_check
                && is_capture
                && move_count > 1
                && depth <= CAPTURE_GAP_MAX_DEPTH
                && !matches!(mv.move_type, MoveType::Promotion(_))
                && best_score > -(MATE_SCORE - MAX_DEPTH as i32)
                && mv.captured.is_some_and(|c| {
                    static_eval
                        + SEE_PIECE_VALUES[c.piece_type as usize]
                        + CAPTURE_GAP_MARGIN_BASE
                        + CAPTURE_GAP_MARGIN_PER_DEPTH * depth
                        <= alpha
                })
                && !board.gives_check(&mv)
            {
                continue;
            }

            // Futility pruning - skip quiet moves that can't raise alpha.
            // Never prune moves that give check: they are tactical even
            // though is_tactical() can't see that before the move is made.
            // `gives_check` decides that before the make, so a futility-pruned
            // move is never made at all; the same result is reused for late
            // move pruning and reductions below. It is computed only when one
            // of those rules could apply to this move.
            //
            // The margin scales with the depth the move would actually be searched at (the
            // node depth less its late move reduction), so a heavily reduced quiet move is
            // pruned on a smaller margin. At reduced depth 0 the margin is 0: prune when
            // static_eval <= alpha.
            let lmr_applies = move_count > LMR_FULL_DEPTH_MOVES
                && depth >= tp!(LMR_MIN_DEPTH)
                && !is_tactical
                && !in_check;
            // A non-PV move on a line that has strayed from the first-choice move often is a
            // worse bet than the table assumes: reduce it a little more.
            let strayed = !is_pv && discrepancies >= tp!(DISC_LMR_THRESHOLD) as u8;
            let lmr_reduction = if lmr_applies {
                self.late_move_reduction(depth, move_count, &mv, ply)
                    + i32::from(!improving)
                    + if strayed { tp!(DISC_LMR_EXTRA) } else { 0 }
            } else {
                0
            };
            let lmr_depth = (depth - lmr_reduction).max(0);
            let futility_prunable = !is_pv
                && !in_check
                && move_count > 1
                && !is_tactical
                && lmr_depth <= tp!(FUTILITY_MAX_DEPTH)
                && static_eval + self.futility_margin(lmr_depth) <= alpha;
            let lmp_prunable = !is_pv
                && !in_check
                && depth <= tp!(LMP_MAX_DEPTH)
                && !is_tactical
                && move_count > (tp!(LMP_BASE) + depth * depth) as usize
                && best_score > -(MATE_SCORE - MAX_DEPTH as i32);
            let gives_check =
                (futility_prunable || lmp_prunable || lmr_applies).then(|| board.gives_check(&mv));
            if futility_prunable && gives_check == Some(false) {
                // The pruning assumes this move scores at most `static_eval + margin`, not
                // that it scores nothing: a fail-low node's stored upper bound (and the
                // correction history it teaches) must not drop below that. The returned
                // fail-soft score keeps ignoring it, so the parent sees what it saw before.
                // The bound is <= alpha, so the node still fails low. LMP and SEE pruning
                // assume no score bound, so they fold nothing.
                pruned_bound = pruned_bound.max(static_eval + self.futility_margin(lmr_depth));
                continue;
            }

            // Late move pruning: at shallow depth the quiet moves late in the ordering
            // almost never matter, so skip them (not when in check, giving check, or
            // when every move so far has been losing to a mate).
            if lmp_prunable && gives_check == Some(false) {
                continue;
            }

            // Bring the child's TT line in while the move is made.
            self.tt_prefetch(board.likely_hash_after(mv));

            // Make the move (unchecked: it comes from this position's
            // legal set, already validated during generation).
            let nodes_before = self.stats.nodes + self.stats.qnodes;
            let undo = self.make(board, mv);
            self.played[ply as usize] = Some(PieceTo::of(&mv));

            // Late move reductions (never for moves that give check).
            let reduction = if lmr_applies && gives_check == Some(false) {
                lmr_reduction
            } else {
                0
            };

            // The position we are leaving joins the path for the children's repetition check.
            self.path.push(hash);

            // Principal variation search. The first move gets the full window. Every later
            // move is scouted with a null window (reduced when LMR applies) and only
            // re-searched if it turns out to beat alpha. Scouts are non-PV nodes, so the
            // pruning that is off in PV nodes (TT cutoffs, reverse futility, null move,
            // futility) applies to them.
            self.discrepancies[ply as usize] = next_discrepancies(discrepancies, move_count);
            let ext = if singular_ext != 0 && hash_move.is_some_and(|hm| is_same_move(&hm, &mv)) {
                singular_ext
            } else {
                0
            };
            let mut score;
            if move_count == 1 {
                score = -self.negamax(board, depth - 1 + ext, -beta, -alpha, ply + 1, None);
            } else {
                score = -self.negamax(
                    board,
                    depth - 1 - reduction,
                    -alpha - 1,
                    -alpha,
                    ply + 1,
                    None,
                );
                // A reduced scout that beat alpha is repeated at full depth, still null-window.
                if score > alpha && reduction > 0 {
                    score =
                        -self.negamax(board, depth - 1 + ext, -alpha - 1, -alpha, ply + 1, None);
                }
                // Only a move that lands strictly inside the window needs the full-window search
                // (in a non-PV node beta == alpha + 1, so this never fires there).
                if score > alpha && score < beta {
                    score = -self.negamax(board, depth - 1 + ext, -beta, -alpha, ply + 1, None);
                }
            }

            // Unmake the move.
            self.path.pop();
            self.unmake(board, mv, undo);

            // Check for time out; a root move is a boundary worth a fresh look at the clock.
            let timed_out = if ply == 0 {
                let spent = self.stats.nodes + self.stats.qnodes - nodes_before;
                self.record_root_effort(mv, spent);
                self.should_stop_now()
            } else {
                self.should_stop()
            };
            if timed_out {
                return best_score;
            }

            // Track quiet moves for history updates.
            if !is_capture && score <= alpha {
                let pushed = quiets_tried.push(mv);
                debug_assert!(pushed);
            }

            // Update best score.
            if score > best_score {
                best_score = score;
                best_move = Some(mv);

                // Update PV (triangular fixed-size table, no allocation).
                {
                    let p = ply as usize;
                    if p < PV_SIZE {
                        self.pv[p][0] = mv;
                        let mut len = 1usize;
                        if p + 1 < PV_SIZE {
                            let cl = (self.pv_len[p + 1] as usize).min(PV_SIZE - 1 - p);
                            let (lo, hi) = self.pv.split_at_mut(p + 1);
                            lo[p][1..1 + cl].copy_from_slice(&hi[0][..cl]);
                            len += cl;
                        }
                        self.pv_len[p] = len as u8;
                    }
                }

                if score > alpha {
                    self.stats.alpha_improvements += 1;
                    alpha = score;
                    if ply == 0 {
                        self.record_root_raise(mv, score);
                    }

                    // Beta cutoff.
                    if score >= beta {
                        self.stats.beta_cutoffs += 1;

                        // Update heuristics for quiet moves.
                        if !is_capture {
                            self.update_cutoff_heuristics(
                                board,
                                &mv,
                                depth,
                                ply,
                                quiets_tried.as_slice(),
                            );
                        }

                        // A quiet cutoff above the eval says the eval was too low.
                        if excluded.is_none() && !in_check && !is_tactical && score > static_eval {
                            self.correction.update(board, depth, score, raw_eval);
                        }

                        // Store in TT with adjusted mate score (not from a verification search).
                        if excluded.is_none() {
                            let stored_score =
                                TranspositionTable::adjust_score_for_storage(score, ply);
                            self.tt_store(
                                hash,
                                stored_score,
                                depth as u8,
                                EntryType::LowerBound,
                                Some(mv),
                                tt_eval,
                            );
                        }

                        return score;
                    }
                }
            }
        }

        best_score = best_score.min(tb_cap);

        // Store result in transposition table with adjusted mate score.
        let entry_type = if best_score <= original_alpha {
            EntryType::UpperBound
        } else {
            EntryType::Exact
        };

        // A root searched over a subset of its moves (`searchmoves`, MultiPV lines 2..) only
        // knows a lower bound of the position, the best of the subset: an exact score is stored
        // as that bound, and an upper bound (which says nothing of the moves left out) is
        // neither stored nor learned from.
        let entry_type = match entry_type {
            _ if !restriction_active => Some(entry_type),
            EntryType::Exact => Some(EntryType::LowerBound),
            _ => None,
        };

        if excluded.is_none()
            && let Some(entry_type) = entry_type
        {
            // An upper bound covers the futility-pruned moves too. (An exact score is above
            // the original alpha, so it is already above every pruned bound.)
            let stored_bound = if entry_type == EntryType::UpperBound {
                best_score.max(pruned_bound)
            } else {
                best_score
            };

            // Learn from a result whose bound points the right way: an exact score, or an
            // upper bound below the eval. Not when a capture was best (the eval of a position
            // with a capture pending says little about its pawn structure).
            let quiet_best = best_move.is_none_or(|m| !self.is_tactical(&m));
            let consistent = entry_type == EntryType::Exact
                || (entry_type == EntryType::UpperBound && stored_bound < static_eval);
            if !in_check && quiet_best && consistent && stored_bound > -INFINITY {
                self.correction.update(board, depth, stored_bound, raw_eval);
            }

            let stored_score = TranspositionTable::adjust_score_for_storage(stored_bound, ply);
            self.tt_store(
                hash,
                stored_score,
                depth as u8,
                entry_type,
                best_move,
                tt_eval,
            );
        }

        best_score
    }

    /// Quiescence search.
    ///
    /// Extends the search at leaf nodes by examining captures
    /// until the position is "quiet" (no hanging pieces).
    ///
    /// # Arguments
    /// * `board` - The current position
    /// * `alpha` - Lower bound
    /// * `beta` - Upper bound
    /// * `ply` - Distance from root
    ///
    /// # Returns
    /// The score after all tactical sequences resolve.
    fn quiescence(&mut self, board: &mut Board, mut alpha: i32, beta: i32, ply: u8) -> i32 {
        // Enforce node limit exactly, before counting this node.
        if self.time_manager.limit_reached() {
            return 0;
        }
        self.stats.qnodes += 1;
        self.time_manager.add_nodes(1);

        // Update selective depth.
        if ply > self.stats.seldepth {
            self.stats.seldepth = ply;
        }

        // Prevent ply overflow and limit quiescence depth.
        if ply >= MAX_DEPTH {
            return self.static_eval(board);
        }

        // Check for time limit periodically. The stop is made sticky so the parents can see it
        // with the cheap `aborted` check instead of reading the clock after every capture.
        if self.stats.qnodes & 2047 == 0 && self.should_stop() {
            self.time_manager.stop();
            return 0;
        }

        // The same position is reached by many capture orders; reuse earlier results.
        let hash = board.position_hash();
        let original_alpha = alpha;
        let tt_entry = self.tt_probe(hash, board);
        if let Some(entry) = tt_entry
            && let Some(score) = entry.get_score(alpha, beta, ply)
        {
            return score;
        }

        // Stand pat - if we're not in check, we can assume we can at least
        // achieve the static evaluation by not making any captures. In check there is no
        // stand pat and every use below is guarded, so the eval is skipped; an eval stored
        // with the TT entry is reused.
        let in_check = board.is_in_check();
        let raw_eval = if in_check {
            -INFINITY
        } else {
            tt_entry
                .and_then(|e| e.static_eval())
                .unwrap_or_else(|| self.static_eval(board))
        };
        let tt_eval = (!in_check).then_some(raw_eval);
        let stand_pat = if in_check {
            -INFINITY
        } else {
            self.corrected_eval(board, raw_eval)
        };

        if !in_check {
            if stand_pat >= beta {
                // Standing pat assumes the side to move has a move. With only king and pawns
                // it can be stalemated on a winning eval (blocked pawns, boxed-in king), and
                // the scan is cheap there. With a piece left, stalemate is too rare to pay a
                // move scan at every cutoff; the stalemate check below still catches it when
                // the eval does not cut.
                let side = board.side_to_move();
                let pieces = board.piece_bitboard(side, PieceType::Knight)
                    | board.piece_bitboard(side, PieceType::Bishop)
                    | board.piece_bitboard(side, PieceType::Rook)
                    | board.piece_bitboard(side, PieceType::Queen);
                if pieces.is_empty() {
                    if self.move_buffers.len() <= ply as usize {
                        self.move_buffers.resize_with(ply as usize + 1, Vec::new);
                    }
                    if !board.has_legal_move(&mut self.move_buffers[ply as usize]) {
                        return 0; // Stalemate
                    }
                }
                // Fail soft: keep how far the eval beats beta. The bound is stronger than
                // `beta`, so a revisit with a higher beta can still cut.
                self.tt_store_qs(hash, stand_pat, EntryType::LowerBound, tt_eval);
                return stand_pat;
            }
            if stand_pat > alpha {
                alpha = stand_pat;
            }
        }

        // Generate moves into the per-ply reusable buffer: full legal
        // moves for check evasions, otherwise only tacticals (captures
        // and promotions — exactly the set filtered before, but quiets
        // skip legality tests entirely).
        if self.move_buffers.len() <= ply as usize {
            self.move_buffers.resize_with(ply as usize + 1, Vec::new);
        }
        {
            let buf = &mut self.move_buffers[ply as usize];
            if in_check {
                board.generate_legal_moves_into(buf);
                // If in check and no moves, it's checkmate.
                if buf.is_empty() {
                    return -MATE_SCORE + ply as i32;
                }
            } else {
                board.generate_legal_tacticals_into(buf);
                // Empty tactical set: quiet position (stand pat below) or
                // stalemate (no legal moves at all). The scan exits at the
                // first legal quiet, so quiet positions stay cheap.
                if buf.is_empty() && !board.has_legal_quiet(buf) {
                    return 0; // Stalemate
                }
            }
        }

        // Order moves by MVV-LVA into a stack buffer, then iterate
        // best-first with selection sort (early cutoffs skip the tail).
        // The buffer already holds exactly the searched set (full evasions
        // in check, tacticals otherwise), so no intermediate Vec remains.
        let mut cap_list = ScoredMoves::new();
        let caps = order_captures_into(&self.move_buffers[ply as usize], &mut cap_list);
        let mut caps_done = 0;
        while caps_done < caps.len() {
            // Selection-sort next best. Rotation (not swap) preserves the
            // relative order of tied scores, exactly matching the previous
            // stable full sort.
            let mv = take_best(caps, caps_done).mv;
            caps_done += 1;
            // Delta pruning - skip captures that can't raise alpha.
            if !in_check && let Some(captured) = mv.captured {
                let captured_value = match captured.piece_type {
                    PieceType::Pawn => 100,
                    PieceType::Knight => 320,
                    PieceType::Bishop => 330,
                    PieceType::Rook => 500,
                    PieceType::Queen => 900,
                    PieceType::King => 20000,
                };

                // A capture-promotion also gains the promoted piece (minus the pawn).
                let promotion_gain = match mv.move_type {
                    MoveType::Promotion(PieceType::Queen) => 800,
                    MoveType::Promotion(PieceType::Rook) => 400,
                    MoveType::Promotion(PieceType::Bishop) => 230,
                    MoveType::Promotion(PieceType::Knight) => 220,
                    _ => 0,
                };

                // If even capturing the piece can't improve alpha, skip.
                if stand_pat + captured_value + promotion_gain + tp!(QS_DELTA_MARGIN) < alpha {
                    continue;
                }

                // Skip bad captures (SEE negative).
                if !is_good_capture(board, &mv) {
                    continue;
                }
            }

            self.tt_prefetch(board.likely_hash_after(mv));
            // Make the move (unchecked: from this position's legal set).
            let undo = self.make(board, mv);
            let score = -self.quiescence(board, -beta, -alpha, ply + 1);
            self.unmake(board, mv, undo);

            // An interrupted child returned 0, not a score: neither use nor store it.
            if self.aborted() {
                return 0;
            }

            if score >= beta {
                // Fail soft, as at stand pat: store and return the capture's own score.
                self.tt_store_qs(hash, score, EntryType::LowerBound, tt_eval);
                return score;
            }
            if score > alpha {
                alpha = score;
            }
        }

        let entry_type = if alpha > original_alpha {
            EntryType::Exact
        } else {
            EntryType::UpperBound
        };
        self.tt_store_qs(hash, alpha, entry_type, tt_eval);
        alpha
    }

    /// Null move pruning.
    ///
    /// If giving the opponent a free move still results in a position
    /// that's good for us, we can prune this branch.
    ///
    /// # Returns
    /// `Some(score)` if we can prune, `None` if we need to search.
    fn null_move_prune(
        &mut self,
        board: &mut Board,
        depth: i32,
        beta: i32,
        ply: u8,
    ) -> Option<i32> {
        // Make null move (just switch side to move). The position we leave joins the
        // path so child distances stay aligned with real plies.
        let saved_floor = self.make_null(board);
        self.played[ply as usize] = None;

        // Search with reduced depth.
        let reduction = tp!(NULL_MOVE_REDUCTION) + depth / tp!(NULL_MOVE_DEPTH_DIV);
        let score = -self.negamax(
            board,
            depth - 1 - reduction,
            -beta,
            -beta + 1,
            ply + 1,
            None,
        );

        // Unmake null move.
        self.unmake_null(board, saved_floor);

        // If null move search still beats beta, we can prune.
        if score >= beta {
            self.stats.null_cutoffs += 1;
            // Don't return mate scores from null move search.
            if is_mate_score(score) {
                return Some(beta);
            }
            return Some(score);
        }

        None
    }

    /// ProbCut: try the captures with a reduced null-window search at `beta + margin`.
    /// `static_eval` is the corrected eval the filter uses; `raw_eval`, the net's, is the one
    /// stored with the TT entry (as everywhere: the next visit corrects it).
    fn probcut(
        &mut self,
        board: &mut Board,
        depth: i32,
        beta: i32,
        ply: u8,
        static_eval: i32,
        raw_eval: i32,
    ) -> Option<i32> {
        let pc_beta = beta + tp!(PROBCUT_MARGIN);
        // A capture can only reach `pc_beta` if what it wins (by SEE) covers the gap from the
        // static eval; the others are skipped without a search (Stockfish's ProbCut filter).
        let see_threshold = pc_beta - static_eval;
        let pc_depth = depth - 1 - PROBCUT_REDUCTION;
        let hash = board.position_hash();
        // Walk this ply's move buffer by index: the searches below use deeper plies' buffers
        // only, so it stays intact, and copying each move out keeps `self` free to borrow.
        let n = self.move_buffers[ply as usize].len();
        for i in 0..n {
            let mv = self.move_buffers[ply as usize][i];
            if mv.captured.is_none() || see(board, &mv) < see_threshold {
                continue;
            }
            let undo = self.make(board, mv);
            self.played[ply as usize] = Some(PieceTo::of(&mv));
            self.path.push(hash);
            let score = -self.negamax(board, pc_depth, -pc_beta, -pc_beta + 1, ply + 1, None);
            self.path.pop();
            self.unmake(board, mv, undo);
            if self.should_stop() {
                return None;
            }
            if score >= pc_beta && !is_mate_score(score) {
                // Keep the result: a lower bound worth the depth the capture was searched to,
                // plus the ply it took, with the capture as the move to try first next time.
                self.tt_store(
                    hash,
                    TranspositionTable::adjust_score_for_storage(score, ply),
                    (pc_depth + 1) as u8,
                    EntryType::LowerBound,
                    Some(mv),
                    Some(raw_eval),
                );
                return Some(score);
            }
        }
        None
    }

    /// Generate this node's legal moves into its per-ply buffer. Returns the node's score when
    /// there are none: mated or stalemated.
    fn generate_moves(&mut self, board: &mut Board, ply: u8) -> Option<i32> {
        let buf = &mut self.move_buffers[ply as usize];
        board.generate_legal_moves_into(buf);
        if !buf.is_empty() {
            return None;
        }
        Some(if board.is_in_check() {
            -MATE_SCORE + ply as i32
        } else {
            0
        })
    }

    /// Check if null move pruning is allowed in this position.
    fn can_null_move(&self, board: &Board, _ply: u8) -> bool {
        // Don't do null move if we only have pawns (zugzwang danger).
        let side = board.side_to_move();

        // Count non-pawn, non-king pieces.
        let knights = board.piece_bitboard(side, PieceType::Knight).count_pieces();
        let bishops = board.piece_bitboard(side, PieceType::Bishop).count_pieces();
        let rooks = board.piece_bitboard(side, PieceType::Rook).count_pieces();
        let queens = board.piece_bitboard(side, PieceType::Queen).count_pieces();

        // Need at least one major/minor piece to avoid zugzwang.
        knights + bishops + rooks + queens > 0
    }

    /// Late move reduction.
    ///
    /// Reduce search depth for moves that are unlikely to be good
    /// (late in move ordering, not tactical).
    ///
    /// # Returns
    /// The reduction amount in whole plies; the caller adds the `!improving` ply.
    fn late_move_reduction(&self, depth: i32, move_count: usize, mv: &Move, ply: u8) -> i32 {
        // Table lookup with the identical formula (depth/move_count clamped
        // to the table range; legal move counts never exceed 218).
        let d = depth.clamp(0, 128) as usize;
        let m = move_count.min(255);
        // In 1/1024 ply: the table less one ply per HIST_LMR_DIV of the quiet move's history
        // (more reduction for negative history), rounded down only at the end. With no history
        // it is exactly the whole-ply table. Never below 0, never past the table's own cap.
        let fine = lmr_lookup(d, m) - self.quiet_history_score(ply, mv) * 1024 / tp!(HIST_LMR_DIV);
        (fine >> 10).clamp(0, (depth - 1).max(1))
    }

    /// The quiet move's combined history score, the one the quiet move orderer sorts by:
    /// the history table plus the continuation history of the moves one and two plies back and
    /// the pawn history of the position's pawn structure.
    fn quiet_history_score(&self, ply: u8, mv: &Move) -> i32 {
        let key = PieceTo::of(mv);
        let mut stat = self.history.get(mv.piece.color, mv);
        for prev in self.continuation_context(ply).into_iter().flatten() {
            stat += self.continuation.row(prev)[key.index()] as i32;
        }
        stat += self
            .pawn_history
            .row(self.pawn_bucket[ply as usize] as usize)[key.index()] as i32;
        stat
    }

    /// Futility pruning margin.
    ///
    /// If the static eval plus a margin can't beat alpha,
    /// we can skip searching this move.
    fn futility_margin(&self, depth: i32) -> i32 {
        tp!(FUTILITY_MARGIN_BASE) * depth
    }

    /// Check if a move is tactical (capture, promotion, check).
    fn is_tactical(&self, mv: &Move) -> bool {
        mv.captured.is_some() || matches!(mv.move_type, MoveType::Promotion(_))
    }

    /// Update heuristics after a beta cutoff.
    fn update_cutoff_heuristics(
        &mut self,
        board: &Board,
        mv: &Move,
        depth: i32,
        ply: u8,
        quiets_tried: &[Move],
    ) {
        let color = board.side_to_move();

        // Update killer moves.
        self.killers.store(ply, *mv);

        // Update history heuristic.
        self.history.update(color, mv, quiets_tried, depth);

        // And the continuation history of the moves one and two plies back.
        for prev in self.continuation_context(ply).into_iter().flatten() {
            self.continuation.update(prev, mv, quiets_tried, depth);
        }

        // And the pawn history of this pawn structure.
        let bucket = self.pawn_bucket[ply as usize] as usize;
        self.pawn_history.update(bucket, mv, quiets_tried, depth);
    }

    /// The moves one and two plies before `ply` on the searched line, where there were any.
    #[inline]
    fn continuation_context(&self, ply: u8) -> [Option<PieceTo>; 2] {
        let back = |n: u8| ply.checked_sub(n).and_then(|p| self.played[p as usize]);
        [back(1), back(2)]
    }

    /// Extract principal variation from the transposition table.
    fn extract_pv(&self, board: &mut Board, max_depth: u8) -> Vec<Move> {
        let mut pv = Vec::new();
        // Cycle guard without hashing overhead: depth-bounded linear scan
        // (max 255 entries for u8 depth; almost always < 20 in practice).
        let mut seen_hashes = [0u64; 256];
        for n_seen in 0..max_depth as usize {
            let hash = board.position_hash();

            // Prevent infinite loops from hash collisions.
            if seen_hashes[..n_seen].contains(&hash) {
                break;
            }
            seen_hashes[n_seen] = hash;

            // Get the best move from TT.
            if let Some(entry) = self.tt_probe(hash, board) {
                if let Some(mv) = entry.best_move {
                    // Verify move is legal.
                    let legal_moves = board.generate_legal_moves();
                    if legal_moves.contains(&mv) {
                        pv.push(mv);
                        board.make_move(mv);
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            } else {
                break;
            }
        }

        // Unmake all moves.
        for _ in 0..pv.len() {
            board.unmake_move();
        }

        pv
    }

    /// Make `mv` (from this position's legal set) on the searched line.
    #[inline]
    fn make(&mut self, board: &mut Board, mv: Move) -> BoardState {
        self.nnue.push(mv);
        let undo = board.do_move(mv);
        // The hash keys the TT and repetition detection: a missed update there is silent.
        debug_assert_eq!(
            board.position_hash(),
            board.hash_from_scratch(),
            "incremental Zobrist hash differs from a recompute after {mv:?}"
        );
        undo
    }

    /// Take back a move made with [`make`](Self::make).
    #[inline]
    fn unmake(&mut self, board: &mut Board, mv: Move, undo: BoardState) {
        board.undo_move(mv, undo);
        self.nnue.pop();
    }

    /// Static evaluation of `board`, the current position of the searched line, for the side
    /// to move. Material that cannot force mate is a draw whatever the net says; otherwise the
    /// net's score is scaled by how much material is left (thin endings are drawier than the
    /// net thinks). The correction history then learns on the scaled score.
    #[inline]
    fn static_eval(&mut self, board: &Board) -> i32 {
        if board.is_drawn_material() {
            return 0;
        }
        eval_scale::scale_material(board, self.nnue.evaluate(board))
    }

    /// `raw` (the static eval of `board`) with the correction history applied. Drawn material
    /// stays exactly 0.
    #[inline]
    fn corrected_eval(&self, board: &Board, raw: i32) -> i32 {
        if raw == 0 && board.is_drawn_material() {
            return 0;
        }
        self.correction.correct(board, raw)
    }

    /// Make a null move on the searched line. Repetitions below it may only match positions
    /// from the one it reaches on. Returns the previous floor for [`unmake_null`](Self::unmake_null).
    fn make_null(&mut self, board: &mut Board) -> usize {
        self.path.push(board.position_hash());
        board.make_null_move();
        std::mem::replace(&mut self.null_floor, self.path.len())
    }

    /// Take back a null move made with [`make_null`](Self::make_null).
    fn unmake_null(&mut self, board: &mut Board, saved_floor: usize) {
        self.null_floor = saved_floor;
        board.unmake_null_move();
        self.path.pop();
    }

    /// Seed the repetition path with the game history since the last irreversible move.
    fn seed_path(&mut self, board: &Board) {
        let history = board.game_history_hashes();
        let reach = (board.halfmove_clock() as usize).min(history.len());
        self.path.clear();
        self.path
            .extend_from_slice(&history[history.len() - reach..]);
        self.path_root = self.path.len();
        self.null_floor = 0;
    }

    /// Root in the tablebases: keep only the root moves with the best DTZ rank (WDL rank when a
    /// DTZ table is missing), within `searchmoves`. With DTZ the search then probes no more
    /// (the root moves already keep the result); with WDL only it probes on while winning.
    fn tb_filter_root(&mut self, board: &mut Board) {
        let Some(cfg) = self.syzygy.clone() else {
            return;
        };
        if board.all_pieces().count_pieces() > self.tb_max_pieces
            || board.castling_rights() != CastlingRights::none()
        {
            return;
        }
        let root = board.position_hash();
        let has_repeated = self
            .path
            .iter()
            .enumerate()
            .any(|(i, &h)| h == root || self.path[i + 1..].contains(&h));
        let tb = &cfg.tablebase;
        let (ranked, dtz) = match tb.rank_root_moves_dtz(board, has_repeated) {
            Some(r) => (r, true),
            None => match tb.rank_root_moves_wdl(board) {
                Some(r) => (r, false),
                None => return,
            },
        };
        self.stats.tb_hits += ranked.len() as u64;
        let in_restriction = |mv: &Move| {
            self.root_moves
                .as_ref()
                .is_none_or(|r| r.iter().any(|rm| is_same_move(rm, mv)))
        };
        let mut allowed: Vec<(Move, i32)> = ranked
            .iter()
            .copied()
            .filter(|(mv, _)| in_restriction(mv))
            .collect();
        if allowed.is_empty() {
            // `searchmoves` names no legal move: the search ignores it, so do we.
            allowed = ranked;
        }
        let Some(best) = allowed.iter().map(|&(_, r)| r).max() else {
            return;
        };
        self.root_moves = Some(
            allowed
                .into_iter()
                .filter(|&(_, r)| r == best)
                .map(|(mv, _)| mv)
                .collect(),
        );
        if dtz || best <= 0 {
            self.tb_max_pieces = 0;
        }
    }

    /// True if the current position repeats an earlier one on the path.
    ///
    /// A single repetition inside the search tree counts as a draw (the side that repeated
    /// could repeat again). A repetition of a position from the played game needs two
    /// earlier occurrences, i.e. a genuine threefold.
    fn is_repetition(&self, board: &Board, hash: u64) -> bool {
        let n = self.path.len();
        let reach = (board.halfmove_clock() as usize).min(n.saturating_sub(self.null_floor));
        let mut history_hits = 0;
        // Only positions with the same side to move can repeat: every second ply.
        let mut dist = 2;
        while dist <= reach {
            let idx = n - dist;
            if self.path[idx] == hash {
                if idx >= self.path_root {
                    return true;
                }
                history_hits += 1;
                if history_hits >= 2 {
                    return true;
                }
            }
            dist += 2;
        }
        false
    }

    /// First move of the current principal variation, if any.
    fn pv_first_move(&self) -> Option<Move> {
        if self.pv_len[0] > 0 {
            Some(self.pv[0][0])
        } else {
            None
        }
    }

    /// Check if we should stop searching. The game clock is read only every so many nodes.
    fn should_stop(&self) -> bool {
        self.time_manager.should_stop()
    }

    /// [`should_stop`](Self::should_stop) with a fresh clock read, for the boundaries of the
    /// root search.
    fn should_stop_now(&self) -> bool {
        self.time_manager.should_stop_now()
    }

    /// True once quiescence has given up: the node limit is spent, or its periodic check saw
    /// a stop (which it makes sticky). No clock read, so it is cheap enough for every capture.
    #[inline]
    fn aborted(&self) -> bool {
        self.time_manager.is_stopped() || self.time_manager.limit_reached()
    }

    /// Get the hash move from the transposition table.
    fn get_hash_move(&self, board: &Board) -> Option<Move> {
        self.tt_probe(board.position_hash(), board)
            .and_then(|e| e.best_move)
    }

    /// Resize the transposition table.
    pub fn set_hash_size(&mut self, size_mb: usize) {
        self.tt.resize(size_mb);
    }

    /// Clear the transposition table.
    pub fn clear_hash(&mut self) {
        self.tt.clear();
    }

    /// Get current search statistics.
    pub fn stats(&self) -> &SearchStats {
        &self.stats
    }
}

impl Default for SearchEngine {
    fn default() -> Self {
        Self::new()
    }
}

/// Simple search function for quick testing.
///
/// Searches to the given depth and returns the best move.
pub fn search(board: &Board, depth: u8) -> Option<Move> {
    let mut engine = SearchEngine::new();
    let result = engine.search(board, SearchLimits::depth(depth));
    result.best_move
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mate_in_one() {
        // White to move, Qa8# is mate (back rank mate).
        // Position: Queen on a1, black king on g8 boxed in by pawns on f7/g7/h7.
        let board = Board::from_fen("6k1/5ppp/8/8/8/8/8/Q3K3 w - - 0 1").unwrap();
        let mut engine = SearchEngine::new();

        let result = engine.search(&board, SearchLimits::depth(3));

        assert!(result.best_move.is_some());
        let mv = result.best_move.unwrap();
        // Qa8# is mate.
        assert_eq!(
            mv.to.file(),
            0,
            "Expected a-file, got file {}",
            mv.to.file()
        );
        assert_eq!(
            mv.to.rank(),
            7,
            "Expected 8th rank, got rank {}",
            mv.to.rank()
        );
        assert!(
            is_mate_score(result.score),
            "Expected mate score, got {}",
            result.score
        );
    }

    #[test]
    fn test_captures_free_piece() {
        // White can capture an undefended black queen.
        // Knight on e4 can reach c5 (valid knight move: -2, +1).
        let board = Board::from_fen("4k3/8/8/2q5/4N3/8/8/4K3 w - - 0 1").unwrap();
        let mut engine = SearchEngine::new();

        let result = engine.search(&board, SearchLimits::depth(2));

        assert!(result.best_move.is_some());
        let mv = result.best_move.unwrap();
        // Knight should take queen on c5.
        assert_eq!(
            mv.to.file(),
            2,
            "Expected c-file, got file {}",
            mv.to.file()
        );
        assert_eq!(
            mv.to.rank(),
            4,
            "Expected 5th rank, got rank {}",
            mv.to.rank()
        );
        assert!(mv.captured.is_some());
        assert_eq!(mv.captured.unwrap().piece_type, PieceType::Queen);
    }

    #[test]
    fn test_search_returns_move() {
        let board = Board::starting_position();
        let mut engine = SearchEngine::new();

        let result = engine.search(&board, SearchLimits::depth(3));

        assert!(result.best_move.is_some());
        assert!(result.depth >= 3);
        assert!(result.stats.nodes > 0);
    }

    /// CPU time the calling thread has used so far. Unlike the wall clock it does not run while
    /// the thread is waiting for a core, so on a busy machine it still measures only what the
    /// search itself did.
    #[cfg(target_os = "linux")]
    fn thread_cpu_time() -> std::time::Duration {
        const CLOCK_THREAD_CPUTIME_ID: i32 = 3;
        #[repr(C)]
        struct Timespec {
            secs: std::ffi::c_long,
            nanos: std::ffi::c_long,
        }
        unsafe extern "C" {
            fn clock_gettime(clock: i32, out: *mut Timespec) -> i32;
        }
        let mut now = Timespec { secs: 0, nanos: 0 };
        // SAFETY: `now` is a live, writable `struct timespec` of the C layout.
        let status = unsafe { clock_gettime(CLOCK_THREAD_CPUTIME_ID, &mut now) };
        assert_eq!(status, 0, "clock_gettime(CLOCK_THREAD_CPUTIME_ID) failed");
        std::time::Duration::new(now.secs as u64, now.nanos as u32)
    }

    /// No per-thread CPU clock in std: elsewhere this is the wall clock, which is exact on an
    /// idle machine and can only over-report on a busy one.
    #[cfg(not(target_os = "linux"))]
    fn thread_cpu_time() -> std::time::Duration {
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        START.get_or_init(std::time::Instant::now).elapsed()
    }

    #[test]
    fn a_five_millisecond_movetime_search_stops_within_a_small_overrun() {
        // The clock is read every so many nodes, not on every node: a tiny budget must still
        // end the search on time (the clock is read on every check once it is nearly spent).
        //
        // That is a statement about the work the search does, so it is measured as the CPU time
        // the searching thread used. On a loaded machine the thread can wait for a core for
        // longer than the whole budget; the wall time then says nothing about the engine (a 5 ms
        // search was measured at 115 ms), while the CPU time still shows whether the search kept
        // going after its deadline. A search that did not watch the clock would use the CPU for
        // its whole depth, many times this bound.
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r1b2rk1/2q1bppp/p2p1n2/np2p3/3NP3/1BN1BP2/PPP3PP/R2Q1RK1 w - - 0 12",
        ];
        let mut engine = SearchEngine::new();
        // Warm up lazily built tables, so their one-time cost is not counted.
        engine.search(&Board::starting_position(), SearchLimits::depth(1));
        let budget = std::time::Duration::from_millis(5);
        let overrun = std::time::Duration::from_millis(25);
        for fen in fens {
            let board = Board::from_fen(fen).unwrap();
            engine.new_game();
            let before = thread_cpu_time();
            let result = engine.search(&board, SearchLimits::movetime(5));
            let used = thread_cpu_time() - before;
            assert!(result.best_move.is_some(), "{fen}");
            assert!(
                used < budget + overrun,
                "{fen}: a 5 ms search used {used:?} of CPU"
            );
        }
    }

    #[test]
    fn test_search_depth_limit() {
        let board = Board::starting_position();
        let mut engine = SearchEngine::new();

        let result = engine.search(&board, SearchLimits::depth(2));

        assert_eq!(result.depth, 2);
    }

    #[test]
    fn test_quiescence_avoids_blunder() {
        // White has a knight that can "capture" a defended pawn.
        // Without quiescence, might look good. With qsearch, should see recapture.
        let board = Board::from_fen("4k3/8/3p4/2p5/3N4/8/8/4K3 w - - 0 1").unwrap();
        let mut engine = SearchEngine::new();

        let result = engine.search(&board, SearchLimits::depth(3));

        // Knight should NOT capture the pawn on c5 defended by d6 pawn.
        if let Some(mv) = result.best_move
            && mv.captured.is_some()
        {
            // If it's a capture, it should be a good capture.
            assert!(
                result.score >= -100,
                "Blundered piece: score = {}",
                result.score
            );
        }
    }

    #[test]
    fn test_checkmate_detection() {
        // White to move, Ra8# is mate (back rank mate).
        // Position: Black king on g8 boxed in by pawns on f7/g7/h7.
        // White rook on a1 delivers Ra8#.
        let board = Board::from_fen("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1").unwrap();
        let mut engine = SearchEngine::new();

        let result = engine.search(&board, SearchLimits::depth(2));

        // White should find Ra8#.
        assert!(result.best_move.is_some());
        let mv = result.best_move.unwrap();
        assert_eq!(
            mv.to.file(),
            0,
            "Expected a-file, got file {}",
            mv.to.file()
        ); // a-file
        assert_eq!(
            mv.to.rank(),
            7,
            "Expected 8th rank, got rank {}",
            mv.to.rank()
        ); // 8th rank (a8)
        assert!(
            is_mate_score(result.score),
            "Expected mate score, got {}",
            result.score
        );
    }

    #[test]
    fn test_stalemate_is_draw() {
        // Black is stalemated (black to move, king on a8, white king on c7, white queen on b6).
        let board = Board::from_fen("k7/2K5/1Q6/8/8/8/8/8 b - - 0 1").unwrap();
        let _engine = SearchEngine::new();

        // Black has no moves - this position is stalemate.
        let moves = board.generate_legal_moves();
        assert!(moves.is_empty());
    }

    #[test]
    fn test_new_game_clears_state() {
        let mut engine = SearchEngine::new();

        // Do a search to populate state.
        let board = Board::starting_position();
        engine.search(&board, SearchLimits::depth(2));

        // Clear state.
        engine.new_game();

        // Stats should be reset.
        assert_eq!(engine.stats.nodes, 0);
    }

    #[test]
    fn test_mate_score_helper() {
        assert!(is_mate_score(MATE_SCORE));
        assert!(is_mate_score(-MATE_SCORE));
        assert!(is_mate_score(MATE_SCORE - 10));
        assert!(!is_mate_score(500));
        assert!(!is_mate_score(-500));
    }

    #[test]
    fn test_mate_in_helper() {
        assert_eq!(mate_in(MATE_SCORE), Some(0));
        assert_eq!(mate_in(MATE_SCORE - 2), Some(1));
        assert_eq!(mate_in(MATE_SCORE - 4), Some(2));
        assert_eq!(mate_in(100), None);
    }

    #[test]
    fn discrepancy_count_grows_only_on_non_first_moves() {
        assert_eq!(next_discrepancies(0, 1), 0);
        assert_eq!(next_discrepancies(2, 1), 2);
        assert_eq!(next_discrepancies(0, 2), 1);
        assert_eq!(next_discrepancies(2, 40), 3);
        assert_eq!(next_discrepancies(u8::MAX, 5), u8::MAX);
    }

    #[test]
    fn discrepancy_stack_follows_the_line() {
        // After a finished search the root slot holds the count of the last root move tried
        // (not the first, so one discrepancy), and a ply-1 slot at most one more.
        let mut engine = SearchEngine::new();
        engine.search(&Board::starting_position(), SearchLimits::depth(4));
        assert_eq!(engine.discrepancies[0], 1);
        assert!(engine.discrepancies[1] <= 2);
    }

    #[test]
    fn test_lmr_table_matches_formula() {
        // Reference: the floating-point formula at the current LMR_BASE / LMR_DIVISOR.
        fn reference(depth: i32, move_count: usize) -> i32 {
            let ln_depth = (depth as f64).ln();
            let ln_move_count = (move_count as f64).ln();
            let divisor = params::LMR_DIVISOR as f64 / 100.0;
            let reduction =
                (ln_depth * ln_move_count / divisor + params::LMR_BASE as f64 / 100.0) as i32;
            reduction.min(depth - 1).max(1)
        }

        for depth in 0..=128i32 {
            for move_count in [0usize, 1, 2, 4, 5, 10, 32, 100, 217, 218, 255] {
                let d = depth.clamp(0, 128) as usize;
                let m = move_count.min(255);
                assert_eq!(
                    lmr_lookup(d, m) >> 10,
                    reference(depth, move_count),
                    "LMR mismatch at depth={} moves={}",
                    depth,
                    move_count
                );
            }
        }
    }

    #[test]
    fn test_quiescence_finds_quiet_promotion() {
        // White to move, no captures anywhere: the only moves quiescence may search are the
        // quiet promotions of the e7 pawn. With a full window it must search them (more than
        // the root node), and the score must be at least what promoting to a queen is worth.
        // (A score threshold alone cannot test this: a good net already rates the pawn on e7
        // almost as high as the queen.)
        let mut board = Board::from_fen("8/1k2P3/8/8/8/8/8/4K3 w - - 1 2").unwrap();
        let net = crate::nnue::Network::embedded();
        let after = Board::from_fen("4Q3/1k6/8/8/8/8/8/4K3 b - - 0 2").unwrap();
        let queened = -eval_scale::scale_material(&after, net.evaluate(&after));
        let mut engine = SearchEngine::new();
        engine.nnue.reset(&board);

        let score = engine.quiescence(&mut board, -INFINITY, INFINITY, 0);

        assert!(engine.stats.qnodes > 1, "quiescence searched no promotion");
        assert!(
            score >= queened,
            "promotion scored {score}, the queen position is worth {queened}"
        );
    }

    #[test]
    fn interrupted_quiescence_stores_no_score() {
        // White is in check, so quiescence searches the evasions. With one node left, every
        // evasion hits the node limit and returns 0 unsearched; that 0 must not become the
        // position's score in the TT.
        let mut board = Board::from_fen("k3r3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        let mut engine = SearchEngine::new();
        engine.nnue.reset(&board);
        engine.time_manager = TimeManager::new(&SearchLimits::infinite().with_nodes(1));
        engine.time_manager.start();

        engine.quiescence(&mut board, -INFINITY, INFINITY, 1);

        let entry = engine.tt_probe(board.position_hash(), &board);
        assert!(
            entry.is_none(),
            "interrupted quiescence stored {:?}",
            entry.map(|e| (e.entry_type, e.score))
        );
    }

    #[test]
    fn tt_mate_bound_cuts_only_on_the_ply_adjusted_score() {
        // Qa8# is mate in 1 here. A stored lower bound "mate in 3 from here" (99997), probed at
        // ply 6, means mate in 9 from the root (99991): it must not cut a null window at
        // [99991, 99992], and the search then finds the mate in 7 from the root (99993).
        let board = Board::from_fen("6k1/5ppp/8/8/8/8/8/Q3K3 w - - 0 1").unwrap();
        let mut engine = SearchEngine::new();
        engine.nnue.reset(&board);
        engine.time_manager = TimeManager::new(&SearchLimits::infinite());
        engine.time_manager.start();
        let stored = MATE_SCORE - 3;
        engine.tt_store(
            board.position_hash(),
            stored,
            5,
            EntryType::LowerBound,
            None,
            None,
        );

        let mut b = board.clone();
        let score = engine.negamax(&mut b, 3, MATE_SCORE - 9, MATE_SCORE - 8, 6, None);

        assert_eq!(score, MATE_SCORE - 7, "probe at ply 6 returned {score}");
    }

    #[test]
    fn test_node_limit_respected() {
        let board = Board::starting_position();
        let mut engine = SearchEngine::new();

        let result = engine.search(&board, SearchLimits::infinite().with_nodes(1000));

        let total = result.stats.total_nodes();
        assert!(
            total <= 1000,
            "Search must respect node limit, used {}",
            total
        );
    }

    #[test]
    fn node_limit_is_never_exceeded_at_any_budget() {
        // One budget can land under the limit by luck; nodes that were entered only to see the
        // limit and return must not count.
        let board = Board::starting_position();
        for limit in (3000..9000).step_by(37) {
            let mut engine = SearchEngine::new();
            let result = engine.search(&board, SearchLimits::infinite().with_nodes(limit));
            let total = result.stats.total_nodes();
            assert!(total <= limit, "go nodes {limit} searched {total}");
        }
    }

    #[test]
    fn soft_node_budget_never_starts_an_iteration_past_it() {
        use std::sync::{Arc, Mutex};
        let board = Board::starting_position();
        for soft in [500u64, 1500, 3000, 5000, 12_000] {
            // (depth, total nodes when the iteration completed) for every reported iteration.
            let seen: Arc<Mutex<Vec<(u8, u64)>>> = Arc::default();
            let sink = {
                let seen = Arc::clone(&seen);
                InfoSink::new(move |r| seen.lock().unwrap().push((r.depth, r.stats.total_nodes())))
            };
            let mut limits = SearchLimits::infinite().with_soft_nodes(soft);
            limits.info_sink = Some(sink);
            assert_eq!(limits.max_nodes, Some(soft * 4), "hard cap defaults to 4x");

            let mut engine = SearchEngine::new();
            let result = engine.search(&board, limits);

            let seen = seen.lock().unwrap();
            assert!(result.depth > 0 && result.best_move.is_some());
            // The last iteration that started is the last one that finished: nothing discarded.
            assert_eq!(
                result.stats.depth, result.depth,
                "soft {soft}: unfinished iteration"
            );
            assert_eq!(seen.last().map(|x| x.0), Some(result.depth));
            // An iteration only started below the budget: the one before it finished under it.
            for w in seen.windows(2) {
                assert!(
                    w[0].1 < soft,
                    "soft {soft}: depth {} started at {} nodes",
                    w[1].0,
                    w[0].1
                );
            }
            assert!(result.stats.total_nodes() <= soft * 4);
        }
    }

    #[test]
    fn soft_node_budget_is_deterministic() {
        let board = Board::starting_position();
        let run = || {
            let mut engine = SearchEngine::new();
            let r = engine.search(&board, SearchLimits::infinite().with_soft_nodes(3000));
            (r.depth, r.score, r.stats.total_nodes())
        };
        assert_eq!(run(), run());
    }

    /// The start position has no captures and no checks, for either side two plies deep. In a
    /// depth-2 null-window node far above the eval (too shallow for IIR, null move or ProbCut;
    /// reverse futility needs the eval above beta), the first move is searched and every later
    /// move, all quiet, is futility-pruned. The first move's reply node fails high by reverse
    /// futility and returns its fail-soft score, about the eval plus that margin: well below
    /// `static_eval + futility_margin(2)`, the most the pruning vouches each pruned move scores
    /// (the second move is not reduced). Returns the engine after the search, the node's
    /// returned score, that pruning bound and the null window's alpha.
    fn search_futility_pruned_node() -> (SearchEngine, Board, i32, i32, i32) {
        let board = Board::starting_position();
        let mut engine = SearchEngine::new();
        engine.time_manager = TimeManager::new(&SearchLimits::depth(2));
        engine.time_manager.start();
        engine.nnue.reset(&board);
        let raw = engine.static_eval(&board);
        let eval = engine.corrected_eval(&board, raw);
        let bound = eval + engine.futility_margin(2);
        let alpha = bound + 50;

        let mut b = board.clone();
        let score = engine.negamax(&mut b, 2, alpha, alpha + 1, 0, None);
        (engine, board, score, bound, alpha)
    }

    #[test]
    fn futility_pruned_quiets_fold_their_bound_into_the_stored_upper_bound() {
        let (engine, board, score, bound, alpha) = search_futility_pruned_node();

        assert!(score <= alpha, "the node must still fail low, got {score}");
        let entry = engine
            .tt_probe(board.position_hash(), &board)
            .expect("the node is stored");
        assert_eq!(entry.entry_type, EntryType::UpperBound);
        assert!(
            entry.score >= bound,
            "stored upper bound {} is below the pruning bound {bound}",
            entry.score
        );
    }

    #[test]
    fn futility_pruned_quiets_leave_the_returned_score_alone() {
        let (engine, board, score, bound, _) = search_futility_pruned_node();

        // Only the first move was searched, so the fail-soft score returned to the parent is
        // that move's score alone, as if the pruned moves did not exist: minus the reply
        // node's reverse futility score (at ply 1 it is never `improving`).
        let first = engine
            .tt_probe(board.position_hash(), &board)
            .and_then(|e| e.best_move)
            .expect("the searched move is stored");
        let mut child = board.clone();
        assert!(child.make_move(first));
        let mut fresh = SearchEngine::new();
        fresh.nnue.reset(&child);
        let child_raw = fresh.static_eval(&child);
        let child_eval = fresh.corrected_eval(&child, child_raw);
        let expected = -(child_eval - tp!(REVERSE_FUTILITY_MARGIN));

        assert_eq!(
            score, expected,
            "returned score differs from the searched move's"
        );
        assert!(
            score < bound,
            "returned {score} was raised to the pruning bound {bound}"
        );
    }

    #[test]
    fn excluded_move_is_never_searched_or_stored() {
        let board = Board::starting_position();
        let mut engine = SearchEngine::new();
        let best = engine
            .search(&board, SearchLimits::depth(5))
            .best_move
            .expect("Should find a move");

        engine.time_manager = TimeManager::new(&SearchLimits::depth(5));
        engine.time_manager.start();
        let hash = board.position_hash();
        let before = engine
            .tt_probe(hash, &board)
            .map(|e| (e.score, e.depth, e.best_move));
        let mut b = board.clone();
        engine.negamax(&mut b, 4, -INFINITY, INFINITY, 0, Some(best));
        assert!(engine.pv_len[0] > 0);
        assert!(
            !is_same_move(&engine.pv[0][0], &best),
            "excluded move was chosen"
        );
        let after = engine
            .tt_probe(hash, &board)
            .map(|e| (e.score, e.depth, e.best_move));
        assert_eq!(
            before.map(|x| (x.0, x.1)),
            after.map(|x| (x.0, x.1)),
            "TT written"
        );
    }

    #[test]
    fn test_searchmoves_restriction() {
        use crate::uci::parse_uci_move;

        let board = Board::starting_position();
        let legal = board.generate_legal_moves();
        let only_e4 = parse_uci_move("e2e4", &legal).unwrap();
        let mut engine = SearchEngine::new();

        let result = engine.search(
            &board,
            SearchLimits::depth(3).with_root_moves(vec![only_e4]),
        );
        let best = result.best_move.expect("Should find a move");

        assert_eq!(best.from, only_e4.from);
        assert_eq!(best.to, only_e4.to);
    }

    #[test]
    fn a_search_stopped_at_once_keeps_to_searchmoves() {
        // `go nodes 1 searchmoves e2e4`: no root move is finished, and the fallback move must
        // still be e2e4.
        let board = Board::starting_position();
        let e4 = find_move(&board, "e2e4");
        let result = SearchEngine::new().search(
            &board,
            SearchLimits::infinite()
                .with_nodes(1)
                .with_root_moves(vec![e4]),
        );
        assert_eq!(result.best_move, Some(e4));
    }

    #[test]
    fn an_unfinished_first_iteration_reports_no_score() {
        // With one node, depth 1 finishes no root move: it has no score (-INFINITY) and must
        // not be streamed, or the GUI reads it as a mate.
        let board = Board::starting_position();
        let scores = Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink_scores = Arc::clone(&scores);
        let sink = InfoSink::with_events(move |event| {
            if let InfoEvent::Iteration(r) = event {
                sink_scores.lock().unwrap().push(r.score);
            }
        });
        let result = SearchEngine::new().search(
            &board,
            SearchLimits::infinite().with_nodes(1).with_info_sink(sink),
        );
        let scores = scores.lock().unwrap().clone();
        assert!(
            scores.iter().all(|&s| s > -INFINITY),
            "streamed iteration scores {scores:?}"
        );
        assert!(result.score > -INFINITY && result.best_move.is_some());
    }

    #[test]
    fn a_restricted_root_stores_only_a_lower_bound() {
        // Searched over a2a3 only, the root's score is the best of that subset: a lower bound
        // of the position, not its exact score.
        let board = Board::starting_position();
        let a3 = find_move(&board, "a2a3");
        let mut engine = SearchEngine::new();
        engine.search(&board, SearchLimits::depth(6).with_root_moves(vec![a3]));
        let entry = engine.tt_probe(board.position_hash(), &board);
        assert!(
            entry.is_none_or(|e| e.entry_type == EntryType::LowerBound),
            "restricted root stored {:?}",
            entry.map(|e| (e.entry_type, e.score))
        );
    }

    #[test]
    fn multipv_one_searches_the_same_tree_and_reports_no_lines() {
        let board =
            Board::from_fen("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
                .unwrap();
        let plain = SearchEngine::with_hash_size(1).search(&board, SearchLimits::depth(7));
        let one =
            SearchEngine::with_hash_size(1).search(&board, SearchLimits::depth(7).with_multipv(1));
        assert_eq!(plain.stats.total_nodes(), one.stats.total_nodes());
        assert_eq!(plain.pv, one.pv);
        assert!(one.lines.is_empty());
    }

    #[test]
    fn multipv_lines_are_distinct_and_led_by_the_best_move() {
        // Scholar's mate threat: Qxf7# is the only mate, so it leads by far.
        let board =
            Board::from_fen("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
                .unwrap();
        let result =
            SearchEngine::with_hash_size(1).search(&board, SearchLimits::depth(5).with_multipv(4));
        assert_eq!(result.lines.len(), 4);
        assert_eq!(result.lines[0].pv, result.pv);
        assert_eq!(result.lines[0].pv.first().copied(), result.best_move);
        assert!(
            is_mate_score(result.lines[0].score),
            "{:?}",
            result.lines[0]
        );
        let firsts: Vec<Move> = result.lines.iter().map(|l| l.pv[0]).collect();
        for (i, a) in firsts.iter().enumerate() {
            assert!(
                !firsts[i + 1..].contains(a),
                "repeated root move in {firsts:?}"
            );
        }
        assert!(
            result.lines[1..]
                .windows(2)
                .all(|w| w[0].score >= w[1].score),
            "{:?}",
            result.lines
        );
        assert!(
            result.lines[1..]
                .iter()
                .all(|l| l.score < result.lines[0].score)
        );
    }

    #[test]
    fn multipv_respects_searchmoves() {
        use crate::uci::parse_uci_move;
        let board = Board::starting_position();
        let legal = board.generate_legal_moves();
        let allowed: Vec<Move> = ["e2e4", "d2d4"]
            .iter()
            .map(|m| parse_uci_move(m, &legal).unwrap())
            .collect();
        let result = SearchEngine::with_hash_size(1).search(
            &board,
            SearchLimits::depth(4)
                .with_multipv(3)
                .with_root_moves(allowed.clone()),
        );
        assert_eq!(result.lines.len(), 2, "{:?}", result.lines);
        assert!(result.lines.iter().all(|l| allowed.contains(&l.pv[0])));
    }

    #[test]
    fn test_no_queen_blunder() {
        // Simulate the interactive game scenario:
        // 1. Start from initial position
        // 2. User plays e4
        // 3. Engine searches and plays e6
        // 4. User plays d4
        // 5. Engine searches and plays... should NOT be Qg5!

        let mut board = Board::starting_position();
        board.enable_history();

        let mut engine = SearchEngine::new();

        // User plays e4
        let e4 = board
            .generate_legal_moves()
            .into_iter()
            .find(|m| {
                m.from.file() == 4 && m.from.rank() == 1 && m.to.file() == 4 && m.to.rank() == 3
            })
            .unwrap();
        board.make_move(e4);

        // Engine searches for response to e4 (this populates TT)
        let _e6_result = engine.search(&board, SearchLimits::depth(6));
        // Assume engine plays e6
        let e6 = board
            .generate_legal_moves()
            .into_iter()
            .find(|m| {
                m.from.file() == 4 && m.from.rank() == 6 && m.to.file() == 4 && m.to.rank() == 5
            })
            .unwrap();
        board.make_move(e6);

        // User plays d4
        let d4 = board
            .generate_legal_moves()
            .into_iter()
            .find(|m| {
                m.from.file() == 3 && m.from.rank() == 1 && m.to.file() == 3 && m.to.rank() == 3
            })
            .unwrap();
        board.make_move(d4);

        // Engine searches for response to d4 - this is where the bug occurs
        let result = engine.search(&board, SearchLimits::depth(10));

        let best_move = result.best_move.expect("Should find a move");

        // Check that the engine does NOT play d8g5 (Qg5)
        let from_sq = best_move.from;
        let to_sq = best_move.to;
        let is_queen_blunder = from_sq.file() == 3
            && from_sq.rank() == 7 // d8
            && to_sq.file() == 6
            && to_sq.rank() == 4; // g5

        assert!(
            !is_queen_blunder,
            "Engine blundered queen with Qg5! Score: {}, PV should not start with d8g5",
            result.score
        );

        // Print the actual move for debugging
        let from_str = format!(
            "{}{}",
            (b'a' + best_move.from.file()) as char,
            (b'1' + best_move.from.rank()) as char
        );
        let to_str = format!(
            "{}{}",
            (b'a' + best_move.to.file()) as char,
            (b'1' + best_move.to.rank()) as char
        );
        eprintln!(
            "Best move at depth 10: {}{}, score: {}",
            from_str, to_str, result.score
        );
    }

    #[test]
    fn reported_pv_is_a_legal_line_from_the_root() {
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r1bq1rk1/pp1pppbp/2n2np1/2p5/2P5/2N2NP1/PP1PPPBP/R1BQ1RK1 w - - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r2q1rk1/ppp2ppp/2np1n2/2b1p1B1/2B1P1b1/2NP1N2/PPP2PPP/R2Q1RK1 w - - 0 1",
            // Found by checking 400 real positions: the last PV move was stale at depth 8.
            "r4b1r/p1k1pppB/bqp2n2/P7/3p4/7P/1PPP1PP1/RNBQ1K1R w - - 1 14",
            "rn1k1b1r/pp2pP1p/6p1/2p1nb2/5B2/2N5/PPP2PPP/1R2KBNR b K - 3 10",
            "rnb2rk1/ppq3b1/4pppp/2ppPn1P/2BP1B2/2N5/PPPN1PP1/R2QK2R b KQ - 1 12",
        ];
        for fen in fens {
            let board = Board::from_fen(fen).unwrap();
            let r = SearchEngine::new().search(&board, SearchLimits::depth(8));
            let mut b = board.clone();
            for mv in &r.pv {
                assert!(
                    b.generate_legal_moves().contains(mv),
                    "illegal PV move {:?} in {}: pv = {:?}",
                    mv,
                    fen,
                    r.pv
                );
                assert!(b.make_move(*mv));
            }
        }
    }

    fn best(fen: &str, depth: u8) -> SearchResult {
        let board = Board::from_fen(fen).unwrap();
        SearchEngine::new().search(&board, SearchLimits::depth(depth))
    }

    #[test]
    fn dead_drawn_endings_score_zero() {
        for fen in [
            "8/8/8/4k3/8/8/8/K6B w - - 0 1",
            "8/8/8/4k3/8/8/8/KNN5 w - - 0 1",
            "4k3/8/8/8/8/8/8/KB5b w - - 0 1",
        ] {
            let r = best(fen, 6);
            assert_eq!(r.score, 0, "{} searched as {}", fen, r.score);
            assert!(
                r.best_move.is_some(),
                "a drawn position still needs a move: {}",
                fen
            );
        }
    }

    #[test]
    fn fifty_move_rule_scores_a_draw() {
        // White is a rook up but the clock is at 99: any quiet move reaches 100 and the
        // game is drawn, so only an immediate capture/pawn move keeps the win alive.
        // With nothing to capture the best achievable score collapses to a draw.
        let drawn = best("8/8/8/4k3/8/8/8/K6R w - - 99 80", 4);
        let fresh = best("8/8/8/4k3/8/8/8/K6R w - - 0 80", 4);
        assert!(
            fresh.score > 300,
            "rook up should be winning, got {}",
            fresh.score
        );
        assert!(
            drawn.score.abs() < 50,
            "clock at 99 should be ~drawn, got {}",
            drawn.score
        );
    }

    #[test]
    fn checkmate_beats_the_fifty_move_draw() {
        // Qg7# delivers mate on the 100th half-move; that is mate, not a draw.
        let r = best("7k/8/6K1/8/8/8/6Q1/8 w - - 99 80", 3);
        assert!(
            is_mate_score(r.score),
            "expected a mate score, got {}",
            r.score
        );
    }

    /// Make `moves` on `board`, pushing each position left onto the engine's path as the
    /// search does.
    fn walk(engine: &mut SearchEngine, board: &mut Board, moves: &[&str]) {
        for m in moves {
            engine.path.push(board.position_hash());
            let mv = find_move(board, m);
            assert!(board.make_move(mv), "illegal test move {m}");
        }
    }

    #[test]
    fn no_repetition_across_a_null_move() {
        // White passes; then the black king walks h8-g8-g7-h8 while the rook goes a1-b1-a1.
        // The board equals the position before the pass, but that position was never followed
        // by this line: no draw.
        // Halfmove 10: earlier reversible moves, so the scan reaches back past the pass.
        let root = Board::from_fen("7k/8/8/8/8/8/8/R3K3 w - - 10 30").unwrap();
        let mut board = root.clone();
        let mut engine = SearchEngine::new();
        engine.seed_path(&board);
        engine.make_null(&mut board);
        walk(
            &mut engine,
            &mut board,
            &["h8g8", "a1b1", "g8g7", "b1a1", "g7h8"],
        );
        assert_eq!(board.position_hash(), root.position_hash());
        assert!(
            !engine.is_repetition(&board, board.position_hash()),
            "repetition across the null move"
        );

        // A repetition after the pass still counts: back to the position the pass reached.
        let mut board = root.clone();
        let mut engine = SearchEngine::new();
        engine.seed_path(&board);
        engine.make_null(&mut board);
        let after_null = board.position_hash();
        walk(&mut engine, &mut board, &["h8g8", "a1b1", "g8h8", "b1a1"]);
        assert_eq!(board.position_hash(), after_null);
        assert!(engine.is_repetition(&board, after_null));
    }

    /// Play a list of UCI moves from the start position with history enabled.
    fn play(moves: &[&str]) -> Board {
        let mut board = Board::starting_position();
        board.enable_history();
        for m in moves {
            let mv = find_move(&board, m);
            assert!(board.make_move(mv), "illegal test move {}", m);
        }
        board
    }

    fn find_move(board: &Board, uci: &str) -> Move {
        let sq = |s: crate::Square| format!("{}{}", (b'a' + s.file()) as char, s.rank() + 1);
        board
            .generate_legal_moves()
            .into_iter()
            .find(|m| format!("{}{}", sq(m.from), sq(m.to)) == uci)
            .unwrap_or_else(|| panic!("no legal move {}", uci))
    }

    /// Would the position reached by `reply` from `root` be flagged as a repetition by an
    /// engine searching from `root`?
    fn repeats_after(root: &Board, reply: &str) -> bool {
        let mut engine = SearchEngine::new();
        engine.seed_path(root);
        engine.path.push(root.position_hash()); // the root loop pushes the position it leaves
        let mut child = root.clone();
        let mv = find_move(&child, reply);
        assert!(child.make_move(mv));
        engine.is_repetition(&child, child.position_hash())
    }

    #[test]
    fn third_occurrence_from_game_history_is_a_draw() {
        // After 1.Nf3 Nf6 2.Ng1 Ng8 3.Nf3 Nf6 4.Ng1 the start position has occurred twice
        // (plies 0 and 4). ...Ng8 would be its third occurrence.
        let root = play(&["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"]);
        assert!(repeats_after(&root, "f6g8"));
    }

    #[test]
    fn second_occurrence_from_game_history_is_not_a_draw() {
        // After 1.Nf3 Nf6 2.Ng1, ...Ng8 reaches the start position for only the second time.
        let root = play(&["g1f3", "g8f6", "f3g1"]);
        assert!(!repeats_after(&root, "f6g8"));
    }

    #[test]
    fn threefold_counts_the_position_right_after_a_double_push() {
        // 1.e4 (nobody can take on e3), then the knights dance twice: the position after
        // 1.e4 occurs at plies 1, 5 and, after ...Ng1, 9. The first occurrence followed a
        // double push, so it must hash the same as the later ones.
        let root = play(&[
            "e2e4", "g8f6", "g1f3", "f6g8", "f3g1", "g8f6", "g1f3", "f6g8",
        ]);
        assert!(repeats_after(&root, "f3g1"));
    }

    #[test]
    fn pawn_move_resets_repetition_scope() {
        // The pawn push is irreversible, so earlier positions can never recur.
        let root = play(&[
            "g1f3", "g8f6", "f3g1", "f6g8", "e2e4", "e7e5", "f1c4", "f8c5",
        ]);
        assert!(!repeats_after(&root, "c4f1"));
    }

    #[test]
    fn single_repetition_inside_the_tree_is_a_draw() {
        let mut board = Board::starting_position();
        let mut engine = SearchEngine::new();
        engine.seed_path(&board);
        // Walk 1.Nf3 Nf6 2.Ng1 Ng8 the way the search does: push the position being left.
        for m in ["g1f3", "g8f6", "f3g1"] {
            engine.path.push(board.position_hash());
            let mv = find_move(&board, m);
            assert!(board.make_move(mv));
            assert!(
                !engine.is_repetition(&board, board.position_hash()),
                "after {m}"
            );
        }
        engine.path.push(board.position_hash());
        let mv = find_move(&board, "f6g8");
        assert!(board.make_move(mv));
        assert!(engine.is_repetition(&board, board.position_hash()));
    }

    #[test]
    fn search_steers_into_a_threefold_repetition_when_losing() {
        // White (rook) is lost against a queen. The position after Rh2 has already occurred
        // twice, so Rh2 is a draw by repetition and must beat every losing alternative.
        let fen = "6k1/8/8/8/8/1q6/8/K6R w - - 0 1";
        let mut board = Board::from_fen(fen).unwrap();
        board.enable_history();
        for m in [
            "h1h2", "b3b4", "h2h1", "b4b3", "h1h2", "b3b4", "h2h1", "b4b3",
        ] {
            let mv = find_move(&board, m);
            assert!(board.make_move(mv));
        }
        // Root = initial position for the third time; Rh2 would be the third Rh2 position.
        let r = SearchEngine::new().search(&board, SearchLimits::depth(5));
        assert_eq!(r.score, 0, "should take the draw, got {}", r.score);
        let mv = r.best_move.unwrap();
        assert_eq!(
            (mv.from.file(), mv.from.rank(), mv.to.file(), mv.to.rank()),
            (7, 0, 7, 1)
        );
    }

    /// Events a search reports, recorded by a test sink.
    fn record_events(engine: &mut SearchEngine, board: &Board, depth: u8) -> Vec<String> {
        let events = Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink_events = Arc::clone(&events);
        let sink = InfoSink::with_events(move |event| {
            let text = match event {
                InfoEvent::Iteration(r) => format!("iter {}", r.depth),
                InfoEvent::Bound(r, b) => format!("bound {} {:?}", r.depth, b),
                InfoEvent::CurrMove { depth, number, .. } => format!("currmove {depth} {number}"),
            };
            sink_events.lock().unwrap().push(text);
        });
        engine.search(board, SearchLimits::depth(depth).with_info_sink(sink));
        events.lock().unwrap().clone()
    }

    #[test]
    fn a_short_search_reports_only_iterations() {
        let board = Board::starting_position();
        let mut engine = SearchEngine::new();
        let events = record_events(&mut engine, &board, 6);
        assert_eq!(
            events,
            (1..=6).map(|d| format!("iter {d}")).collect::<Vec<_>>()
        );
    }

    #[test]
    fn past_the_delay_every_root_move_is_reported_in_order() {
        let board = Board::starting_position();
        let mut engine = SearchEngine::new();
        engine.info_extras_ms = 0;
        let events = record_events(&mut engine, &board, 3);
        // Depth 1 searches every root move once: currmove 1 1 .. 1 20, then the iteration.
        let first: Vec<String> = events
            .iter()
            .take_while(|e| !e.starts_with("iter"))
            .cloned()
            .collect();
        assert_eq!(
            first,
            (1..=20)
                .map(|n| format!("currmove 1 {n}"))
                .collect::<Vec<_>>()
        );
        assert_eq!(events.iter().filter(|e| e.starts_with("iter")).count(), 3);
    }

    #[test]
    fn the_extra_lines_do_not_change_the_search() {
        let board =
            Board::from_fen("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")
                .unwrap();
        let mut quiet = SearchEngine::new();
        let a = quiet.search(&board, SearchLimits::depth(9));
        let mut chatty = SearchEngine::new();
        chatty.info_extras_ms = 0;
        let sink = InfoSink::with_events(|_| {});
        let b = chatty.search(&board, SearchLimits::depth(9).with_info_sink(sink));
        assert_eq!(
            (a.stats.nodes, a.best_move, a.score),
            (b.stats.nodes, b.best_move, b.score)
        );
    }

    #[test]
    fn history_lmr_reduces_good_quiets_less_and_bad_ones_more() {
        let board =
            Board::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").unwrap();
        let mv = find_move(&board, "g1f3");
        let depth = 12;
        let table = |m: usize| lmr_lookup(depth as usize, m) >> 10;
        let reductions = |e: &SearchEngine| -> Vec<(i32, i32)> {
            (4..60)
                .map(|m| (e.late_move_reduction(depth, m, &mv, 0), table(m)))
                .collect()
        };

        // No history: exactly the whole-ply table.
        let fresh = SearchEngine::new();
        assert_eq!(fresh.quiet_history_score(0, &mv), 0);
        assert!(reductions(&fresh).into_iter().all(|(r, t)| r == t));

        let mut good = SearchEngine::new();
        let mut bad = SearchEngine::new();
        for _ in 0..40 {
            good.history
                .update_cutoff(crate::types::Color::White, &mv, 12);
            bad.history
                .update_penalty(crate::types::Color::White, &mv, 12);
        }
        assert!(reductions(&good).into_iter().all(|(r, t)| r <= t));
        assert!(reductions(&good).into_iter().any(|(r, t)| r < t));
        assert!(
            reductions(&bad)
                .into_iter()
                .all(|(r, t)| r >= t && r < depth)
        );
        assert!(reductions(&bad).into_iter().any(|(r, t)| r > t));
    }

    #[test]
    fn probcut_stores_the_raw_eval() {
        // White wins the queen on c5, far above beta. With a correction learned for this pawn structure the
        // corrected eval differs from the net's; the TT must keep the net's (raw) eval, which
        // the next visit corrects, not the corrected one, which it would correct twice.
        let mut board = Board::from_fen("4k3/p7/8/2q5/4N3/8/P7/4K3 w - - 0 1").unwrap();
        let mut engine = SearchEngine::new();
        engine.nnue.reset(&board);
        engine.time_manager = TimeManager::new(&SearchLimits::infinite());
        engine.time_manager.start();
        let raw = engine.static_eval(&board);
        for _ in 0..64 {
            engine.correction.update(&board, 16, raw - 150, raw);
        }
        let corrected = engine.corrected_eval(&board, raw);
        assert_ne!(corrected, raw, "no correction learned");
        engine.move_buffers.resize_with(1, Vec::new);
        engine.generate_moves(&mut board, 0);

        let cut = engine.probcut(&mut board, PROBCUT_MIN_DEPTH, corrected, 0, corrected, raw);

        assert!(cut.is_some(), "winning the queen should cut");
        let entry = engine.tt_probe(board.position_hash(), &board).unwrap();
        assert_eq!(entry.static_eval(), Some(raw));
    }

    #[test]
    fn quiescence_does_not_stand_pat_in_stalemate() {
        // White is stalemated (king boxed in, every pawn blocked) on an eval far above beta.
        let mut board =
            Board::from_fen("K7/P1k5/2p1p1p1/1pPpP1P1/1P1P2P1/8/8/8 w - - 0 1").unwrap();
        assert!(board.generate_legal_moves().is_empty() && !board.is_in_check());
        let mut engine = SearchEngine::new();
        engine.nnue.reset(&board);
        engine.time_manager = TimeManager::new(&SearchLimits::infinite());
        engine.time_manager.start();
        assert!(
            engine.static_eval(&board) > 1,
            "test needs an eval above beta"
        );

        let score = engine.quiescence(&mut board, 0, 1, 1);

        assert_eq!(score, 0, "stalemate scored {score}");
    }

    #[test]
    fn fifty_move_draw_at_the_horizon() {
        // Qc1 completes the 50-move count and is not mate: a draw at depth 1 as at depth 2.
        let board = Board::from_fen("7k/8/8/8/8/8/8/1Q2K3 w - - 99 1").unwrap();
        let qc1 = find_move(&board, "b1c1");
        for depth in 1..=2 {
            let r = SearchEngine::new().search(
                &board,
                SearchLimits::depth(depth).with_root_moves(vec![qc1]),
            );
            assert_eq!(r.score, 0, "depth {depth} scored Qc1 {}", r.score);
        }
        // Mate on the 100th half-move is still mate when it lands on the horizon.
        let r = best("7k/8/6K1/8/8/8/6Q1/8 w - - 99 80", 1);
        assert!(is_mate_score(r.score), "depth 1 scored {}", r.score);
    }

    #[test]
    fn threefold_repetition_at_the_horizon() {
        // White, a queen up, shuffles; Kg8-h8 now repeats the start position a third time.
        let mut board = Board::from_fen("7k/8/8/8/8/8/8/1Q2K3 w - - 0 1").unwrap();
        board.enable_history();
        for m in ["b1c1", "h8g8", "c1b1", "g8h8", "b1c1", "h8g8", "c1b1"] {
            let mv = find_move(&board, m);
            assert!(board.make_move(mv), "illegal test move {m}");
        }
        let kh8 = find_move(&board, "g8h8");
        let r =
            SearchEngine::new().search(&board, SearchLimits::depth(1).with_root_moves(vec![kh8]));
        assert_eq!(
            r.score, 0,
            "the threefold at the horizon scored {}",
            r.score
        );
    }

    #[test]
    fn an_interrupted_iteration_plays_the_better_move_it_found() {
        // Wherever the choice changes from one depth to the next, a search stopped one node
        // before the end of the deeper iteration has already found the new move.
        let mut changes = 0;
        for fen in [
            "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB4P/R4RK1 w - - 0 1",
            "r1b1k2r/ppppnppp/2n2q2/2b5/3NP3/2P1B3/PP3PPP/RN1QKB1R w KQkq - 0 1",
        ] {
            let board = Board::from_fen(fen).unwrap();
            let search = |limits| SearchEngine::new().search(&board, limits);
            let mut shallow = search(SearchLimits::depth(1));
            for depth in 2..=9 {
                let full = search(SearchLimits::depth(depth));
                if full.best_move != shallow.best_move {
                    changes += 1;
                    let limit = full.stats.total_nodes() - 1;
                    let cut = search(SearchLimits::infinite().with_nodes(limit));
                    assert_eq!(
                        cut.depth,
                        depth - 1,
                        "{fen}: depth {depth} was not cut short"
                    );
                    assert_eq!(cut.best_move, full.best_move, "{fen}: depth {depth}");
                    assert_eq!(
                        cut.pv.first().copied(),
                        cut.best_move,
                        "{fen}: line of depth {depth}"
                    );
                }
                shallow = full;
            }
        }
        assert!(
            changes > 0,
            "no position changed its choice, so nothing was tested"
        );
    }
}
