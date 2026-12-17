//! Lazy SMP parallel search.
//!
//! N worker threads each run the existing iterative-deepening search on
//! the same position at staggered starting depths, sharing one
//! lock-free transposition table ([`SharedTT`]) and one stop signal.
//! Workers hold no shared mutable state besides the TT: each owns its
//! killers, history, PV tables, and move buffers.
//!
//! Threading model: threads are spawned per search and joined before
//! returning, so no worker outlives its search and no threads leak
//! across games. A single-threaded call behaves exactly like
//! [`SearchEngine::search`](super::SearchEngine::search) on a private
//! table (the UCI handler keeps using that path for `Threads 1`).
//!
//! Early stop and node budgets: when worker 0 returns for any reason
//! (depth, soft/hard time, nodes, mate) it raises a helper-only stop
//! flag created fresh for this call, so helpers stop promptly instead
//! of running to their own limits while the coordinator joins them.
//! The caller's own stop signal (UCI `stop`) is never set here, so
//! nothing leaks into the next search. With a node limit, all workers
//! instead share one atomic counter (flushed in batches, see
//! `SHARED_NODE_BATCH`) and `go nodes N` bounds their total.

use super::{SearchEngine, SearchLimits, SearchResult, SharedTT};
use crate::Board;

use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU64, Ordering},
};

/// Maximum worker threads (matches the UCI `Threads` option ceiling).
pub const MAX_THREADS: usize = 256;

/// Stack size for search worker threads (matches the UCI search thread).
const WORKER_STACK_SIZE: usize = 8 * 1024 * 1024;

/// Run a Lazy SMP parallel search.
///
/// # Arguments
/// * `board` - The position to search.
/// * `limits` - Search limits. The stop signal inside is shared by all
///   workers, so `stop`/timeout wakes every thread promptly.
/// * `num_threads` - Worker count (clamped to `1..=MAX_THREADS`).
/// * `shared` - Table shared by all workers. Its age is bumped exactly
///   once here, keeping replacement equivalent to a single-threaded
///   search.
/// * `main_engine` - Recycled as worker 0 so its history/killers persist
///   across moves; returned afterwards. Helper engines are fresh per
///   search and dropped (their heuristics are ordering-only hints).
///
/// # Returns
/// The recycled main engine plus the combined result: best move/score/PV
/// from the deepest completed worker, with node statistics summed across
/// all workers.
pub fn parallel_search(
    board: &Board,
    limits: SearchLimits,
    num_threads: usize,
    shared: &Arc<SharedTT>,
    main_engine: SearchEngine,
) -> (SearchEngine, SearchResult) {
    let num_threads = num_threads.clamp(1, MAX_THREADS);

    // Single worker: no threads, same staggered start as worker 0.
    if num_threads == 1 {
        let mut engine = main_engine;
        engine.set_shared_tt(Some(Arc::clone(shared)));
        shared.new_search();
        let result = engine.search_worker(board, limits, 1);
        engine.set_shared_tt(None);
        return (engine, result);
    }

    shared.new_search();

    // Helper-only early-stop flag, fresh for this search: worker 0 sets
    // it on return and only helpers observe it. The UCI stop signal in
    // `limits` is a different flag and is never set here, so the next
    // search (which builds a new flag anyway) is unaffected.
    let helper_stop = Arc::new(AtomicBool::new(false));
    // Shared node budget, only when the caller set a node limit: every
    // worker (including worker 0) flushes its nodes here in batches, so
    // the limit bounds the total across workers.
    let shared_nodes: Option<Arc<AtomicU64>> = limits
        .max_nodes
        .is_some()
        .then(|| Arc::new(AtomicU64::new(0)));

    let mut main_engine = Some(main_engine);
    let mut handles = Vec::with_capacity(num_threads);
    for thread_id in 0..num_threads {
        let board = board.clone();
        let mut limits = limits.clone();
        // Only worker 0 reports iterations; helpers search at staggered depths and would
        // interleave misleading lines.
        if thread_id != 0 {
            limits.info_sink = None;
            limits.smp_stop_signal = Some(Arc::clone(&helper_stop));
        }
        if let Some(counter) = &shared_nodes {
            limits.shared_nodes = Some(Arc::clone(counter));
        }
        let shared = Arc::clone(shared);
        // Stagger starting depths for diversity (worker i starts at
        // depth 1+i, clamped to the depth cap inside the engine).
        let start_depth = (1 + thread_id).min(u8::MAX as usize) as u8;

        if thread_id == 0 {
            let helper_stop = Arc::clone(&helper_stop);
            let mut engine = main_engine.take().unwrap_or_default();
            handles.push(
                std::thread::Builder::new()
                    .name("lemonate-smp-0".to_string())
                    .stack_size(WORKER_STACK_SIZE)
                    .spawn(move || {
                        engine.set_shared_tt(Some(shared));
                        let result = engine.search_worker(&board, limits, start_depth);
                        // Worker 0 is done (depth/time/nodes/mate): wake the
                        // helpers now, before the coordinator even joins us.
                        helper_stop.store(true, Ordering::Relaxed);
                        engine.set_shared_tt(None);
                        (0usize, engine, result)
                    })
                    .expect("failed to spawn SMP worker"),
            );
        } else {
            handles.push(
                std::thread::Builder::new()
                    .name(format!("lemonate-smp-{thread_id}"))
                    .stack_size(WORKER_STACK_SIZE)
                    .spawn(move || {
                        // Helpers use a minimal private table; all TT
                        // traffic goes to the shared table.
                        let mut engine = SearchEngine::with_hash_size(1);
                        engine.set_shared_tt(Some(shared));
                        let result = engine.search_worker(&board, limits, start_depth);
                        (thread_id, engine, result)
                    })
                    .expect("failed to spawn SMP worker"),
            );
        }
    }

    // Collect. Thread 0's engine is recycled; helpers are dropped.
    // A panicking worker simply contributes nothing.
    let mut main_engine: Option<SearchEngine> = None;
    let mut collected: Vec<(usize, SearchResult)> = Vec::with_capacity(num_threads);
    for (index, handle) in handles.into_iter().enumerate() {
        let joined = handle.join();
        // Handles are in spawn order, so worker 0 joined first: raise the
        // helper stop before joining helpers (covers a panicking worker 0;
        // normally worker 0 already set it before returning).
        if index == 0 {
            helper_stop.store(true, Ordering::Relaxed);
        }
        if let Ok((id, engine, result)) = joined {
            if id == 0 {
                main_engine = Some(engine);
            }
            // Helper engines are dropped here with `engine`.
            collected.push((id, result));
        }
    }

    let main_engine = main_engine.unwrap_or_default();

    if collected.is_empty() {
        return (main_engine, SearchResult::default());
    }

    // Deepest completed iteration wins; ties go to the lowest thread
    // index (worker 0) for determinism.
    collected.sort_by(|a, b| b.1.depth.cmp(&a.1.depth).then(a.0.cmp(&b.0)));
    let winner = &collected[0].1;

    let mut combined = SearchResult {
        best_move: winner.best_move,
        score: winner.score,
        depth: winner.depth,
        pv: winner.pv.clone(),
        stats: winner.stats.clone(),
        lines: winner.lines.clone(),
    };
    // Aggregate node statistics across workers; seldepth is the max.
    for (_, r) in collected.iter().skip(1) {
        combined.stats.nodes += r.stats.nodes;
        combined.stats.qnodes += r.stats.qnodes;
        combined.stats.tt_hits += r.stats.tt_hits;
        combined.stats.tt_cutoffs += r.stats.tt_cutoffs;
        combined.stats.null_cutoffs += r.stats.null_cutoffs;
        combined.stats.beta_cutoffs += r.stats.beta_cutoffs;
        combined.stats.alpha_improvements += r.stats.alpha_improvements;
        combined.stats.seldepth = combined.stats.seldepth.max(r.stats.seldepth);
    }

    (main_engine, combined)
}

#[cfg(test)]
mod tests {
    use super::super::SHARED_NODE_BATCH;
    use super::*;

    const PARITY_FENS: [&str; 3] = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
        "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    ];

    /// libtest threads default to a small stack while production runs
    /// searches on 8 MB threads (see the UCI handler), so run search
    /// workloads the same way here.
    fn on_search_stack<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
        std::thread::Builder::new()
            .name("lemonate-test-search".to_string())
            .stack_size(16 * 1024 * 1024)
            .spawn(f)
            .expect("failed to spawn test search thread")
            .join()
            .expect("test search thread panicked")
    }

    #[test]
    fn test_two_threads_terminates_with_legal_move() {
        let result = on_search_stack(move || {
            let board = Board::starting_position();
            let shared = Arc::new(SharedTT::new(1));
            let (_engine, result) = parallel_search(
                &board,
                SearchLimits::depth(4),
                2,
                &shared,
                SearchEngine::new(),
            );
            result
        });

        let best = result.best_move.expect("should find a move");
        let legal = Board::starting_position().generate_legal_moves();
        assert!(
            legal.contains(&best),
            "best move must be legal, got {:?}",
            best
        );
        assert_eq!(result.depth, 4);
        assert!(result.stats.nodes > 0);
    }

    #[test]
    fn test_single_thread_parity_with_direct_search() {
        // Threads == 1 through the SMP entry point must match the plain
        // single-threaded path exactly: nodes, qnodes, score, best move.
        for fen in PARITY_FENS {
            for depth in [5u8, 6, 7] {
                let expected = on_search_stack(move || {
                    let board = Board::from_fen(fen).unwrap();
                    let mut direct = SearchEngine::new();
                    direct.search(&board, SearchLimits::depth(depth))
                });

                let actual = on_search_stack(move || {
                    let board = Board::from_fen(fen).unwrap();
                    let shared = Arc::new(SharedTT::new(64));
                    let (_, result) = parallel_search(
                        &board,
                        SearchLimits::depth(depth),
                        1,
                        &shared,
                        SearchEngine::new(),
                    );
                    result
                });

                assert_eq!(actual.depth, expected.depth, "depth {depth} {fen}");
                assert_eq!(
                    actual.stats.nodes, expected.stats.nodes,
                    "nodes {depth} {fen}"
                );
                assert_eq!(
                    actual.stats.qnodes, expected.stats.qnodes,
                    "qnodes {depth} {fen}"
                );
                assert_eq!(actual.score, expected.score, "score {depth} {fen}");
                assert_eq!(actual.best_move, expected.best_move, "move {depth} {fen}");
            }
        }
    }

    #[test]
    fn test_shared_table_single_worker_matches_private() {
        // One worker on the shared table follows the same probe/store
        // sequence as the private table, so counts must match exactly.
        for fen in PARITY_FENS {
            for depth in [5u8, 6] {
                let expected = on_search_stack(move || {
                    let board = Board::from_fen(fen).unwrap();
                    let mut direct = SearchEngine::new();
                    direct.search(&board, SearchLimits::depth(depth))
                });

                let actual = on_search_stack(move || {
                    let board = Board::from_fen(fen).unwrap();
                    let shared = Arc::new(SharedTT::new(64));
                    let mut worker = SearchEngine::new();
                    worker.set_shared_tt(Some(Arc::clone(&shared)));
                    worker.search(&board, SearchLimits::depth(depth))
                });

                assert_eq!(
                    actual.stats.nodes, expected.stats.nodes,
                    "nodes {depth} {fen}"
                );
                assert_eq!(
                    actual.stats.qnodes, expected.stats.qnodes,
                    "qnodes {depth} {fen}"
                );
                assert_eq!(actual.score, expected.score, "score {depth} {fen}");
                assert_eq!(actual.best_move, expected.best_move, "move {depth} {fen}");
            }
        }
    }

    #[test]
    fn test_four_threads_node_limit_bounds_the_total() {
        // `go nodes N` at Threads=4 bounds the summed nodes across
        // workers (within one flushed batch per worker), not N per worker.
        // N is a multiple of the batch so the crossing flush lands on N.
        let limit = 20 * SHARED_NODE_BATCH;
        let result = on_search_stack(move || {
            let board = Board::starting_position();
            let shared = Arc::new(SharedTT::new(1));
            let stop = Arc::new(AtomicBool::new(false));
            let limits = SearchLimits::infinite()
                .with_nodes(limit)
                .with_stop_signal(Arc::clone(&stop));
            let (engine, result) = parallel_search(&board, limits, 4, &shared, SearchEngine::new());
            // The early-stop wiring must not set the caller's (UCI) flag:
            // a following search has to work normally.
            assert!(!stop.load(Ordering::Relaxed), "UCI stop flag leaked");
            // And a second search on the recycled engine still answers.
            let (_, second) = parallel_search(
                &board,
                SearchLimits::infinite().with_nodes(limit),
                4,
                &shared,
                engine,
            );
            assert!(second.best_move.is_some(), "second search found no move");
            let second_total = second.stats.total_nodes();
            assert!(
                second_total <= limit + 4 * SHARED_NODE_BATCH,
                "second search total {second_total} over limit {limit}"
            );
            result
        });

        let total = result.stats.total_nodes();
        assert!(result.best_move.is_some(), "should find a move");
        assert!(
            total >= limit,
            "total {total} below the flushed limit {limit}"
        );
        assert!(
            total <= limit + 4 * SHARED_NODE_BATCH,
            "total {total} exceeds limit {limit} + threads*batch"
        );
    }

    #[test]
    fn test_four_threads_returns_promptly_after_worker_zero() {
        // End to end with a fixed depth cap: four workers finish, the answer is a legal move at
        // the cap, and no worker runs away. Nothing here reads a clock: how many nodes the
        // helpers search depends on how the machine schedules the four threads (on a busy one
        // worker 0 can wait for a core while the helpers run), so a tight bound on the node
        // total, or on the wall time, only measures the load. Each worker is capped at the same
        // depth, so the bound is a multiple of the thread count: it fails for a helper that
        // ignores the cap, not for a late worker 0. That helpers actually stop when worker 0
        // finishes is pinned deterministically by the two `helper_*` tests below.
        let (single_nodes, parallel_nodes, par_depth, legal) = on_search_stack(move || {
            let board = Board::starting_position();
            let mut direct = SearchEngine::new();
            let single = direct.search(&board, SearchLimits::depth(14));

            let shared = Arc::new(SharedTT::new(1));
            let (_, par) = parallel_search(
                &board,
                SearchLimits::depth(14),
                4,
                &shared,
                SearchEngine::new(),
            );
            let legal = par
                .best_move
                .is_some_and(|mv| board.generate_legal_moves().contains(&mv));
            (
                single.stats.total_nodes(),
                par.stats.total_nodes(),
                par.depth,
                legal,
            )
        });

        assert_eq!(par_depth, 14);
        assert!(legal, "best move must be legal");
        // The shared table makes a helper cheaper or dearer than a lone search by a small factor
        // (0.95x to 2.8x the single-threaded nodes were measured for all four workers together);
        // three times the per-worker cost for each of the four is far outside that.
        let workers = 4;
        assert!(
            parallel_nodes <= workers * 3 * single_nodes,
            "parallel total {parallel_nodes} wildly above single-threaded {single_nodes}"
        );
    }

    #[test]
    fn helper_started_after_the_early_stop_flag_searches_no_node() {
        // Worker 0 raises the flag when it returns; a helper that only now starts an iteration
        // must see it at once and answer with a legal move without searching.
        let (nodes, legal) = on_search_stack(move || {
            let board = Board::starting_position();
            let flag = Arc::new(AtomicBool::new(true));
            let limits = SearchLimits::depth(14).with_smp_stop_signal(flag);
            let mut helper = SearchEngine::with_hash_size(1);
            let result = helper.search_worker(&board, limits, 2);
            let legal = result
                .best_move
                .is_some_and(|mv| board.generate_legal_moves().contains(&mv));
            (result.stats.total_nodes(), legal)
        });

        assert_eq!(nodes, 0, "a stopped helper searched {nodes} nodes");
        assert!(legal, "a stopped helper still answers with a legal move");
    }

    #[test]
    fn helper_cuts_its_first_iteration_short_when_the_early_stop_flag_is_up() {
        // Depth 1 is the one iteration that always starts. With the flag up it must end after
        // the first root move instead of going through all twenty, and nothing deeper starts.
        let (stopped, full) = on_search_stack(move || {
            let board = Board::starting_position();
            let flag = Arc::new(AtomicBool::new(true));
            let limits = SearchLimits::depth(14).with_smp_stop_signal(flag);
            let mut helper = SearchEngine::with_hash_size(1);
            let stopped = helper.search_worker(&board, limits, 1);

            let mut lone = SearchEngine::with_hash_size(1);
            let full = lone.search_worker(&board, SearchLimits::depth(1), 1);
            (stopped, full)
        });

        assert_eq!(stopped.depth, 1, "no iteration after the first may start");
        assert!(stopped.best_move.is_some());
        assert!(
            stopped.stats.total_nodes() * 5 < full.stats.total_nodes(),
            "stopped after {} nodes, a whole depth-1 search takes {}",
            stopped.stats.total_nodes(),
            full.stats.total_nodes()
        );
    }

    #[test]
    fn test_four_threads_fixed_depth_completes() {
        let result = on_search_stack(move || {
            let board = Board::from_fen(PARITY_FENS[1]).unwrap();
            let shared = Arc::new(SharedTT::new(1));
            let (_, result) = parallel_search(
                &board,
                SearchLimits::depth(5),
                4,
                &shared,
                SearchEngine::new(),
            );
            result
        });

        assert_eq!(result.depth, 5);
        let best = result.best_move.expect("should find a move");
        let board = Board::from_fen(PARITY_FENS[1]).unwrap();
        assert!(board.generate_legal_moves().contains(&best));
    }
}
