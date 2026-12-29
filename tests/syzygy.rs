//! Syzygy probing against the five 3-piece tables in `tests/data/syzygy` (about 30 KB; see
//! the README there). `tests/syzygy_check.py` checks the full 3-4-5 piece set against
//! python-chess on thousands of random positions.

use std::sync::Arc;

use lemonate::board::Board;
use lemonate::search::{SearchEngine, SearchLimits};
use lemonate::syzygy::{SyzygyConfig, Tablebase};

fn tables() -> Tablebase {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/syzygy");
    let tb = Tablebase::open(dir);
    assert_eq!(tb.wdl_count(), 5, "test tables missing from {dir}");
    tb
}

fn probe(tb: &Tablebase, fen: &str) -> (Option<i32>, Option<i32>) {
    let mut board = Board::from_fen(fen).unwrap();
    (tb.probe_wdl(&mut board), tb.probe_dtz(&mut board))
}

fn config(tb: Tablebase) -> SyzygyConfig {
    SyzygyConfig {
        tablebase: Arc::new(tb),
        probe_limit: 7,
    }
}

#[test]
fn the_test_tables_load() {
    let tb = tables();
    assert_eq!(tb.dtz_count(), 5);
    assert_eq!(tb.max_pieces(), 3);
}

// Expected values are python-chess 2.0.0's `chess.syzygy` on the same files.
#[test]
fn known_positions_match_python_chess() {
    let tb = tables();
    let cases = [
        // KQvK, either side to move.
        ("8/8/8/8/8/2k5/8/K6Q w - - 0 1", (2, 11)),
        ("8/8/8/8/8/2k5/8/K6Q b - - 0 1", (-2, -16)),
        // KPvK: the pawn walks in.
        ("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", (2, 9)),
        // KvK and a bare draw table.
        ("8/8/8/8/8/2k5/8/K7 w - - 0 1", (0, 0)),
        ("8/8/8/8/8/2k5/8/K5N1 b - - 0 1", (0, 0)),
        // Checkmated: a loss with DTZ -1.
        ("k7/1Q6/1K6/8/8/8/8/8 b - - 0 1", (-2, -1)),
    ];
    for (fen, (wdl, dtz)) in cases {
        assert_eq!(probe(&tb, fen), (Some(wdl), Some(dtz)), "{fen}");
    }
}

#[test]
fn castling_rights_or_too_many_pieces_are_not_probed() {
    let tb = tables();
    assert_eq!(probe(&tb, "4k3/8/8/8/8/8/8/R3K3 w Q - 0 1"), (None, None));
    // Four pieces: no table loaded for them.
    assert_eq!(probe(&tb, "4k3/8/8/8/8/8/P7/R3K3 w - - 0 1"), (None, None));
}

/// The rook on d2 is attacked: with tables, a one-ply search keeps only the moves that win
/// within the 50-move rule.
#[test]
#[cfg_attr(
    any(
        feature = "hidden-512",
        feature = "hidden-640",
        feature = "hidden-1024"
    ),
    ignore = "needs the shipped 768-wide net"
)]
fn the_root_keeps_only_winning_moves() {
    let cfg = config(tables());
    let board = Board::from_fen("8/8/8/8/8/2k5/3R4/K7 w - - 0 1").unwrap();
    let result =
        SearchEngine::new().search(&board, SearchLimits::depth(1).with_syzygy(cfg.clone()));
    let mv = result.best_move.expect("a move");
    let mut after = board.clone();
    assert!(after.make_move(mv));
    assert_eq!(
        cfg.tablebase.probe_wdl(&mut after),
        Some(-2),
        "{mv:?} gives the win away"
    );
    assert!(result.stats.tb_hits > 0);
}

#[test]
#[cfg_attr(
    any(
        feature = "hidden-512",
        feature = "hidden-640",
        feature = "hidden-1024"
    ),
    ignore = "needs the shipped 768-wide net"
)]
fn the_search_probes_only_with_tables_set() {
    // Four pieces at the root, so the root is not in the tables; taking the rook leads in.
    let board = Board::from_fen("8/8/4k3/8/8/4K3/8/r3R3 w - - 0 1").unwrap();
    let plain = SearchEngine::new().search(&board, SearchLimits::depth(6));
    assert_eq!(plain.stats.tb_hits, 0);
    let probed =
        SearchEngine::new().search(&board, SearchLimits::depth(6).with_syzygy(config(tables())));
    assert!(
        probed.stats.tb_hits > 0,
        "no probes in a search full of trades"
    );
    assert!(
        probed.score > 90_000,
        "taking the rook is a tablebase win, got {}",
        probed.score
    );
}
