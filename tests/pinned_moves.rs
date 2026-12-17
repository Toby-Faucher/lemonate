//! Moves of pinned pieces are tested with a line test (stay on the line through the king and
//! the piece) instead of by making them, and the pins are found by ray once per node. The
//! move lists must stay exactly those of the clone-based reference, in the same order, in
//! every position of a small tree; so must the tactical list and the single-move test.

use lemonate::{Board, Move};

/// Compare the search's generators with the reference at every node to `depth`; `nodes`
/// counts the nodes walked, so a test can check it exercised something.
fn walk(board: &mut Board, depth: u8, nodes: &mut u64, scratch: &mut Vec<Move>) {
    let reference = board.generate_legal_moves();
    let mut fast: Vec<Move> = Vec::new();
    board.generate_legal_moves_into(&mut fast);
    assert_eq!(fast, reference, "{board:?}");

    let mut tacticals: Vec<Move> = Vec::new();
    board.generate_legal_tacticals_into(&mut tacticals);
    let wanted: Vec<Move> = reference
        .iter()
        .copied()
        .filter(|m| m.is_tactical())
        .collect();
    let mut got = tacticals.clone();
    // Same moves, whatever the order the two generators emit them in.
    let key = |m: &Move| format!("{m:?}");
    got.sort_by_key(key);
    let mut wanted_sorted = wanted.clone();
    wanted_sorted.sort_by_key(key);
    assert_eq!(got, wanted_sorted, "tacticals in {board:?}");

    for mv in &fast {
        assert!(
            board.is_legal_generated(*mv, scratch),
            "{mv:?} in {board:?}"
        );
    }
    *nodes += 1;
    if depth == 0 {
        return;
    }
    for mv in fast {
        let undo = board.do_move(mv);
        walk(board, depth - 1, nodes, scratch);
        board.undo_move(mv, undo);
    }
}

#[test]
fn pinned_piece_moves_match_the_reference() {
    let fens = [
        // A bishop, a knight, a rook, a queen and a pawn each pinned along a file, rank or
        // diagonal, with the pinner capturable or not.
        "4k3/8/8/8/1b6/8/3N4/4K3 w - - 0 1",
        "4k3/4r3/8/8/8/4B3/8/4K3 w - - 0 1",
        "4k3/8/8/8/8/2q5/3P4/4K3 w - - 0 1",
        "4k3/8/8/2b5/8/8/3B4/4K3 w - - 0 1",
        "6k1/8/8/8/8/8/4Q3/r3K2R w K - 0 1",
        "4k3/4q3/8/8/8/4R3/8/4K3 w - - 0 1",
        "4k3/8/b7/8/8/8/3Q4/4K3 w - - 0 1",
        "4k3/8/8/8/8/1q6/2P5/3K4 w - - 0 1",
        "4k3/8/8/8/8/8/1p1P4/r2K4 w - - 0 1",
        // A pinned pawn pushing along its pin file, capturing the pinner, promoting on it.
        "4r1k1/8/8/8/8/8/4P3/4K3 w - - 0 1",
        "1r4k1/P7/8/8/8/8/8/1K6 w - - 0 1",
        "3r2k1/2P5/8/8/8/8/8/3K4 w - - 0 1",
        "k7/1P6/8/8/8/8/8/R3K3 b - - 0 1",
        "6k1/8/8/8/8/8/5p2/b2K4 b - - 0 1",
        // Two sliders, only one blocker: nothing is pinned; two blockers: still nothing.
        "4k3/8/8/8/4r3/8/4N3/4K3 w - - 0 1",
        "4k3/4r3/8/8/8/4N3/4B3/4K3 w - - 0 1",
        // Pins and en passant on the same rank and diagonal.
        "8/8/8/KPp4r/8/8/8/7k w - c6 0 1",
        "8/8/8/8/k2pP2R/8/8/4K3 b - e3 0 1",
        "4k3/8/8/2pP4/8/8/8/b3K3 w - c6 0 1",
        "4k3/8/8/1pP5/8/8/8/K6b w - b6 0 1",
        // In check with a pinned piece as well, and a pinned piece that could capture the checker.
        "4k3/8/8/8/1b6/5n2/3N4/4K3 w - - 0 1",
        "4k3/8/8/b7/8/8/3B1n2/4K3 w - - 0 1",
        "rnbqkbnr/pppp1ppp/8/4p3/7P/8/PPPPPPP1/RNBQKBNR w KQkq - 0 1",
        // Busy middlegames and the perft staples.
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "r2q1rk1/ppp2ppp/2np1n2/2b1p1B1/2B1P1b1/2NP1N2/PPP2PPP/R2Q1RK1 b - - 0 8",
        "2r3k1/5ppp/8/8/8/8/1B3PPP/2R3K1 w - - 0 1",
        "3rr1k1/5ppp/8/8/8/2B5/5PPP/3RR1K1 w - - 0 1",
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
    ];
    let mut nodes = 0;
    let mut scratch = Vec::new();
    for fen in fens {
        let mut board = Board::from_fen(fen).unwrap_or_else(|e| panic!("{fen}: {e:?}"));
        walk(&mut board, 3, &mut nodes, &mut scratch);
    }
    assert!(nodes > 100_000, "only {nodes} nodes tested");
}
