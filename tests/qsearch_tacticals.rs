//! Quiescence asks for captures and promotions only, which the generator now produces without
//! generating the quiet moves. The tactical list must stay exactly the tactical subset of the
//! full legal list (same moves, same order), and the stalemate probe must agree with it, at
//! every node of a small tree.

use lemonate::Board;

/// Compare at every node to `depth`; `tacticals_seen` counts the tactical moves, so a test can
/// check it exercised something.
fn walk(board: &mut Board, depth: u8, tacticals_seen: &mut u64) {
    let full = board.generate_legal_moves();
    let want: Vec<_> = full.iter().copied().filter(|m| m.is_tactical()).collect();

    let mut got = Vec::new();
    board.generate_legal_tacticals_into(&mut got);
    assert_eq!(got, want, "tacticals in {board:?}");

    let pseudo_want: Vec<_> = board
        .generate_pseudo_legal_moves()
        .into_iter()
        .filter(|m| m.is_tactical())
        .collect();
    let mut pseudo = Vec::new();
    board.generate_pseudo_legal_tacticals_into(&mut pseudo);
    assert_eq!(pseudo, pseudo_want, "pseudo-legal tacticals in {board:?}");

    let mut scratch = Vec::new();
    assert_eq!(
        board.has_legal_quiet(&mut scratch),
        full.iter().any(|m| !m.is_tactical()),
        "quiet probe in {board:?}"
    );

    *tacticals_seen += want.len() as u64;
    if depth == 0 {
        return;
    }
    for mv in full {
        let undo = board.do_move(mv);
        walk(board, depth - 1, tacticals_seen);
        board.undo_move(mv, undo);
    }
}

#[test]
fn tacticals_and_quiet_probe_match_the_full_list() {
    let fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        // Promotions, with and without capturing, for both colours.
        "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
        "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N w - - 0 1",
        "2k5/3rP3/8/8/8/8/8/4K3 w - - 0 1",
        // En passant: legal, exposing the king on a rank, available to two pawns.
        "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 1",
        "4k3/8/8/q1pP1K2/8/8/8/8 w - c6 0 1",
        "8/8/8/8/k2Pp2Q/8/8/3K4 b - d3 0 1",
        "4k3/8/8/2pPp3/8/8/8/4K3 w - e6 0 1",
        // Pins and checks.
        "4k3/8/8/8/1b6/8/3N4/4K3 w - - 0 1",
        "4k3/4r3/8/8/8/4B3/8/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/4q3/4K3 w - - 0 1",
        // Stalemate, mate, bare kings, no quiet move but a capture and the reverse.
        "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",
        "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1",
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
        "k7/8/8/8/8/8/p7/KQ6 w - - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
    ];
    let mut tacticals = 0;
    for fen in fens {
        walk(&mut Board::from_fen(fen).unwrap(), 3, &mut tacticals);
    }
    assert!(tacticals > 10_000, "only {tacticals} tactical moves tested");
}
