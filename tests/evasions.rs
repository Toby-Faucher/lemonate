//! In check the generator produces only the evasions (capture the checker, block it, or move
//! the king; the king alone in double check) instead of filtering every move by making it.
//! The lists must stay exactly those of the clone-based reference, in the same order.

use lemonate::Board;

/// Compare the search's generator with the reference at every node to `depth`;
/// `in_check_nodes` counts the positions where the side to move was in check.
fn walk(board: &mut Board, depth: u8, in_check_nodes: &mut u64) {
    let reference = board.generate_legal_moves();
    let mut fast = Vec::new();
    board.generate_legal_moves_into(&mut fast);
    assert_eq!(fast, reference, "{board:?}");
    if board.is_in_check() {
        *in_check_nodes += 1;
    }
    if depth == 0 {
        return;
    }
    for mv in fast {
        let undo = board.do_move(mv);
        walk(board, depth - 1, in_check_nodes);
        board.undo_move(mv, undo);
    }
}

fn legal(fen: &str) -> Vec<String> {
    let mut board = Board::from_fen(fen).unwrap();
    let mut moves = Vec::new();
    board.generate_legal_moves_into(&mut moves);
    let mut names: Vec<String> = moves
        .iter()
        .map(|m| format!("{}{}", m.from.to_algebraic(), m.to.to_algebraic()))
        .collect();
    names.sort();
    names
}

#[test]
fn evasions_match_the_reference() {
    let fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        // Already in check: slider, knight, pawn and double checks.
        "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3",
        "r1bqkb1r/pppp1Qpp/2n2n2/4p3/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4",
        "4r2k/8/8/8/8/5n2/8/R3K3 w - - 0 1",
        "4k3/8/8/8/8/8/3pp3/3RK3 w - - 0 1",
        "r2qkb1r/pp2nppp/3p4/2pNN1B1/2BnP3/3P4/PPP2PPP/R2bK2R w KQkq - 1 1",
        "4k3/8/8/8/1b6/8/3B4/4K2r w - - 0 1",
        // Blocking with a pawn push (single and double) and a promotion capture of the checker.
        "4k3/8/8/8/8/8/4P3/r3K3 w - - 0 1",
        "4k3/8/8/8/7q/8/5P2/4K3 w - - 0 1",
        "3rk3/8/8/8/8/8/8/K2R4 b - - 0 1",
        "1n2k3/2P5/8/8/8/8/8/4K3 w - - 0 1",
        "r3k3/P7/8/8/8/8/8/4K3 w - - 0 1",
        // Pinned pieces next to a check.
        "4r2k/8/8/8/1b6/8/3B4/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/4r3/4KN2 w - - 0 1",
        // En passant: capturing the checking pawn, blocked, exposing the king on a rank.
        "8/8/8/2Pp4/4K3/8/8/k7 w - d6 0 1",
        "8/8/8/8/k2Pp2Q/8/8/3K4 b - d3 0 1",
        "4k3/8/8/q1pP1K2/8/8/8/8 w - c6 0 1",
        "8/8/8/8/1k6/8/p2P4/4K3 b - - 0 1",
        "7k/8/8/2K1pP1r/8/8/8/8 w - e6 0 1",
        "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 1",
        // Mate and stalemate.
        "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1",
        "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",
    ];
    let mut in_check_nodes = 0;
    // The first six are the busy perft positions: a ply less keeps the test quick.
    for (i, fen) in fens.iter().enumerate() {
        let depth = if i < 6 { 3 } else { 4 };
        walk(
            &mut Board::from_fen(fen).unwrap(),
            depth,
            &mut in_check_nodes,
        );
    }
    assert!(
        in_check_nodes > 20_000,
        "only {in_check_nodes} positions in check tested"
    );
}

#[test]
fn double_check_allows_only_king_moves() {
    // Knight on f3 and rook on e8 both check the king on e1; the rook on a1 cannot help.
    assert_eq!(
        legal("4r2k/8/8/8/8/5n2/8/R3K3 w - - 0 1"),
        ["e1d1", "e1f1", "e1f2"]
    );
    // Bishop on d2 and rook on e8: the king may take the unguarded bishop.
    assert_eq!(
        legal("4r2k/8/8/8/8/8/3b4/R3K3 w - - 0 1"),
        ["e1d1", "e1d2", "e1f1", "e1f2"]
    );
}

#[test]
fn a_pinned_blocker_cannot_block() {
    // The rook on e8 checks; the bishop on d2 could block on e3 but is pinned by the bishop on
    // b4 (which it may not leave the b4-e1 diagonal for). Only king moves remain.
    assert_eq!(
        legal("4r2k/8/8/8/1b6/8/3B4/4K3 w - - 0 1"),
        ["e1d1", "e1f1", "e1f2"]
    );
}

#[test]
fn a_king_cannot_flee_along_the_checking_ray() {
    // The rook on e8 checks along the e-file; e2 is on the same ray, so it stays attacked
    // even though the king itself currently blocks the square behind it.
    assert_eq!(
        legal("4r2k/8/8/8/8/8/8/4K3 w - - 0 1"),
        ["e1d1", "e1d2", "e1f1", "e1f2"]
    );
}

#[test]
fn en_passant_evades_a_pawn_check() {
    // The black pawn that just moved to d5 checks the king on e4; c5xd6 en passant removes it.
    let moves = legal("8/8/8/2Pp4/4K3/8/8/k7 w - d6 0 1");
    assert!(moves.contains(&"c5d6".to_string()), "{moves:?}");
    assert!(moves.contains(&"e4d5".to_string()), "{moves:?}");
}

#[test]
fn en_passant_does_not_answer_another_check() {
    // The rook on e8 checks; taking the pawn on d5 en passant neither captures it nor blocks.
    assert_eq!(
        legal("4r2k/8/8/2Pp4/8/8/8/4K3 w - d6 0 1"),
        ["e1d1", "e1d2", "e1f1", "e1f2"]
    );
}

#[test]
fn en_passant_that_exposes_the_king_on_a_rank_is_dropped() {
    // Not in check: taking en passant removes both pawns from the fifth rank and opens the
    // rook's line to the king.
    let moves = legal("8/8/8/1KPp3r/8/8/8/7k w - d6 0 1");
    assert!(!moves.contains(&"c5d6".to_string()), "{moves:?}");
}
