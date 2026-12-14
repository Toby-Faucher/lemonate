//! King moves are tested with an attack lookup (the king taken off the board) instead of by
//! making them. The move lists must stay exactly those of the clone-based reference, in the
//! same order, in every position of a small tree.

use lemonate::{Board, Move};

/// Compare the search's generator with the reference at every node to `depth`; `king_moves`
/// counts the king moves seen, so a test can check it exercised something.
fn walk(board: &mut Board, depth: u8, king_moves: &mut u64) {
    let reference = board.generate_legal_moves();
    let mut fast: Vec<Move> = Vec::new();
    board.generate_legal_moves_into(&mut fast);
    assert_eq!(fast, reference, "{board:?}");
    *king_moves += fast
        .iter()
        .filter(|m| m.piece.piece_type == lemonate::PieceType::King)
        .count() as u64;
    if depth == 0 {
        return;
    }
    for mv in fast {
        let undo = board.do_move(mv);
        walk(board, depth - 1, king_moves);
        board.undo_move(mv, undo);
    }
}

#[test]
fn king_moves_match_the_reference() {
    let fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        // The king steps along the ray of the slider that checks it: still attacked.
        "4r2k/8/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/8/r3K2R w K - 0 1",
        "4k3/8/8/8/8/8/8/1b2K3 w - - 0 1",
        // Capturing a defended piece, capturing an undefended one, kings facing each other.
        "4k3/8/8/8/8/3p4/2p1K3/8 w - - 0 1",
        "8/8/8/3k4/8/3K4/8/8 w - - 0 1",
        "4k3/4q3/8/8/8/8/4Q3/4K3 b - - 0 1",
        "8/8/8/8/8/5k2/4q3/5K2 w - - 0 1",
        // Pawn, knight and bishop guards of the squares around the king.
        "4k3/8/8/8/8/2n5/1p6/R3K3 w - - 0 1",
        "4k3/8/8/8/8/8/3pp3/3RK3 w - - 0 1",
        // Castling next to attacked squares.
        "r3k2r/8/8/8/8/5q2/8/R3K2R w KQkq - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
        "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1",
    ];
    let mut king_moves = 0;
    for fen in fens {
        walk(&mut Board::from_fen(fen).unwrap(), 3, &mut king_moves);
    }
    assert!(king_moves > 10_000, "only {king_moves} king moves tested");
}

#[test]
fn king_cannot_step_back_along_a_checking_ray() {
    // The rook on e8 checks along the e-file: e2 is behind the king, on the same ray.
    let mut board = Board::from_fen("4r2k/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
    let mut moves = Vec::new();
    board.generate_legal_moves_into(&mut moves);
    let tos: Vec<String> = moves.iter().map(|m| m.to.to_algebraic()).collect();
    assert_eq!(moves.len(), 4, "{tos:?}");
    assert!(moves.iter().all(|m| m.to.file() != 4), "{tos:?}");
}
