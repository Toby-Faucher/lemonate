//! Chess960 move generation against the published perft suite: Marcel van Kervinck's 960
//! positions, as tabulated on the Chess Programming Wiki (`tests/data/perft960.tsv` holds every
//! 16th one), plus the other ways a position can name its castling rooks.

use lemonate::{Board, CastlingRights, Color, FenError};

fn perft(board: &mut Board, depth: u8) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut buf = Vec::new();
    board.generate_legal_moves_into(&mut buf);
    if depth == 1 {
        return buf.len() as u64;
    }
    let mut nodes = 0;
    for &mv in &buf {
        let undo = board.do_move(mv);
        nodes += perft(board, depth - 1);
        board.undo_move(mv, undo);
    }
    nodes
}

struct Entry {
    number: u32,
    fen: &'static str,
    /// `nodes[i]` is the count at depth `i + 1`.
    nodes: [u64; 6],
}

fn suite() -> Vec<Entry> {
    include_str!("data/perft960.tsv")
        .lines()
        .filter(|line| !line.starts_with('#') && !line.is_empty())
        .map(|line| {
            let mut fields = line.split('\t');
            let number = fields.next().unwrap().parse().unwrap();
            let fen = fields.next().unwrap();
            let mut nodes = [0; 6];
            for slot in &mut nodes {
                *slot = fields.next().unwrap().parse().unwrap();
            }
            Entry { number, fen, nodes }
        })
        .collect()
}

fn check(entry: &Entry, max_depth: u8) {
    let mut board = Board::from_fen(entry.fen).expect("valid Shredder-FEN");
    for depth in 1..=max_depth {
        assert_eq!(
            perft(&mut board, depth),
            entry.nodes[depth as usize - 1],
            "perft({depth}) of position {} ({})",
            entry.number,
            entry.fen
        );
    }
}

#[test]
fn the_suite_has_60_positions() {
    let suite = suite();
    assert_eq!(suite.len(), 60);
    assert_eq!(suite[0].number, 1);
    assert_eq!(suite[59].number, 945);
}

#[test]
fn chess960_perft_to_depth_4() {
    for entry in suite() {
        check(&entry, 4);
    }
}

#[test]
fn chess960_perft_to_depth_5_on_a_few() {
    for entry in suite().iter().step_by(10) {
        check(entry, 5);
    }
}

#[cfg(feature = "slow-tests")]
#[test]
fn chess960_perft_to_depth_5() {
    for entry in suite() {
        check(&entry, 5);
    }
}

#[cfg(feature = "slow-tests")]
#[test]
fn chess960_perft_to_depth_6_on_a_few() {
    for entry in suite().iter().step_by(20) {
        check(entry, 6);
    }
}

/// A position's castling rooks can be named as `KQkq` (the outermost rook on a side of the
/// king), with their files (Shredder-FEN), or one by file and one by side: all the same
/// position, with the same hash.
#[test]
fn x_fen_and_shredder_fen_name_the_same_position() {
    let base = "bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w";
    let tail = "- 2 9";
    let shredder = Board::from_fen(&format!("{base} HFhf {tail}")).unwrap();
    let x_fen = Board::from_fen(&format!("{base} KQkq {tail}")).unwrap();
    assert_eq!(shredder.position_hash(), x_fen.position_hash());
    // The king is on g1: the h1 rook is on its king side, the f1 rook on its queen side.
    assert_eq!(shredder.castling_rights(), CastlingRights::all());
    for board in [&shredder, &x_fen] {
        assert_eq!(board.castle_rook_file(Color::White, true), Some(7));
        assert_eq!(board.castle_rook_file(Color::White, false), Some(5));
        assert_eq!(board.castle_rook_file(Color::Black, true), Some(7));
        assert_eq!(board.castle_rook_file(Color::Black, false), Some(5));
    }
    // Mixed: some rights by file, some by side.
    let mixed = Board::from_fen(&format!("{base} Hfk {tail}")).unwrap();
    let rights = mixed.castling_rights();
    assert!(rights.white_kingside() && !rights.white_queenside());
    assert!(rights.black_kingside() && rights.black_queenside());
    assert_eq!(mixed.castle_rook_file(Color::White, false), None);
}

/// X-FEN: with two rooks on a side of the king, `K` means the outer one; a file letter picks
/// the inner one.
#[test]
fn x_fen_takes_the_outermost_rook_unless_a_file_is_given() {
    let fen = |castling: &str| format!("4k3/8/8/8/8/8/8/1R2K1RR w {castling} - 0 1");
    let outer = Board::from_fen(&fen("KQ")).unwrap();
    assert_eq!(outer.castle_rook_file(Color::White, true), Some(7));
    assert_eq!(outer.castle_rook_file(Color::White, false), Some(1));
    let inner = Board::from_fen(&fen("GB")).unwrap();
    assert_eq!(inner.castle_rook_file(Color::White, true), Some(6));
    assert_eq!(inner.castle_rook_file(Color::White, false), Some(1));
}

#[test]
fn bad_castling_fields_are_rejected() {
    for field in ["x", "KQkqK1", "E", "e"] {
        // `E`/`e` name the king's own file in this position.
        let fen = format!("4k3/8/8/8/8/8/8/R3K2R w {field} - 0 1");
        assert!(
            matches!(Board::from_fen(&fen), Err(FenError::InvalidCastlingRights)),
            "{field}"
        );
    }
    // A right with no rook to hold it is dropped, as in the standard game.
    let none = Board::from_fen("4k3/8/8/8/8/8/8/R3K3 w Kk - 0 1").unwrap();
    assert_eq!(none.castling_rights(), CastlingRights::none());
}

/// Random games from the suite's positions: the incremental hash always equals the one computed
/// from scratch, check detection agrees with making the move, the clone-based legality test
/// agrees with move generation, and taking every move back restores the position.
#[test]
fn random_chess960_games_keep_the_board_consistent() {
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut rand = |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % n as u64) as usize
    };
    let mut castles = 0;
    for entry in suite().iter().step_by(3) {
        for _ in 0..4 {
            let mut board = Board::from_fen(entry.fen).unwrap();
            board.enable_history();
            let start_hash = board.position_hash();
            let start_moves = board.generate_legal_moves();
            let mut played = 0;
            for _ in 0..80 {
                let moves = board.generate_legal_moves();
                if moves.is_empty() {
                    break;
                }
                for mv in &moves {
                    assert!(board.is_legal_move(*mv), "{} {mv:?}", entry.fen);
                    let mut after = board.clone();
                    after.do_move(*mv);
                    assert_eq!(
                        board.gives_check(mv),
                        after.is_in_check(),
                        "{} {mv:?}",
                        entry.fen
                    );
                }
                // Prefer castling when it is there, so the games reach the interesting moves.
                let castle = moves
                    .iter()
                    .find(|m| m.move_type == lemonate::MoveType::Castle);
                let mv = match castle {
                    Some(m) if rand(2) == 0 => *m,
                    _ => moves[rand(moves.len())],
                };
                castles += usize::from(mv.move_type == lemonate::MoveType::Castle);
                assert!(board.make_move(mv));
                played += 1;
                assert_eq!(
                    board.position_hash(),
                    board.hash_from_scratch(),
                    "{} after {mv:?}",
                    entry.fen
                );
            }
            for _ in 0..played {
                assert!(board.unmake_move());
            }
            assert_eq!(board.position_hash(), start_hash, "{}", entry.fen);
            assert_eq!(board.generate_legal_moves(), start_moves, "{}", entry.fen);
        }
    }
    assert!(castles > 20, "only {castles} castling moves played");
}
