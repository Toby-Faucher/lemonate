//! The binpack decoder on real data: `tests/data/binpack-slice/slice.binpack`, 93 chains cut from
//! `test77-jan2022-2tb7p.high-simple-eval-1k.min-v2.binpack` of `official-stockfish/master-smallnet-
//! binpacks` (see `SOURCE.md` there). Every move of every game has to be legal in lemonate's own
//! move generator and the stream has to end exactly on the last byte: a wrong move, score or
//! block layout shows up as an illegal move or an error within a few plies.

use lemonate::nnue::binpack::{MoveKind, Reader, VALUE_NONE};
use lemonate::{Board, MoveType};

const SLICE: &[u8] = include_bytes!("data/binpack-slice/slice.binpack");
const PINNED_EP: &[u8] = include_bytes!("data/binpack-slice/pinned-ep.binpack");

/// Whether `board` has a legal move that is `mv` as the binpack writes it.
fn is_legal(board: &Board, mv: &lemonate::nnue::binpack::PackedMove) -> bool {
    board.generate_legal_moves().iter().any(|m| {
        m.from.index() == usize::from(mv.from)
            && match mv.kind {
                // The binpack has the king step onto its rook; the board's move ends on the king's square.
                MoveKind::Castle => {
                    m.move_type == MoveType::Castle
                        && (m.to.index() > m.from.index()) == (mv.to > mv.from)
                }
                MoveKind::EnPassant => {
                    m.move_type == MoveType::EnPassant && m.to.index() == usize::from(mv.to)
                }
                MoveKind::Promotion => {
                    matches!(m.move_type, MoveType::Promotion(p) if p as u8 == mv.promo)
                        && m.to.index() == usize::from(mv.to)
                }
                MoveKind::Normal => {
                    matches!(m.move_type, MoveType::Normal | MoveType::Capture)
                        && m.to.index() == usize::from(mv.to)
                }
            }
    })
}

#[test]
fn every_move_of_the_slice_is_legal_and_the_stream_ends_on_its_last_byte() {
    let mut r = Reader::new(SLICE);
    let (mut entries, mut chains, mut last_chain) = (0u64, 0u64, u64::MAX);
    let (mut castles, mut eps, mut promos, mut none, mut results) = (0, 0, 0, 0, [0u64; 3]);
    while let Some(e) = r.next_entry().unwrap().cloned() {
        let fen = e.pos.to_fen();
        let board = Board::from_fen(&fen).unwrap_or_else(|err| panic!("{fen}: {err:?}"));
        assert!(
            is_legal(&board, &e.mv),
            "{fen}: {} is not legal",
            e.mv.uci()
        );
        assert!(
            e.pos.is_legal(e.mv),
            "{fen}: Pos::is_legal refuses {}",
            e.mv.uci()
        );
        assert_eq!(e.pos.side_to_move(), board.side_to_move());
        assert_eq!(e.pos.in_check(), board.is_in_check(), "{fen}");
        entries += 1;
        let chain = r.chain_offset();
        if chain != last_chain {
            chains += 1;
            last_chain = chain;
        }
        match e.mv.kind {
            MoveKind::Castle => castles += 1,
            MoveKind::EnPassant => eps += 1,
            MoveKind::Promotion => promos += 1,
            MoveKind::Normal => {}
        }
        none += u64::from(e.score == VALUE_NONE);
        results[(e.result + 1) as usize] += 1;
    }
    assert_eq!((entries, chains), (3125, 93));
    assert_eq!((castles, eps, promos, none), (1, 1, 33, 399));
    assert_eq!(results, [1526, 74, 1525]);
    assert_eq!(r.bytes_read(), SLICE.len() as u64);
}

#[test]
fn the_first_chain_reads_as_the_data_says() {
    // Read off the file with the decoder and checked against Stockfish 15.1 (depth 12): White
    // (Kc6, Bg5) is lost against Black (Qa1, Kb3, Bc3); the scores alternate in sign with the side to
    // move, and the stem is 160 plies into the game.
    let want = [
        ("8/8/2K5/6B1/8/1kb5/8/q7 w - - 0 1", "g5d8", -24139, 160, -1),
        ("3B4/8/2K5/8/8/1kb5/8/q7 b - - 0 1", "b3b4", 23394, 161, 1),
        (
            "3B4/8/2K5/8/1k6/2b5/8/q7 w - - 0 1",
            "d8e7",
            -22153,
            162,
            -1,
        ),
        ("8/4B3/2K5/8/1k6/2b5/8/q7 b - - 0 1", "b4c4", 23993, 163, 1),
        (
            "8/4B3/2K5/8/2k5/2b5/8/q7 w - - 0 1",
            "e7d8",
            -23921,
            164,
            -1,
        ),
        ("3B4/8/2K5/8/2k5/2b5/8/q7 b - - 0 1", "a1b1", 23970, 165, 1),
        (
            "3B4/8/2K5/8/2k5/2b5/8/1q6 w - - 0 1",
            "d8e7",
            -24208,
            166,
            -1,
        ),
    ];
    let mut r = Reader::new(SLICE);
    for (fen, mv, score, ply, result) in want {
        let e = r.next_entry().unwrap().expect("an entry");
        assert_eq!((e.pos.to_fen().as_str(), e.mv.uci().as_str()), (fen, mv));
        assert_eq!((e.score, e.ply, e.result), (score, ply, result));
    }
}

#[test]
fn a_cut_slice_is_an_error_naming_the_block() {
    let cut = &SLICE[..SLICE.len() - 1];
    let mut r = Reader::new(cut);
    let err = loop {
        match r.next_entry() {
            Ok(Some(_)) => {}
            Ok(None) => panic!("a cut block read as complete"),
            Err(e) => break e,
        }
    };
    assert_eq!(
        err,
        format!(
            "binpack block 1 at byte 0: truncated block ({} bytes): failed to fill whole buffer",
            SLICE.len() - 8
        )
    );
}

/// Seven chains of `data_pv-2_diff-100_nodes-5000.binpack` (Stockfish self-play at 5000 nodes)
/// that an en passant square offered to a pinned pawn broke: when a pawn that could capture en
/// passant only illegally (pinned to its king, or the king in check) was given the square as a
/// destination, the decoder read one bit too many at that move and lost the rest of its chain
/// (the first of them in 20 million entries: "en passant pawn on square 2" from the next stem,
/// "a 0 on 16 with no moves", "piece move index 24 of 21"). The chains are whole and follow each
/// other, so any slip shows at the next stem.
#[test]
fn chains_with_an_en_passant_square_nobody_can_use_decode_to_their_ends() {
    let mut r = Reader::new(PINNED_EP);
    let (mut per_chain, mut last_chain) = (Vec::new(), u64::MAX);
    while let Some(e) = r.next_entry().unwrap().cloned() {
        let fen = e.pos.to_fen();
        let board = Board::from_fen(&fen).unwrap_or_else(|err| panic!("{fen}: {err:?}"));
        assert!(
            is_legal(&board, &e.mv),
            "{fen}: {} is not legal",
            e.mv.uci()
        );
        assert!(
            e.pos.is_legal(e.mv),
            "{fen}: Pos::is_legal refuses {}",
            e.mv.uci()
        );
        let chain = r.chain_offset();
        if chain != last_chain {
            last_chain = chain;
            per_chain.push(0);
        }
        *per_chain.last_mut().unwrap() += 1;
    }
    assert_eq!(per_chain, [79, 86, 82, 38, 37, 92, 102]);
    assert_eq!(r.bytes_read(), PINNED_EP.len() as u64);
}
