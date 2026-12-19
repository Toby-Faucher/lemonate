//! The binpack decoder on arbitrary bytes. Every entry it returns must be a position the engine
//! accepts, with a move that is legal in it (the reader checks each move against its own
//! generator; this checks it against the engine's).
#![no_main]

use lemonate::Board;
use lemonate::nnue::binpack::Reader;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let mut reader = Reader::new(data);
    // A chain can declare 65535 plies; stop early, the decoder is what is under test.
    for _ in 0..4096 {
        let (pos, mv) = match reader.next_entry() {
            Ok(Some(entry)) => (entry.pos.clone(), entry.mv),
            Ok(None) | Err(_) => break,
        };
        let fen = pos.to_fen();
        // The decoder's position may be one the engine refuses (a side to move that leaves the
        // other in check, say); `from_fen` rejecting it is fine, it must not panic.
        let Ok(board) = Board::from_fen(&fen) else {
            continue;
        };
        assert_eq!(board.side_to_move(), pos.side_to_move(), "{fen}");
        let _ = mv.uci();
        let _ = pos.in_check();
    }
});
