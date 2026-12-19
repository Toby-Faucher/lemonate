//! `Board::from_fen` on arbitrary text. A FEN that loads must be a position the engine can play:
//! its legal moves can be made and unmade, the incremental hash equals the one from scratch,
//! and the NNUE evaluates it.
#![no_main]

use lemonate::Board;
use lemonate::nnue::Network;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Ok(text) = std::str::from_utf8(data) else {
        return;
    };
    // The unchecked parser is for tools; it must still reject, not panic.
    let _ = Board::from_fen_unchecked(text);
    let Ok(mut board) = Board::from_fen(text) else {
        return;
    };
    board.enable_history();
    assert_eq!(board.position_hash(), board.hash_from_scratch(), "{text:?}");
    let _ = board.is_in_check();
    let _ = board.is_drawn_material();
    Network::embedded().evaluate(&board);
    for mv in board.generate_legal_moves() {
        assert!(board.make_move(mv), "{text:?}: legal move {mv:?} refused");
        assert_eq!(board.position_hash(), board.hash_from_scratch(), "{text:?} {mv:?}");
        assert!(board.unmake_move());
        assert_eq!(board.position_hash(), board.hash_from_scratch(), "{text:?} {mv:?}");
    }
});
