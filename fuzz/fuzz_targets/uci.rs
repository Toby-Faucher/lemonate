//! The UCI command parser on arbitrary lines, and `position ... moves` end to end: the board a
//! `position` command builds is either an error message or a position the engine can play.
#![no_main]

use lemonate::Board;
use lemonate::nnue::Network;
use lemonate::uci::{UciCommand, build_position, parse_command};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    // Standard input is read lossily; so is this.
    let text = String::from_utf8_lossy(data);
    for line in text.lines().take(16) {
        match parse_command(line) {
            UciCommand::Position { fen, moves } => {
                let Ok(board) = build_position(fen.as_deref(), &moves) else {
                    continue;
                };
                assert_eq!(board.position_hash(), board.hash_from_scratch(), "{line:?}");
                Network::embedded().evaluate(&board);
                let mut board: Board = board;
                for mv in board.generate_legal_moves().into_iter().take(8) {
                    assert!(board.make_move(mv), "{line:?}: legal move {mv:?} refused");
                    assert!(board.unmake_move());
                }
            }
            UciCommand::SetOption { name, value } => {
                // The name never keeps the word `value`; the value is never empty.
                assert!(!name.split(' ').any(|w| w == "value"), "{line:?}");
                assert!(value.as_deref() != Some(""), "{line:?}");
            }
            _ => {}
        }
    }
});
