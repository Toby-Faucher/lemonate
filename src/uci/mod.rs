//! UCI Protocol Implementation
//!
//! Provides UCI (Universal Chess Interface) support for communication with
//! chess GUIs like Arena, Cutechess, and Lichess bots.

mod handler;
mod protocol;
pub mod wdl;

pub use handler::{UciEngine, build_position};
pub use protocol::{
    GoParams, StreamedInfo, UciCommand, chess960_notation, format_bestmove, format_final_info,
    format_info, format_uci_id, move_to_uci, parse_command, parse_uci_move, resolve_uci_move,
    set_castle_notation, set_wdl_material,
};
