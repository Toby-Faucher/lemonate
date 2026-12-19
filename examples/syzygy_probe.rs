//! Probe Syzygy tables for FENs read from stdin, one per line.
//!
//! `cargo run --release --example syzygy_probe -- /path/to/syzygy < fens.txt`
//!
//! Prints `<wdl> <dtz>` per line (`-` for a failed probe). `tests/syzygy_check.py` compares
//! the output with python-chess.

use std::io::{self, BufRead, Write};

use lemonate::board::Board;
use lemonate::syzygy::Tablebase;

fn main() {
    let path = std::env::args().nth(1).unwrap_or_default();
    let tb = Tablebase::open(&path);
    eprintln!(
        "loaded {} WDL and {} DTZ tables, up to {} pieces",
        tb.wdl_count(),
        tb.dtz_count(),
        tb.max_pieces()
    );
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    for line in io::stdin().lock().lines() {
        let line = line.expect("read stdin");
        let fen = line.trim();
        if fen.is_empty() {
            continue;
        }
        let show = |v: Option<i32>| v.map_or("-".to_string(), |v| v.to_string());
        match Board::from_fen(fen) {
            Ok(mut board) => {
                let wdl = tb.probe_wdl(&mut board);
                let dtz = tb.probe_dtz(&mut board);
                writeln!(out, "{} {}", show(wdl), show(dtz)).expect("write stdout");
            }
            Err(e) => writeln!(out, "error {e:?}").expect("write stdout"),
        }
    }
}
