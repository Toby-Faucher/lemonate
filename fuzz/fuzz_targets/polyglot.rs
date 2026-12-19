//! The Polyglot book reader on arbitrary file contents, then probes of a few positions. The book
//! is read from a file (that is its only entry point), so each input goes through a tmpfs file
//! named after the process: libFuzzer's `-fork` and `-jobs` run several processes at once.
#![no_main]

use lemonate::{Board, BookManager};
use libfuzzer_sys::fuzz_target;
use std::path::PathBuf;
use std::sync::LazyLock;

static PATH: LazyLock<PathBuf> = LazyLock::new(|| {
    let dir = if std::path::Path::new("/dev/shm").is_dir() {
        PathBuf::from("/dev/shm")
    } else {
        std::env::temp_dir()
    };
    dir.join(format!("lemonate-fuzz-book-{}.bin", std::process::id()))
});

const FENS: [&str; 4] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "4k3/1P6/8/8/3pP3/8/8/4K3 b - e3 0 1",
];

fuzz_target!(|data: &[u8]| {
    if std::fs::write(&*PATH, data).is_err() {
        return;
    }
    let mut book = BookManager::new();
    let loaded = book.load(&*PATH);
    // A multiple of 16 bytes always loads; anything else is an error, never a partial book.
    assert_eq!(loaded.is_ok(), data.len() % 16 == 0);
    if loaded.is_err() {
        assert!(book.is_empty());
        return;
    }
    assert_eq!(book.len(), data.len() / 16);
    for fen in FENS {
        let board = Board::from_fen(fen).unwrap();
        let _ = book.probe(&board);
        let _ = book.probe_all(&board);
        let _ = book.probe_entries(&board);
    }
});
