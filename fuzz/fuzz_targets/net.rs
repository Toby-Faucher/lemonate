//! The NNUE net loader. A random byte string almost never has the exact size a header demands, so
//! the first byte picks one of two ways to build the file:
//!
//! - bit 0 set: the input is the file;
//! - bit 0 clear: bytes 1..=32 are the header (the magic is forced), and the payload is the rest
//!   of the input repeated to the size the header asks for (at most 8 MiB), so the fuzzer
//!   reaches the range checks behind the size check. With bit 1 set the hidden width is cut to
//!   1..=16 first: the accumulator range check costs seconds at the full width in this build, and a narrow
//!   net takes the same code paths far faster.
//!
//! A net that loads must evaluate without a panic or an overflow.
#![no_main]

use lemonate::Board;
use lemonate::nnue::{HEADER_SIZE, NetHeader, Network};
use libfuzzer_sys::fuzz_target;

const MAX_PAYLOAD: u64 = 8 << 20;
const FENS: [&str; 4] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
    "8/5P2/2k5/8/8/3K4/8/8 b - - 0 1",
];

fn check(file: &[u8]) {
    let Ok(net) = Network::from_bytes(file) else {
        return;
    };
    for fen in FENS {
        let board = Board::from_fen(fen).unwrap();
        net.evaluate(&board);
    }
}

fuzz_target!(|data: &[u8]| {
    let Some((&mode, rest)) = data.split_first() else {
        return;
    };
    if mode & 1 == 1 {
        return check(rest);
    }
    if rest.len() < HEADER_SIZE {
        return;
    }
    let (head, pattern) = rest.split_at(HEADER_SIZE);
    let mut file = head.to_vec();
    file[0..4].copy_from_slice(b"LMNN");
    if mode & 2 != 0 {
        let narrow = (u16::from_le_bytes([file[8], file[9]]) % 16) + 1;
        file[8..10].copy_from_slice(&narrow.to_le_bytes());
    }
    // The payload size this header asks for (the loader's own formula; it is not a check).
    let u16_at = |i: usize| u16::from_le_bytes([file[i], file[i + 1]]);
    let want = NetHeader {
        version: u16_at(4),
        inputs: u16_at(6),
        hidden: u16_at(8),
        buckets: u16_at(10),
        qa: u16_at(12) as i16,
        qb: u16_at(14) as i16,
        scale: u16_at(16) as i16,
        bucket_scheme: file[18],
        king_buckets: file[19],
    }
    .payload_bytes();
    if want > MAX_PAYLOAD {
        return;
    }
    file.extend(pattern.iter().cycle().take(want as usize));
    check(&file);
});
