//! Compare two net files position by position: the integer evaluation of each (centipawns, side
//! to move) on every FEN or EPD line of the given files and on the positions along a short random
//! legal walk from each. For checking that a grown net (`nnue-trainer --grow`) computes the same
//! function as its source; build with the width of the wider net (`--features hidden-640`).
//!
//!     cargo run --release --features hidden-640 --example nnue_compare -- \
//!         net13.nnue grown.nnue bench/sts/sts.epd
use lemonate::Board;
use lemonate::nnue::Network;

/// Plies of the random walk from each line (each position along it is compared).
const WALK: usize = 6;

fn load(path: &str) -> Box<Network> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    Network::from_bytes(&bytes).unwrap_or_else(|e| panic!("{path}: {e}"))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        eprintln!("usage: nnue_compare NET_A NET_B FILE.epd [FILE ...]");
        std::process::exit(2);
    }
    let (a, b) = (load(&args[0]), load(&args[1]));
    let mut boards = Vec::new();
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    for file in &args[2..] {
        let text = std::fs::read_to_string(file).unwrap_or_else(|e| panic!("{file}: {e}"));
        for line in text
            .lines()
            .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        {
            // EPD lines: the first four fields are the position.
            let fields: Vec<&str> = line.split_whitespace().take(6).collect();
            let fen = match fields.len() {
                6 if fields[4].parse::<u32>().is_ok() => fields.join(" "),
                n if n >= 4 => format!("{} 0 1", fields[..4].join(" ")),
                _ => panic!("{file}: not a position: {line}"),
            };
            let mut board = Board::from_fen(&fen).unwrap_or_else(|e| panic!("{fen}: {e:?}"));
            for _ in 0..=WALK {
                boards.push(board.clone());
                let mut moves = Vec::new();
                board.generate_legal_moves_into(&mut moves);
                if moves.is_empty() {
                    break;
                }
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                board.do_move(moves[(seed % moves.len() as u64) as usize]);
            }
        }
    }
    let (mut same, mut max_diff, mut hash) = (0usize, 0i32, 0xcbf2_9ce4_8422_2325u64);
    for board in &boards {
        let (ea, eb) = (a.evaluate(board), b.evaluate(board));
        if ea == eb {
            same += 1;
        }
        max_diff = max_diff.max((ea - eb).abs());
        for e in [ea, eb] {
            for byte in e.to_le_bytes() {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
            }
        }
    }
    println!(
        "positions {}  identical {same}  max |diff| {max_diff} cp  eval hash {hash:016x}",
        boards.len()
    );
    if same != boards.len() {
        std::process::exit(1);
    }
}
