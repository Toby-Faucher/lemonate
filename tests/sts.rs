//! Strategic Test Suite at a fixed node budget: a fast strength floor.
//!
//! Runs every 10th position of `bench/sts/sts.epd` (150 positions, 10 per theme) through the real
//! binary with `go nodes`, a fresh game and a 16 MB hash each, and scores the moves. A fixed node
//! count makes the result deterministic and the same on any machine, so the floor below is exact,
//! not a statistical bound. `bench/bench.py sts --subset ci` runs the same positions the same way.
//!
//! The floor sits about 10% under main's score: it catches a broken search or evaluation, not a
//! one-position wobble. Strength itself is the SPRT's question. If a change that wins its SPRT
//! drops below the floor, or main moves well above it, reset the floors from the printed score.

use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

const SUITE: &str = include_str!("../bench/sts/sts.epd");
/// Same rules as `bench/bench.py` (STS_CI_EVERY, STS_HASH_MB).
const EVERY: usize = 10;
const HASH_MB: u32 = 16;
const NODES: u64 = 30_000;
/// Main at 6d062aa and c9e2aeb (November 2026): 48/150 solved, 686/1500 points at 30 000 nodes.
const SOLVED_FLOOR: usize = 43;
const POINTS_FLOOR: u32 = 620;

struct Position {
    id: String,
    fen: String,
    /// (UCI move, points); the first 10-point move is the solution.
    moves: Vec<(String, u32)>,
}

fn op<'a>(ops: &'a str, name: &str) -> &'a str {
    ops.split(';')
        .map(str::trim)
        .find_map(|o| o.strip_prefix(name).and_then(|v| v.strip_prefix(' ')))
        .unwrap_or_else(|| panic!("missing {name} in {ops}"))
        .trim_matches('"')
}

fn parse(line: &str) -> Position {
    let fields: Vec<&str> = line.split_whitespace().collect();
    let ops = fields[4..].join(" ");
    let ucis = op(&ops, "c9").split_whitespace();
    let pts = op(&ops, "c8")
        .split_whitespace()
        .map(|p| p.parse().unwrap());
    let moves: Vec<(String, u32)> = ucis.map(str::to_string).zip(pts).collect();
    assert!(
        moves.iter().any(|&(_, p)| p == 10),
        "no 10-point move in {line}"
    );
    Position {
        id: op(&ops, "id").to_string(),
        fen: fields[..4].join(" "),
        moves,
    }
}

/// The engine's best move for each position, in order. One engine process, one fresh game per position.
fn best_moves(positions: &[Position]) -> Vec<String> {
    let mut child = Command::new(env!("CARGO_BIN_EXE_lemonate"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn engine");
    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    let mut send = |s: &str| writeln!(stdin, "{s}").and_then(|_| stdin.flush()).unwrap();
    let wait = |prefix: &str| loop {
        let line = rx
            .recv_timeout(Duration::from_secs(60))
            .unwrap_or_else(|_| panic!("engine gave no {prefix} within 60 s"));
        if line.starts_with(prefix) {
            return line;
        }
    };

    send("uci");
    wait("uciok");
    send(&format!("setoption name Hash value {HASH_MB}"));
    let mut moves = Vec::new();
    for p in positions {
        send("ucinewgame");
        send(&format!("position fen {}", p.fen));
        send("isready");
        wait("readyok");
        send(&format!("go nodes {NODES}"));
        let line = wait("bestmove");
        moves.push(line.split_whitespace().nth(1).unwrap_or("?").to_string());
    }
    send("quit");
    let _ = child.wait();
    moves
}

#[test]
fn sts_subset_at_fixed_nodes_stays_above_the_floor() {
    let started = Instant::now();
    let positions: Vec<Position> = SUITE
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(parse)
        .step_by(EVERY)
        .collect();
    assert_eq!(positions.len(), 150);

    // Positions are independent (fresh game each), so split them over a few engines.
    let workers = thread::available_parallelism().map_or(2, |n| n.get().min(4));
    let chunk = positions.len().div_ceil(workers);
    let moves: Vec<String> = thread::scope(|s| {
        let handles: Vec<_> = positions
            .chunks(chunk)
            .map(|c| s.spawn(move || best_moves(c)))
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    });

    let mut solved = 0;
    let mut points = 0;
    for (p, m) in positions.iter().zip(&moves) {
        let got = p
            .moves
            .iter()
            .find(|(u, _)| u == m)
            .map_or(0, |&(_, pts)| pts);
        solved += usize::from(got == 10);
        points += got;
        if got < 10 {
            println!("{:<60} {m:<6} {got:>2}", p.id);
        }
    }
    let score = format!(
        "STS subset at {NODES} nodes: solved {solved}/{}, points {points}/{} in {:.1}s on {workers} engines",
        positions.len(),
        positions.len() * 10,
        started.elapsed().as_secs_f64()
    );
    println!("{score}");
    assert!(
        solved >= SOLVED_FLOOR && points >= POINTS_FLOOR,
        "{score}; floor is {SOLVED_FLOOR} solved and {POINTS_FLOOR} points"
    );
}
