//! End-to-end UCI tests: drive the real binary over stdin/stdout.
//! These cover protocol edge cases that used to crash or hang the engine.

use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

/// Feed `script` to a fresh engine and collect stdout until `bestmoves` "bestmove" lines
/// have been seen (or 20 s pass), then quit it. Returns all output lines.
fn run(script: &str, bestmoves: usize) -> Vec<String> {
    run_until(script, "bestmove", bestmoves)
}

/// Like [`run`], but waits for `count` lines starting with `marker` (e.g. "uciok").
fn run_until(script: &str, marker: &str, count: usize) -> Vec<String> {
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
        use std::io::BufRead;
        for line in std::io::BufReader::new(stdout)
            .lines()
            .map_while(Result::ok)
        {
            if tx.send(line).is_err() {
                break;
            }
        }
    });

    stdin.write_all(script.as_bytes()).unwrap();
    stdin.flush().unwrap();

    let mut lines = Vec::new();
    let mut seen = 0;
    let deadline = Instant::now() + Duration::from_secs(20);
    while seen < count {
        let left = deadline.saturating_duration_since(Instant::now());
        match rx.recv_timeout(left) {
            Ok(l) => {
                if l.starts_with(marker) {
                    seen += 1;
                }
                lines.push(l);
            }
            Err(_) => break,
        }
    }
    let _ = stdin.write_all(b"quit\n");
    let _ = stdin.flush();
    drop(stdin);
    // An engine that ignores `quit` must not hang the test run.
    let exit_deadline = Instant::now() + Duration::from_secs(5);
    while child.try_wait().ok().flatten().is_none() {
        if Instant::now() > exit_deadline {
            let _ = child.kill();
            let _ = child.wait();
            break;
        }
        thread::sleep(Duration::from_millis(10));
    }
    lines
}

fn bestmove(lines: &[String]) -> Option<&str> {
    lines
        .iter()
        .find(|l| l.starts_with("bestmove"))
        .and_then(|l| l.split_whitespace().nth(1))
}

#[test]
fn depth_cap_does_not_remove_the_clock() {
    // Depth 60 cannot finish in 200 ms: only the clock can end this search inside the 20 s window.
    let started = Instant::now();
    let out = run("position startpos\ngo depth 60 wtime 200 btime 200\n", 1);
    assert!(bestmove(&out).is_some(), "no bestmove: {out:?}");
    assert!(
        started.elapsed() < Duration::from_secs(10),
        "search ignored the clock"
    );
}

#[test]
fn a_command_that_replaces_a_search_still_gets_its_bestmove() {
    let out = run(
        "position startpos\ngo infinite\nposition startpos moves e2e4\n",
        1,
    );
    assert!(
        bestmove(&out).is_some(),
        "the aborted go printed no bestmove: {out:?}"
    );
}

#[test]
fn go_depth_zero_returns_a_move() {
    let out = run("position startpos\ngo depth 0\n", 1);
    let mv = bestmove(&out).expect("engine must answer go depth 0, not crash");
    assert_ne!(mv, "0000");
}

#[test]
fn tiny_clocks_still_return_a_legal_move() {
    for t in [0u64, 1, 5, 30] {
        let out = run(&format!("position startpos\ngo wtime {t} btime {t}\n"), 1);
        let mv = bestmove(&out).unwrap_or_else(|| panic!("no bestmove for wtime {t}"));
        assert_ne!(mv, "0000", "wtime {t} produced bestmove 0000");
    }
}

#[test]
fn movetime_zero_returns_a_legal_move() {
    let out = run("position startpos\ngo movetime 0\n", 1);
    assert_ne!(bestmove(&out).expect("bestmove"), "0000");
}

#[test]
fn a_clock_the_reserve_fully_takes_still_answers_with_a_move() {
    // 10 ms left and 10 ms reserved: a zero budget, answered with the best move so far.
    let out = run(
        "setoption name Move Overhead value 10\nposition startpos\ngo wtime 10 btime 10 winc 100 binc 100\n",
        1,
    );
    assert_ne!(bestmove(&out).expect("bestmove"), "0000");
}

#[test]
fn negative_clock_does_not_become_an_infinite_search() {
    let out = run("position startpos\ngo wtime -5 btime -5 winc -1\n", 1);
    assert_ne!(
        bestmove(&out).expect("a flagged clock must still get an answer"),
        "0000"
    );
}

#[test]
fn illegal_move_keeps_previous_position_and_reports() {
    // After 1.e4 it is Black's turn; the second position command is illegal and must be
    // rejected, leaving the 1.e4 position (so the best move is a Black move).
    let out = run(
        "position startpos moves e2e4\nposition startpos moves e2e5\ngo depth 2\n",
        1,
    );
    assert!(
        out.iter().any(|l| l.starts_with("info string error")),
        "expected an info string error, got {out:?}"
    );
    let mv = bestmove(&out).expect("bestmove");
    let from_rank = mv.as_bytes()[1];
    assert!(
        from_rank == b'7' || from_rank == b'8',
        "expected a Black move, got {mv}"
    );
}

#[test]
fn invalid_fen_keeps_previous_position_and_reports() {
    let out = run(
        "position startpos moves e2e4\nposition fen garbage\ngo depth 2\n",
        1,
    );
    assert!(
        out.iter().any(|l| l.starts_with("info string error")),
        "{out:?}"
    );
    let from_rank = bestmove(&out).expect("bestmove").as_bytes()[1];
    assert!(from_rank == b'7' || from_rank == b'8');
}

#[test]
fn kingless_fen_is_rejected_and_previous_position_kept() {
    // Used to be accepted and answered with `bestmove 0000`.
    for fen in [
        "8/8/8/8/8/8/8/8 w - - 0 1",
        "4k3/8/8/8/8/8/8/K3K3 w - - 0 1",
    ] {
        let out = run(
            &format!("position startpos moves e2e4\nposition fen {fen}\ngo depth 2\n"),
            1,
        );
        assert!(
            out.iter().any(|l| l.starts_with("info string error")),
            "{fen}: {out:?}"
        );
        let from_rank = bestmove(&out).expect("bestmove").as_bytes()[1];
        assert!(from_rank == b'7' || from_rank == b'8', "{fen}: {out:?}");
    }
}

#[test]
fn five_field_fen_is_accepted() {
    let out = run(
        "position fen 4k3/8/8/8/8/8/4P3/4K3 w - - 0\ngo depth 2\n",
        1,
    );
    assert!(
        !out.iter().any(|l| l.starts_with("info string error")),
        "{out:?}"
    );
    assert_ne!(bestmove(&out).expect("bestmove"), "0000");
}

#[test]
fn stalemated_root_reports_no_move() {
    let out = run(
        "position fen 7k/5Q2/6K1/8/8/8/8/8 b - - 0 1\ngo depth 3\n",
        1,
    );
    assert_eq!(bestmove(&out), Some("0000"));
    assert!(out.iter().any(|l| l.contains("score cp 0")), "{out:?}");
}

#[test]
fn checkmated_root_reports_mate_zero() {
    let out = run(
        "position fen 7k/6Q1/6K1/8/8/8/8/8 b - - 0 1\ngo depth 3\n",
        1,
    );
    assert_eq!(bestmove(&out), Some("0000"));
    assert!(out.iter().any(|l| l.contains("score mate 0")), "{out:?}");
}

#[test]
fn single_thread_default_does_not_need_a_shared_table() {
    // Threads 2 builds the shared table lazily and must still work end to end.
    let out = run(
        "setoption name Threads value 2\nposition startpos\ngo depth 4\n",
        1,
    );
    assert_ne!(bestmove(&out).expect("bestmove"), "0000");
}

#[test]
fn threads_four_node_limit_then_a_second_go() {
    // `go nodes` at Threads=4 bounds the total across workers (not per
    // worker), and the helper early-stop must not leak into the next `go`.
    let mut e = Engine::start();
    e.send("setoption name Threads value 4");
    e.send("position startpos");
    e.send("go nodes 20000");
    let out = e
        .until("bestmove", Duration::from_secs(20))
        .expect("no bestmove");
    assert_ne!(bestmove(&out).expect("bestmove"), "0000", "{out:?}");
    // The last line with a node count: a search stopped mid-depth ends in `currmove` lines,
    // which have none (a slow build, such as the dev profile, often stops there).
    let nodes: u64 = out
        .iter()
        .rfind(|l| l.starts_with("info depth") && info_word(l, "nodes").is_some())
        .and_then(|l| info_word(l, "nodes"))
        .and_then(|n| n.parse().ok())
        .expect("an info line has nodes");
    assert!(
        nodes <= 20000 + 4 * 1024 + 1024,
        "Threads=4 go nodes 20000 reported {nodes} nodes"
    );

    e.send("position startpos moves e2e4 e7e5");
    e.send("go nodes 20000");
    let out = e
        .until("bestmove", Duration::from_secs(20))
        .expect("second go unanswered");
    assert_ne!(bestmove(&out).expect("bestmove"), "0000", "{out:?}");
}

// ---- opening book (OwnBook / BookFile) ----

/// Write a minimal Polyglot book (16-byte big-endian entries, sorted by key) and return its path.
fn temp_book(name: &str, entries: &[(u64, u16, u16)]) -> String {
    let mut sorted = entries.to_vec();
    sorted.sort_by_key(|e| e.0);
    let mut bytes = Vec::new();
    for (key, raw_move, weight) in sorted {
        bytes.extend_from_slice(&key.to_be_bytes());
        bytes.extend_from_slice(&raw_move.to_be_bytes());
        bytes.extend_from_slice(&weight.to_be_bytes());
        bytes.extend_from_slice(&0u32.to_be_bytes());
    }
    let path =
        std::env::temp_dir().join(format!("lemonate-test-{}-{}.bin", name, std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    path.to_string_lossy().into_owned()
}

/// Polyglot move word: to file, to rank, from file, from rank (no promotion).
fn raw_move(from: (u16, u16), to: (u16, u16)) -> u16 {
    to.0 | (to.1 << 3) | (from.0 << 6) | (from.1 << 9)
}

fn start_key() -> u64 {
    lemonate::book::polyglot_hash(&lemonate::Board::starting_position())
}

fn start_book(name: &str) -> String {
    // 1.e4 (weight 10) and 1.d4 (weight 5) from the start position.
    temp_book(
        name,
        &[
            (start_key(), raw_move((4, 1), (4, 3)), 10),
            (start_key(), raw_move((3, 1), (3, 3)), 5),
        ],
    )
}

fn searched(lines: &[String]) -> bool {
    lines.iter().any(|l| l.starts_with("info depth"))
}

#[test]
fn own_book_plays_a_book_move_without_searching() {
    let book = start_book("plays");
    let out = run(
        &format!(
            "setoption name BookFile value {book}\nsetoption name OwnBook value true\nposition startpos\ngo wtime 60000 btime 60000\n"
        ),
        1,
    );
    let mv = bestmove(&out).expect("bestmove");
    assert!(mv == "e2e4" || mv == "d2d4", "not a book move: {mv}");
    assert!(out.iter().any(|l| l == "info string book move"), "{out:?}");
    assert!(
        !searched(&out),
        "a book move must not start a search: {out:?}"
    );
}

#[test]
fn own_book_is_off_by_default() {
    let book = start_book("off");
    let out = run(
        &format!("setoption name BookFile value {book}\nposition startpos\ngo depth 3\n"),
        1,
    );
    assert!(searched(&out));
    let out = run(
        &format!(
            "setoption name BookFile value {book}\nposition startpos\ngo wtime 2000 btime 2000\n"
        ),
        1,
    );
    assert!(searched(&out), "OwnBook was never enabled: {out:?}");
}

#[test]
fn analysis_requests_bypass_the_book() {
    let book = start_book("analysis");
    for go in ["go depth 3", "go nodes 2000", "go infinite\nstop"] {
        let out = run(
            &format!(
                "setoption name BookFile value {book}\nsetoption name OwnBook value true\nposition startpos\n{go}\n"
            ),
            1,
        );
        assert!(searched(&out), "'{go}' must search, got {out:?}");
    }
}

#[test]
fn out_of_book_positions_fall_back_to_search() {
    let book = start_book("out");
    let out = run(
        &format!(
            "setoption name BookFile value {book}\nsetoption name OwnBook value true\nposition startpos moves e2e4 e7e5\ngo wtime 2000 btime 2000\n"
        ),
        1,
    );
    assert!(searched(&out), "{out:?}");
    assert_ne!(bestmove(&out), Some("0000"));
}

#[test]
fn an_illegal_book_entry_is_ignored() {
    // a1a8 is not a legal first move; the engine must search instead of playing it.
    let book = temp_book("illegal", &[(start_key(), raw_move((0, 0), (0, 7)), 100)]);
    let out = run(
        &format!(
            "setoption name BookFile value {book}\nsetoption name OwnBook value true\nposition startpos\ngo wtime 2000 btime 2000\n"
        ),
        1,
    );
    assert!(searched(&out), "{out:?}");
    assert_ne!(bestmove(&out), Some("a1a8"));
}

#[test]
fn a_missing_book_file_is_reported_and_play_continues() {
    let out = run(
        "setoption name BookFile value /nonexistent/book.bin\nsetoption name OwnBook value true\nposition startpos\ngo depth 2\n",
        1,
    );
    assert!(
        out.iter().any(|l| l.starts_with("info string error")),
        "{out:?}"
    );
    assert!(searched(&out));
}

#[test]
fn the_book_options_are_advertised() {
    let out = run_until("uci\n", "uciok", 1);
    assert!(
        out.iter()
            .any(|l| l == "option name OwnBook type check default false"),
        "{out:?}"
    );
    assert!(
        out.iter()
            .any(|l| l == "option name BookFile type string default <empty>"),
        "{out:?}"
    );
}

// ---- Move Overhead, Clear Hash, streamed info ----

fn info_depths(lines: &[String]) -> Vec<u32> {
    lines
        .iter()
        .filter(|l| l.starts_with("info depth"))
        .filter_map(|l| l.split_whitespace().nth(2)?.parse().ok())
        .collect()
}

fn info_field(line: &str, key: &str) -> Option<u64> {
    let mut it = line.split_whitespace();
    while let Some(t) = it.next() {
        if t == key {
            return it.next()?.parse().ok();
        }
    }
    None
}

#[test]
fn info_lines_stream_while_the_search_is_still_running() {
    // `go infinite` never ends by itself, so three info lines before any bestmove prove they
    // are sent per iteration, not once at the end.
    let out = run_until("position startpos\ngo infinite\n", "info depth", 3);
    let depths = info_depths(&out);
    assert!(depths.len() >= 3, "{out:?}");
    assert!(
        depths.windows(2).all(|w| w[0] <= w[1]),
        "depths should not go backwards: {depths:?}"
    );
    assert!(!out.iter().any(|l| l.starts_with("bestmove")), "{out:?}");
}

#[test]
fn a_fixed_depth_search_reports_every_depth_and_the_hash_fill() {
    let out = run("position startpos\ngo depth 6\n", 1);
    let depths = info_depths(&out);
    for d in 1..=6 {
        assert!(depths.contains(&d), "missing depth {d} in {depths:?}");
    }
    assert!(
        out.iter()
            .filter(|l| l.starts_with("info depth"))
            .all(|l| info_field(l, "hashfull").is_some()),
        "{out:?}"
    );
}

#[test]
fn the_last_info_line_is_not_printed_twice() {
    for go in ["go depth 6", "go movetime 200", "go nodes 20000"] {
        let out = run(&format!("position startpos\n{go}\n"), 1);
        let infos: Vec<&String> = out.iter().filter(|l| l.starts_with("info")).collect();
        for pair in infos.windows(2) {
            // The line without its clock-dependent fields.
            let strip = |l: &str| {
                let mut kept = Vec::new();
                let mut tokens = l.split_whitespace();
                while let Some(t) = tokens.next() {
                    if t == "time" || t == "nps" {
                        tokens.next();
                    } else {
                        kept.push(t);
                    }
                }
                kept.join(" ")
            };
            assert_ne!(
                strip(pair[0]),
                strip(pair[1]),
                "{go}: repeated info line in {out:?}"
            );
        }
    }
}

#[test]
fn reported_nodes_include_quiescence_and_respect_go_nodes() {
    // At depth 1 from the start position the main search visits the root and its 20 children;
    // quiescence adds more. Before, `nodes` reported only the main search (1 at depth 1).
    let out = run("position startpos\ngo depth 1\n", 1);
    let line = out
        .iter()
        .find(|l| l.starts_with("info depth 1 "))
        .expect("depth 1 info");
    assert!(info_field(line, "nodes").unwrap() > 20, "{line}");

    let out = run("position startpos\ngo nodes 5000\n", 1);
    let reported: Vec<u64> = out.iter().filter_map(|l| info_field(l, "nodes")).collect();
    assert!(!reported.is_empty(), "{out:?}");
    assert!(reported.iter().all(|&n| n <= 5000), "{reported:?}");
}

#[test]
fn a_huge_move_overhead_still_answers_with_a_move() {
    let out = run(
        "setoption name Move Overhead value 5000\nposition startpos\ngo movetime 200\n",
        1,
    );
    assert_ne!(bestmove(&out).expect("bestmove"), "0000");
}

#[test]
fn move_overhead_is_taken_off_the_search_time() {
    // 300 ms of movetime with 250 ms reserved leaves about 50 ms; without the reserve the
    // search runs for most of the 300 ms.
    let reserved = run(
        "setoption name Move Overhead value 250\nposition startpos\ngo movetime 300\n",
        1,
    );
    let free = run(
        "setoption name Move Overhead value 0\nposition startpos\ngo movetime 300\n",
        1,
    );
    // The latest `time` of any info line. When the search stops inside an iteration, only the
    // final short `info nodes .. time ..` line carries the stop time; the `info depth` lines
    // end at the last finished iteration.
    let time = |lines: &[String]| {
        lines
            .iter()
            .filter(|l| l.starts_with("info "))
            .filter_map(|l| info_field(l, "time"))
            .max()
            .expect("an info line with a time")
    };
    assert!(time(&reserved) < 150, "reserved: {}", time(&reserved));
    assert!(time(&free) > 150, "free: {}", time(&free));
}

#[test]
fn clear_hash_is_accepted_and_play_continues() {
    // Options arrive while the engine is idle, so clear between a finished search and the next.
    let out = run(
        "position startpos\nsetoption name Clear Hash\nsetoption name Threads value 2\nsetoption name Clear Hash\ngo depth 4\n",
        1,
    );
    assert!(
        !out.iter().any(|l| l.starts_with("info string error")),
        "{out:?}"
    );
    assert_ne!(bestmove(&out).expect("bestmove"), "0000");
}

#[test]
fn the_new_options_are_advertised() {
    let out = run_until("uci\n", "uciok", 1);
    assert!(
        out.iter()
            .any(|l| l == "option name Move Overhead type spin default 10 min 0 max 5000"),
        "{out:?}"
    );
    assert!(
        out.iter()
            .any(|l| l == "option name Clear Hash type button"),
        "{out:?}"
    );
}

/// Run the engine on `script` (raw bytes) and close stdin straight away, like a piped script.
fn run_piped(script: &[u8]) -> String {
    let mut child = Command::new(env!("CARGO_BIN_EXE_lemonate"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn engine");
    let mut stdin = child.stdin.take().unwrap();
    stdin.write_all(script).unwrap();
    drop(stdin);
    let out = child.wait_with_output().expect("engine output");
    String::from_utf8_lossy(&out.stdout).into_owned()
}

#[test]
fn a_piped_search_still_reports_its_bestmove_at_eof() {
    let out = run_piped(b"position startpos\ngo depth 6\n");
    assert!(
        out.lines().any(|l| l.starts_with("bestmove ")),
        "no bestmove in:\n{out}"
    );
}

#[test]
fn a_line_that_is_not_utf8_does_not_end_the_engine() {
    // 0xE9 is Latin-1 'e-acute' and not valid UTF-8 on its own.
    let out = run_piped(
        b"setoption name BookFile value /tmp/caf\xe9.bin\nisready\nposition startpos\ngo depth 4\n",
    );
    assert!(out.contains("readyok"), "engine quit early:\n{out}");
    assert!(
        out.lines().any(|l| l.starts_with("bestmove ")),
        "no bestmove in:\n{out}"
    );
}

/// An engine driven line by line, for tests where timing between commands matters.
struct Engine {
    child: std::process::Child,
    stdin: std::process::ChildStdin,
    rx: mpsc::Receiver<String>,
}

impl Engine {
    fn start() -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_lemonate"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn engine");
        let stdin = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            use std::io::BufRead;
            for line in std::io::BufReader::new(stdout)
                .lines()
                .map_while(Result::ok)
            {
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        Self { child, stdin, rx }
    }

    fn send(&mut self, line: &str) {
        writeln!(self.stdin, "{line}").unwrap();
        self.stdin.flush().unwrap();
    }

    /// Lines printed until one starts with `marker` (included), or None after `within`.
    fn until(&self, marker: &str, within: Duration) -> Option<Vec<String>> {
        self.until_line(|l| l.starts_with(marker), within)
    }

    /// Lines printed until one satisfies `done` (included), or None after `within`.
    fn until_line(&self, done: impl Fn(&str) -> bool, within: Duration) -> Option<Vec<String>> {
        let deadline = Instant::now() + within;
        let mut lines = Vec::new();
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            let line = self.rx.recv_timeout(left).ok()?;
            let stop = done(&line);
            lines.push(line);
            if stop {
                return Some(lines);
            }
        }
    }

    /// Everything printed before the engine answers `isready`: what it said up to now.
    fn drain(&mut self) -> Vec<String> {
        self.send("isready");
        self.until("readyok", Duration::from_secs(5))
            .expect("no readyok")
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = writeln!(self.stdin, "quit");
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The text after `key` in an info line, up to the next space.
fn info_word<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let mut words = line.split_whitespace();
    words.find(|w| *w == key)?;
    words.next()
}

#[test]
fn multipv_reports_distinct_root_moves_per_depth() {
    let out = run(
        "setoption name MultiPV value 3\nposition startpos\ngo depth 6\n",
        1,
    );
    for depth in 1..=6 {
        let lines: Vec<&String> = out
            .iter()
            .filter(|l| {
                l.starts_with("info depth ") && info_word(l, "depth") == Some(&depth.to_string())
            })
            .collect();
        let ranks: Vec<&str> = lines
            .iter()
            .filter_map(|l| info_word(l, "multipv"))
            .collect();
        assert_eq!(ranks, ["1", "2", "3"], "depth {depth}: {lines:?}");
        let mut firsts: Vec<&str> = lines.iter().filter_map(|l| info_word(l, "pv")).collect();
        firsts.dedup();
        firsts.sort();
        firsts.dedup();
        assert_eq!(
            firsts.len(),
            3,
            "depth {depth}: root moves repeat: {lines:?}"
        );
    }
    // `bestmove` is the first line's move.
    let last_first = out
        .iter()
        .rfind(|l| info_word(l, "multipv") == Some("1"))
        .and_then(|l| info_word(l, "pv"))
        .unwrap();
    assert_eq!(bestmove(&out), Some(last_first), "{out:?}");
}

#[test]
fn multipv_above_the_legal_move_count_reports_every_move() {
    // White king on a1, black king and rooks: the white king has exactly one legal move.
    let out = run(
        "setoption name MultiPV value 5\nposition fen k7/8/8/8/8/8/1r6/K6r w - - 0 1\ngo depth 3\n",
        1,
    );
    let depth3: Vec<&String> = out
        .iter()
        .filter(|l| info_word(l, "depth") == Some("3"))
        .collect();
    assert!(!depth3.is_empty(), "{out:?}");
    assert!(
        depth3.iter().all(|l| info_word(l, "multipv") == Some("1")),
        "{depth3:?}"
    );
}

#[test]
fn multipv_one_prints_no_multipv_field() {
    let out = run("position startpos\ngo depth 4\n", 1);
    assert!(out.iter().all(|l| !l.contains(" multipv ")), "{out:?}");
}

#[test]
fn bestmove_carries_a_ponder_move_from_the_pv() {
    let out = run("position startpos\ngo depth 6\n", 1);
    let line = out.iter().find(|l| l.starts_with("bestmove")).unwrap();
    let words: Vec<&str> = line.split_whitespace().collect();
    assert_eq!(words.len(), 4, "{line}");
    assert_eq!(words[2], "ponder", "{line}");
}

#[test]
fn ponder_waits_for_ponderhit_then_plays_on_the_clock() {
    let mut e = Engine::start();
    e.send("uci");
    e.until("uciok", Duration::from_secs(5)).unwrap();
    e.send("position startpos moves e2e4");
    // A 1 s clock would end a normal search within ~250 ms; pondering ignores it. Wait until
    // the search reports a full second spent, then check that no bestmove came.
    e.send("go ponder wtime 1000 btime 1000");
    let spent = e
        .until_line(
            |l| info_field(l, "time").is_some_and(|t| t >= 1000),
            Duration::from_secs(20),
        )
        .expect("the ponder search ended or went quiet");
    assert!(
        !spent.iter().any(|l| l.starts_with("bestmove")),
        "answered while pondering: {spent:?}"
    );
    assert!(
        !e.drain().iter().any(|l| l.starts_with("bestmove")),
        "answered while pondering"
    );
    let hit = Instant::now();
    e.send("ponderhit");
    let out = e
        .until("bestmove", Duration::from_secs(5))
        .expect("no bestmove after ponderhit");
    assert!(
        hit.elapsed() < Duration::from_secs(1),
        "the clock did not start at ponderhit"
    );
    let mv = bestmove(&out).unwrap();
    assert!(
        matches!(mv.as_bytes()[1], b'7' | b'8'),
        "expected a Black move, got {mv}"
    );
}

#[test]
fn stop_ends_a_ponder_search_with_a_bestmove() {
    let mut e = Engine::start();
    e.send("position startpos");
    e.send("go ponder wtime 1000 btime 1000");
    e.until("info depth", Duration::from_secs(5))
        .expect("the search did not start");
    e.send("stop");
    let out = e
        .until("bestmove", Duration::from_secs(2))
        .expect("no bestmove after stop");
    assert_ne!(bestmove(&out), Some("0000"));
}

#[test]
fn a_ponder_search_that_finishes_early_waits_for_ponderhit() {
    let mut e = Engine::start();
    e.send("position startpos");
    // Depth 2 finishes at once, but a ponder search must not answer before ponderhit.
    e.send("go ponder depth 2 wtime 1000 btime 1000");
    let out = e
        .until("info depth 2", Duration::from_secs(5))
        .expect("depth 2 never finished");
    let mut out = [out, e.drain()].concat();
    // `readyok` can overtake the worker's result by a hair; a second round trip settles it.
    out.extend(e.drain());
    assert!(
        !out.iter().any(|l| l.starts_with("bestmove")),
        "answered while pondering: {out:?}"
    );
    e.send("ponderhit");
    let out = e
        .until("bestmove", Duration::from_secs(2))
        .expect("held result never came");
    assert_ne!(bestmove(&out), Some("0000"));
}

#[test]
fn multipv_and_ponder_are_advertised() {
    let out = run_until("uci\n", "uciok", 1);
    assert!(
        out.iter()
            .any(|l| l == "option name MultiPV type spin default 1 min 1 max 256"),
        "{out:?}"
    );
    assert!(
        out.iter()
            .any(|l| l == "option name Ponder type check default false"),
        "{out:?}"
    );
}

#[test]
fn a_keyword_after_a_valueless_keyword_still_applies() {
    let out = run("position startpos\ngo wtime depth 5\n", 1);
    assert!(
        out.iter()
            .any(|l| l == "info string error: go: wtime needs a value"),
        "{out:?}"
    );
    assert_eq!(info_depths(&out).last(), Some(&5), "{out:?}");
    assert!(bestmove(&out).is_some());
}

#[test]
fn an_increment_without_a_clock_is_reported() {
    // Behaves like a bare `go` (searches until `stop`), but says why the increment did nothing.
    let out = run("position startpos\ngo winc 5000\nstop\n", 1);
    assert!(
        out.iter()
            .any(|l| l.starts_with("info string error: go: winc/binc/movestogo")),
        "{out:?}"
    );
    assert!(bestmove(&out).is_some());
}

#[test]
fn movestogo_zero_still_plays_on_the_clock() {
    let out = run(
        "position startpos\ngo movestogo 0 wtime 1000 btime 1000\n",
        1,
    );
    assert!(
        out.iter()
            .any(|l| l == "info string error: go: movestogo 0 ignored"),
        "{out:?}"
    );
    assert_ne!(bestmove(&out), Some("0000"));
}

// ---- EvalFile ----

/// The shipped net, which the engine embeds, and an old headerless 256-wide one, a different
/// net that this build loads zero-padded.
const EMBEDDED_NET: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/nets/lemonate-1.nnue");
const LEGACY_NET: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/legacy-v1.nnue");

/// Score and node count of the last `info depth` line of a fixed-depth search from the start
/// position: the search's signature, equal only for equal nets.
fn depth_signature(e: &mut Engine, depth: u32) -> (String, u64) {
    // Empty tables: a second search would otherwise start with the first one's.
    e.send("ucinewgame");
    e.send("position startpos");
    e.send(&format!("go depth {depth}"));
    let out = e
        .until("bestmove", Duration::from_secs(60))
        .expect("no bestmove");
    let line = out
        .iter()
        .rfind(|l| l.starts_with("info depth"))
        .unwrap_or_else(|| panic!("no info line in {out:?}"));
    // "score cp 31" or "score mate 5": the two words after `score`.
    let mut words = line.split_whitespace().skip_while(|w| *w != "score");
    let score = format!("{} {}", words.nth(1).unwrap(), words.next().unwrap());
    (score, info_field(line, "nodes").unwrap())
}

/// A temp file with `bytes`, removed when dropped.
struct TempNet(std::path::PathBuf);

impl TempNet {
    fn new(name: &str, bytes: &[u8]) -> Self {
        let path = std::env::temp_dir().join(format!(
            "lemonate-evalfile-{name}-{}.nnue",
            std::process::id()
        ));
        std::fs::write(&path, bytes).unwrap();
        TempNet(path)
    }

    fn path(&self) -> &str {
        self.0.to_str().unwrap()
    }
}

impl Drop for TempNet {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
fn the_eval_file_option_is_advertised() {
    let out = run_until("uci\n", "uciok", 1);
    assert!(
        out.iter()
            .any(|l| l == "option name EvalFile type string default <empty>"),
        "{out:?}"
    );
}

#[test]
fn a_bad_net_file_is_reported_and_the_old_net_is_kept() {
    let mut e = Engine::start();
    let baseline = depth_signature(&mut e, 8);

    let truncated = TempNet::new("truncated", &std::fs::read(EMBEDDED_NET).unwrap()[..1000]);
    let garbage = TempNet::new("garbage", b"not a net at all");
    let empty = TempNet::new("empty", b"");
    let dir = std::env::temp_dir();
    let missing = "/nonexistent/net.nnue";
    for (what, path) in [
        ("truncated", truncated.path()),
        ("garbage", garbage.path()),
        ("empty", empty.path()),
        ("directory", dir.to_str().unwrap()),
        ("missing", missing),
    ] {
        e.send(&format!("setoption name EvalFile value {path}"));
        let out = e.drain();
        let error = out
            .iter()
            .find(|l| l.starts_with("info string error: cannot load net"))
            .unwrap_or_else(|| panic!("{what}: no error in {out:?}"));
        assert!(error.contains(path), "{what}: {error}");
        assert!(
            error.ends_with("keeping the current net"),
            "{what}: {error}"
        );
        assert!(
            !out.iter().any(|l| l.contains("EvalFile: loaded")),
            "{what}: {out:?}"
        );
        assert_eq!(depth_signature(&mut e, 8), baseline, "{what}");
    }
}

#[test]
fn eval_file_loads_a_net_and_an_empty_value_returns_to_the_embedded_one() {
    let mut e = Engine::start();
    let embedded = depth_signature(&mut e, 8);

    e.send(&format!("setoption name EvalFile value {LEGACY_NET}"));
    let out = e.drain();
    assert!(
        out.iter()
            .any(|l| l == &format!("info string EvalFile: loaded '{LEGACY_NET}' (v1, 256 hidden)")),
        "{out:?}"
    );
    let legacy = depth_signature(&mut e, 8);
    assert_ne!(
        legacy, embedded,
        "the legacy net searched like the embedded one"
    );

    // The same file again, after a net that failed to load in between: still the legacy net.
    e.send("setoption name EvalFile value /nonexistent/net.nnue");
    e.drain();
    assert_eq!(depth_signature(&mut e, 8), legacy);

    e.send("setoption name EvalFile value <empty>");
    e.drain();
    assert_eq!(depth_signature(&mut e, 8), embedded);
}

#[test]
fn the_embedded_net_loaded_from_its_file_searches_exactly_like_the_embedded_one() {
    let mut e = Engine::start();
    let embedded = depth_signature(&mut e, 8);
    e.send(&format!("setoption name EvalFile value {EMBEDDED_NET}"));
    let out = e.drain();
    assert!(
        out.iter()
            .any(|l| l.starts_with(&format!("info string EvalFile: loaded '{EMBEDDED_NET}'"))),
        "{out:?}"
    );
    assert_eq!(depth_signature(&mut e, 8), embedded);
}

#[test]
fn a_bad_net_file_does_not_stop_a_search_in_progress() {
    let mut e = Engine::start();
    e.send("position startpos");
    e.send("go infinite");
    e.until("info depth", Duration::from_secs(20))
        .expect("the search printed nothing");
    e.send("setoption name EvalFile value /nonexistent/net.nnue");
    let out = e
        .until("info string error", Duration::from_secs(20))
        .expect("no error reported");
    assert!(!out.iter().any(|l| l.starts_with("bestmove")), "{out:?}");
    e.send("stop");
    let out = e
        .until("bestmove", Duration::from_secs(20))
        .expect("no bestmove after stop");
    assert_ne!(bestmove(&out), Some("0000"), "{out:?}");
}

/// The three numbers after `wdl` on an `info` line, if it has them.
fn wdl_of(line: &str) -> Option<[u32; 3]> {
    let mut words = line.split_whitespace().skip_while(|w| *w != "wdl").skip(1);
    let mut next = || words.next()?.parse().ok();
    Some([next()?, next()?, next()?])
}

#[test]
fn show_wdl_is_listed_and_off_by_default() {
    let out = run_until("uci\n", "uciok", 1);
    assert!(
        out.iter()
            .any(|l| l == "option name UCI_ShowWDL type check default false"),
        "{out:?}"
    );
    let out = run("position startpos\ngo depth 5\n", 1);
    assert!(out.iter().any(|l| l.starts_with("info depth")), "{out:?}");
    assert!(!out.iter().any(|l| l.contains("wdl")), "{out:?}");
}

#[test]
fn show_wdl_adds_per_mille_win_draw_loss_to_every_score() {
    let out = run(
        "setoption name UCI_ShowWDL value true\nposition startpos\ngo depth 6\n",
        1,
    );
    let scored: Vec<&String> = out.iter().filter(|l| l.contains(" score ")).collect();
    assert!(scored.len() >= 4, "{out:?}");
    for line in scored {
        let [w, d, l] = wdl_of(line).unwrap_or_else(|| panic!("no wdl in {line}"));
        assert_eq!(w + d + l, 1000, "{line}");
        // After the score, before the node count.
        let score_at = line.find(" score ").unwrap();
        let wdl_at = line.find(" wdl ").unwrap();
        assert!(
            score_at < wdl_at && wdl_at < line.find(" nodes ").unwrap(),
            "{line}"
        );
    }
    // The opening is level: close to even, mostly not decided.
    let last = out.iter().rfind(|l| l.contains(" wdl ")).unwrap();
    let [w, d, l] = wdl_of(last).unwrap();
    assert!(w.abs_diff(l) < 250 && d > 150, "{last}");
}

#[test]
fn show_wdl_reports_a_mate_as_a_sure_win_and_follows_the_option_off() {
    // Mate in one: the back-rank mate Ra8.
    let fen = "6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1";
    let out = run(
        &format!("setoption name UCI_ShowWDL value true\nposition fen {fen}\ngo depth 4\n"),
        1,
    );
    let mate = out
        .iter()
        .rfind(|l| l.contains("score mate"))
        .unwrap_or_else(|| panic!("{out:?}"));
    assert_eq!(wdl_of(mate), Some([1000, 0, 0]), "{mate}");
    let out = run(
        &format!(
            "setoption name UCI_ShowWDL value true\nsetoption name UCI_ShowWDL value false\n\
             position fen {fen}\ngo depth 4\n"
        ),
        1,
    );
    assert!(!out.iter().any(|l| l.contains("wdl")), "{out:?}");
}

/// King d1 with rooks a1 and g1: both castling moves are legal (king to c1 with the a1 rook to
/// d1, king to g1 with the g1 rook to f1).
const CHESS960_FEN: &str = "3k4/8/8/8/8/8/8/R2K2R1 w GA - 0 1";

/// The same with Black's pieces on the eighth rank: its rooks make g1 unsafe for White, and
/// Black can castle queen side (king to c8, rook a8 to d8).
const CHESS960_BOTH_FEN: &str = "r3k1r1/8/8/8/8/8/8/R2K2R1 w GAga - 0 1";

#[test]
fn uci_lists_the_chess960_option_off_by_default() {
    let out = run_until("uci\n", "uciok", 1);
    assert!(
        out.iter()
            .any(|l| l == "option name UCI_Chess960 type check default false"),
        "{out:?}"
    );
}

#[test]
fn chess960_writes_castling_as_the_king_taking_its_rook() {
    // Restricting the root to one castling move makes it the best move, written both in the
    // bestmove and the principal variation as the king taking its own rook.
    for (castle, normal_step) in [("d1a1", "d1c1"), ("d1g1", "d1e1")] {
        let out = run(
            &format!(
                "setoption name UCI_Chess960 value true\nposition fen {CHESS960_FEN}\n\
                 go depth 3 searchmoves {castle}\n"
            ),
            1,
        );
        assert_eq!(bestmove(&out), Some(castle), "{out:?}");
        assert!(
            out.iter()
                .any(|l| l.starts_with("info depth") && l.contains(&format!(" pv {castle}"))),
            "{out:?}"
        );
        // The king's own step to the square it would castle to is an ordinary move there.
        let out = run(
            &format!(
                "setoption name UCI_Chess960 value true\nposition fen {CHESS960_FEN}\n\
                 go depth 3 searchmoves {normal_step}\n"
            ),
            1,
        );
        assert_eq!(bestmove(&out), Some(normal_step), "{out:?}");
    }
}

#[test]
fn chess960_reads_castling_in_a_move_list() {
    // White castles queen side (d1a1: the king lands on c1, the rook on d1), Black steps, and
    // White moves the rook that castled.
    let out = run(
        &format!(
            "setoption name UCI_Chess960 value true\nposition fen {CHESS960_BOTH_FEN} moves d1a1 e8e7 d1d2\n\
             go depth 2\n"
        ),
        1,
    );
    assert!(
        !out.iter().any(|l| l.starts_with("info string error")),
        "{out:?}"
    );
    assert!(bestmove(&out).is_some_and(|m| m != "0000"), "{out:?}");
    // Black castles queen side (e8a8: the king lands on c8, the rook on d8, giving check) and
    // White's king steps off the file.
    let out = run(
        &format!(
            "setoption name UCI_Chess960 value true\nposition fen {} moves e8a8 d1e1\ngo depth 2\n",
            CHESS960_BOTH_FEN.replacen(" w ", " b ", 1)
        ),
        1,
    );
    assert!(
        !out.iter().any(|l| l.starts_with("info string error")),
        "{out:?}"
    );
    assert!(bestmove(&out).is_some_and(|m| m != "0000"), "{out:?}");
    // King-side castling is not legal there (the g8 rook attacks g1): the move is refused.
    let out = run(
        &format!(
            "setoption name UCI_Chess960 value true\nposition fen {CHESS960_BOTH_FEN} moves d1g1\ngo depth 1\n"
        ),
        1,
    );
    assert!(
        out.iter().any(|l| l.starts_with("info string error")),
        "{out:?}"
    );
    // An ordinary king step to a square it could also castle to.
    let out = run(
        &format!(
            "setoption name UCI_Chess960 value true\nposition fen {CHESS960_FEN} moves d1c1 d8d7 c1d1\ngo depth 1\n"
        ),
        1,
    );
    assert!(
        !out.iter().any(|l| l.starts_with("info string error")),
        "{out:?}"
    );
}

#[test]
fn standard_notation_is_unchanged_without_the_option() {
    let out = run(
        "position startpos moves e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 e1g1\ngo depth 1\n",
        1,
    );
    assert!(
        !out.iter().any(|l| l.starts_with("info string error")),
        "{out:?}"
    );
    // A castling move still goes out as the king's two-square step.
    let out = run(
        "position fen r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1\ngo depth 2 searchmoves e1g1\n",
        1,
    );
    assert_eq!(bestmove(&out), Some("e1g1"), "{out:?}");
    // In Chess960 notation the same move is the king taking the rook, and e1g1 is illegal.
    let out = run(
        "setoption name UCI_Chess960 value true\nposition startpos moves e2e4 e7e5 g1f3 b8c6 \
         f1c4 g8f6 e1g1\ngo depth 1\n",
        1,
    );
    assert!(
        out.iter().any(|l| l.starts_with("info string error")),
        "{out:?}"
    );
    let out = run(
        "setoption name UCI_Chess960 value true\nposition fen r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1\n\
         go depth 2 searchmoves e1h1\n",
        1,
    );
    assert_eq!(bestmove(&out), Some("e1h1"), "{out:?}");
}

/// A `SyzygyPath` with no tables in it (missing directory, empty value) is reported or ignored, never an error: the engine
/// plays on without probing.
#[test]
fn a_syzygy_path_with_no_tables_still_plays() {
    let out = run(
        "setoption name SyzygyPath value /nonexistent/syzygy\nposition startpos\ngo depth 3\n",
        1,
    );
    assert!(
        out.iter()
            .any(|l| l.starts_with("info string Syzygy: 0 WDL and 0 DTZ tables")),
        "{out:?}"
    );
    assert!(bestmove(&out).is_some(), "{out:?}");
    let out = run(
        "setoption name SyzygyPath value <empty>\nposition startpos\ngo depth 3\n",
        1,
    );
    assert!(bestmove(&out).is_some(), "{out:?}");
}
