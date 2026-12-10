//! relay: play Lemonate against a chess.com bot by copying moves by hand.
//!
//! You type the bot's move as chess.com shows it, Lemonate thinks, and the relay prints the
//! reply for you to play on chess.com. It never talks to chess.com: no browser, no network.
//! See the "Playing a chess.com bot" section of readme.md.

mod game;

use game::{Game, PgnInfo, pgn, piece_name, replay_pgn};
use lemonate::Color;
use lemonate::uci::{move_to_uci, parse_uci_move};
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const USAGE: &str = "\
usage: relay [--movetime MS | --depth N] [--threads N] [--hash MB] [--engine PATH]
             [--color white|black] [--bot NAME] [--out DIR]
       relay --check FILE.pgn

  --movetime MS   Lemonate's thinking time per move in milliseconds (default 2000)
  --depth N       search to a fixed depth instead (repeatable games, for tests)
  --threads N     engine threads (default 1)
  --hash MB       engine hash table size (default 64)
  --engine PATH   the Lemonate binary (default: `lemonate` next to this program)
  --color C       Lemonate's colour; asked at start when left out
  --bot NAME      the chess.com bot's name for the PGN; asked at start when left out
  --out DIR       where the PGN goes (default games/relay)
  --check FILE    replay a saved PGN, check every move is legal, and exit";

struct Options {
    movetime: u64,
    depth: Option<u64>,
    threads: u32,
    hash: u32,
    engine: Option<PathBuf>,
    color: Option<Color>,
    bot: Option<String>,
    out: PathBuf,
    check: Option<PathBuf>,
}

fn parse_color(s: &str) -> Option<Color> {
    match s.trim().to_ascii_lowercase().as_str() {
        "w" | "white" => Some(Color::White),
        "b" | "black" => Some(Color::Black),
        _ => None,
    }
}

fn parse_args() -> Result<Options, String> {
    let mut o = Options {
        movetime: 2000,
        depth: None,
        threads: 1,
        hash: 64,
        engine: None,
        color: None,
        bot: None,
        out: PathBuf::from("games/relay"),
        check: None,
    };
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        if flag == "-h" || flag == "--help" {
            println!("{USAGE}");
            std::process::exit(0);
        }
        let value = args.next().ok_or_else(|| format!("{flag} needs a value"))?;
        let num = |v: &str| {
            v.parse::<u64>()
                .map_err(|_| format!("{flag}: not a number: {v}"))
        };
        match flag.as_str() {
            "--movetime" => o.movetime = num(&value)?.max(1),
            "--depth" => o.depth = Some(num(&value)?.clamp(1, 64)),
            "--threads" => o.threads = num(&value)?.clamp(1, 256) as u32,
            "--hash" => o.hash = num(&value)?.clamp(1, 4096) as u32,
            "--engine" => o.engine = Some(PathBuf::from(value)),
            "--color" => o.color = Some(parse_color(&value).ok_or("--color: white or black")?),
            "--bot" => o.bot = Some(value),
            "--out" => o.out = PathBuf::from(value),
            "--check" => o.check = Some(PathBuf::from(value)),
            _ => return Err(format!("unknown option {flag}")),
        }
    }
    Ok(o)
}

/// The Lemonate binary run as a UCI subprocess.
struct Engine {
    child: Child,
    stdin: ChildStdin,
    lines: Receiver<String>,
}

impl Engine {
    fn start(path: &Path, threads: u32, hash: u32) -> Result<Engine, String> {
        let mut child = Command::new(path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("cannot start the engine {}: {e}", path.display()))?;
        let stdin = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        let (tx, lines) = mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        let mut e = Engine {
            child,
            stdin,
            lines,
        };
        e.send("uci")?;
        e.wait_for("uciok", Duration::from_secs(10))?;
        e.send(&format!("setoption name Threads value {threads}"))?;
        e.send(&format!("setoption name Hash value {hash}"))?;
        e.send("ucinewgame")?;
        e.send("isready")?;
        e.wait_for("readyok", Duration::from_secs(30))?;
        Ok(e)
    }

    fn send(&mut self, cmd: &str) -> Result<(), String> {
        writeln!(self.stdin, "{cmd}")
            .and_then(|_| self.stdin.flush())
            .map_err(|e| format!("engine went away: {e}"))
    }

    fn wait_for(&mut self, prefix: &str, timeout: Duration) -> Result<String, String> {
        loop {
            match self.lines.recv_timeout(timeout) {
                Ok(line) if line.starts_with(prefix) => return Ok(line),
                Ok(_) => {}
                Err(_) => return Err(format!("engine did not answer with {prefix}")),
            }
        }
    }

    /// Searches the game's position; returns the best move in UCI and the last score seen.
    fn think(&mut self, game: &Game, go: &str) -> Result<(String, Option<String>), String> {
        let moves = game.uci_moves();
        let pos = if moves.is_empty() {
            "position startpos".to_string()
        } else {
            format!("position startpos moves {}", moves.join(" "))
        };
        self.send(&pos)?;
        self.send(go)?;
        let timeout = Duration::from_secs(600);
        let mut score = None;
        loop {
            let line = self
                .lines
                .recv_timeout(timeout)
                .map_err(|_| "engine did not reply with a move".to_string())?;
            if line.starts_with("info") {
                if let Some(s) = score_of(&line) {
                    score = Some(s);
                }
            } else if let Some(rest) = line.strip_prefix("bestmove ") {
                let mv = rest.split_whitespace().next().unwrap_or("").to_string();
                return Ok((mv, score));
            }
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.send("quit");
        let _ = self.child.wait();
    }
}

/// The score in an info line, from Lemonate's side: "+0.35" or "mate in 3" / "mated in 2".
fn score_of(line: &str) -> Option<String> {
    let mut it = line.split_whitespace();
    while let Some(t) = it.next() {
        if t == "score" {
            let kind = it.next()?;
            let n: i64 = it.next()?.parse().ok()?;
            return Some(match kind {
                "cp" => format!("{:+.2}", n as f64 / 100.0),
                "mate" if n > 0 => format!("mate in {n}"),
                "mate" => format!("getting mated in {}", -n),
                _ => return None,
            });
        }
    }
    None
}

/// Today's UTC date as YYYY.MM.DD and a YYYYMMDD-HHMMSS stamp for file names.
fn now_stamps() -> (String, String) {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs()) as i64;
    let (days, rem) = (secs.div_euclid(86400), secs.rem_euclid(86400));
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    (
        format!("{y:04}.{m:02}.{d:02}"),
        format!(
            "{y:04}{m:02}{d:02}-{:02}{:02}{:02}",
            rem / 3600,
            rem / 60 % 60,
            rem % 60
        ),
    )
}

/// Reads one line; None at end of input.
fn read_line(prompt: &str) -> Option<String> {
    print!("{prompt}");
    io::stdout().flush().ok();
    let mut s = String::new();
    match io::stdin().lock().read_line(&mut s) {
        Ok(0) | Err(_) => None,
        Ok(_) => Some(s.trim().to_string()),
    }
}

fn save_pgn(
    opts: &Options,
    game: &Game,
    color: Color,
    bot: &str,
    result: &str,
    termination: Option<&str>,
) {
    let (date, stamp) = now_stamps();
    let text = pgn(
        game,
        &PgnInfo {
            date: &date,
            engine_color: color,
            bot_name: bot,
            result,
            termination,
        },
    );
    let slug: String = bot
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    let path = opts.out.join(format!("{stamp}-{slug}.pgn"));
    let written = std::fs::create_dir_all(&opts.out).and_then(|_| std::fs::write(&path, &text));
    match written {
        Ok(()) => println!("\nPGN saved: {}", path.display()),
        Err(e) => println!("\nCould not save {}: {e}\n\n{text}", path.display()),
    }
}

fn print_help() {
    println!(
        "Type the bot's move as chess.com shows it (Nf3, exd5, O-O, e8=Q+) or in UCI (g1f3).\n\
         Commands: undo (take back the last move pair), board, fen, moves, help,\n\
         quit [1-0|0-1|1/2-1/2]  (save the PGN; give a result if the game ended off the board)"
    );
}

fn main() {
    let opts = match parse_args() {
        Ok(o) => o,
        Err(e) => {
            eprintln!("relay: {e}\n\n{USAGE}");
            std::process::exit(2);
        }
    };
    if let Some(path) = &opts.check {
        let checked = std::fs::read_to_string(path)
            .map_err(|e| e.to_string())
            .and_then(|text| replay_pgn(&text));
        match checked {
            Ok(game) => {
                println!("{}: {} legal plies", path.display(), game.moves().len());
                println!("final position: {}", game.fen());
                return;
            }
            Err(e) => {
                eprintln!("{}: {e}", path.display());
                std::process::exit(1);
            }
        }
    }
    let engine_path = opts.engine.clone().unwrap_or_else(|| {
        std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.join("lemonate")))
            .unwrap_or_else(|| PathBuf::from("lemonate"))
    });

    println!("Lemonate relay. Copy moves by hand; this program never touches chess.com.\n");

    let color = match opts.color {
        Some(c) => c,
        None => loop {
            let Some(s) = read_line("Which colour is Lemonate playing? [w/b] ") else {
                return;
            };
            if let Some(c) = parse_color(&s) {
                break c;
            }
            println!("Please type w or b.");
        },
    };
    let bot = match &opts.bot {
        Some(b) => b.clone(),
        None => {
            let Some(s) = read_line("Bot name (e.g. Martin): ") else {
                return;
            };
            if s.is_empty() {
                "unknown".to_string()
            } else {
                s
            }
        }
    };

    let mut engine = match Engine::start(&engine_path, opts.threads, opts.hash) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("relay: {e}\nBuild it first: cargo build --release, or pass --engine PATH");
            std::process::exit(1);
        }
    };
    let (go, limit) = match opts.depth {
        Some(d) => (format!("go depth {d}"), format!("depth {d}")),
        None => (
            format!("go movetime {}", opts.movetime),
            format!("{} ms", opts.movetime),
        ),
    };
    let side = if color == Color::White {
        "White"
    } else {
        "Black"
    };
    println!("\nLemonate is {side} against {bot}, {limit} per move.");
    print_help();

    let flip = color == Color::Black;
    let mut game = Game::new();
    loop {
        if let Some(outcome) = game.outcome() {
            println!("\n*** {} ***", outcome.describe());
            println!("{}", game.ascii(flip));
            save_pgn(
                &opts,
                &game,
                color,
                &bot,
                outcome.result(),
                Some(outcome.describe()),
            );
            return;
        }

        if game.side_to_move() == color {
            println!("\nLemonate is thinking ({limit})...");
            let (uci, score) = match engine.think(&game, &go) {
                Ok(r) => r,
                Err(e) => {
                    println!("relay: {e}");
                    save_pgn(&opts, &game, color, &bot, "*", None);
                    std::process::exit(1);
                }
            };
            let Some(mv) = parse_uci_move(&uci, &game.legal_moves()) else {
                println!("relay: the engine sent an illegal move {uci:?}");
                save_pgn(&opts, &game, color, &bot, "*", None);
                std::process::exit(1);
            };
            let number = game.fullmove();
            let dots = if color == Color::White { "." } else { "..." };
            let san = game.play(mv);
            let bar = "=".repeat(44);
            println!("\n{bar}");
            println!("   PLAY:   {number}{dots} {san}");
            println!(
                "           {} {} -> {}   ({})",
                piece_name(mv.piece.piece_type),
                mv.from.to_algebraic(),
                mv.to.to_algebraic(),
                move_to_uci(&mv)
            );
            if let Some(s) = score {
                println!("           eval {s}");
            }
            println!("{bar}");
            continue;
        }

        let dots = if color == Color::White { "..." } else { "." };
        let prompt = format!("\nBot's move {}{dots} ", game.fullmove());
        let Some(input) = read_line(&prompt) else {
            save_pgn(&opts, &game, color, &bot, "*", None);
            return;
        };
        let mut words = input.split_whitespace();
        match words.next().unwrap_or("") {
            "" => {}
            "help" | "?" => print_help(),
            "board" => println!("\n{}", game.ascii(flip)),
            "fen" => println!("{}", game.fen()),
            "moves" => println!("{}", game.san_moves().join(" ")),
            "undo" => {
                let n = game.undo(2);
                if n == 0 {
                    println!("Nothing to undo.");
                } else {
                    println!("Took back {n} half-move(s). Position now:\n");
                    println!("{}", game.ascii(flip));
                    if game.side_to_move() == color {
                        println!("Lemonate is to move and will think again.");
                    }
                }
            }
            "quit" | "exit" => {
                let result = match words.next() {
                    None => "*",
                    Some(r @ ("1-0" | "0-1" | "1/2-1/2" | "*")) => r,
                    Some(r) => {
                        println!("Unknown result {r}; use 1-0, 0-1, 1/2-1/2 or nothing.");
                        continue;
                    }
                };
                save_pgn(&opts, &game, color, &bot, result, None);
                return;
            }
            _ => match game.parse_move(&input) {
                Ok(mv) => {
                    let san = game.play(mv);
                    println!("Bot played {san}.");
                }
                Err(e) => println!("Not accepted: {e}. Try again (board shows the position)."),
            },
        }
    }
}
