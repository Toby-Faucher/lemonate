//! Rescores lemonate's own training positions with Stockfish, as score-only records.
//!
//! ```text
//! relabel-stockfish --stockfish PATH --out DIR [--nodes 5000 | --depth N] [--threads 4] [--rate 1.0] [--rate-from 0] [--seed 1]
//!     [--cp-scale 0.94] [--max-score 4000] [--hash 16] [--keep-tactical] [--shuffle] [--limit N]
//!     [--keep-result] [--orig-out DIR] INPUT...
//! ```
//!
//! Any UCI engine will do, `PATH` need not be Stockfish: `--stockfish target/release/lemonate
//! --depth 14 --cp-scale 1 --keep-result --orig-out DIR` relabels a sample with lemonate's own deeper search and
//! keeps the game results (see "Deeper labels on a sample" in `research/nnue/README.md`).
//!
//! `INPUT` is a chunk file or a directory of `chunk-*.bin` files (symlinks are followed) in the
//! 32-byte format of `lemonate::nnue::data`. Per input file the tool writes `DIR/NAME.bin` holding
//! the sampled positions it could label, as `RESULT_NONE` records (like `import-lichess-evals`):
//! the trainer fits them on the score alone, with the labels of an engine that is not lemonate on
//! exactly the positions lemonate searches. The board, game id and king squares are copied; the
//! score and result are replaced (`--keep-result` keeps the result).
//!
//! The record has no side to move, castling rights, en passant square or move counters (it is
//! side-to-move relative: the side to move is "White"). Stockfish is given the board as White to
//! move with no castling rights and no en passant square, which is the same position for the net.
//! Per position, as the Lichess importer does, the tool drops: a side to move in check, dead
//! drawn material, a best move that captures or promotes (unless `--keep-tactical`), and a mate
//! score; the remaining scores are `round(cp * cp_scale)` clamped to +-`max_score`.
//!
//! `--rate` keeps a position with that probability, decided by a hash of (`--seed`, file name,
//! position index), so a run is repeatable and files are independent; `--rate-from F` keeps only the positions whose hash
//! is also above F, so a run at `--rate 0.7 --rate-from 0.35` adds exactly the positions an earlier `--rate 0.35` run
//! lacks (the samples nest). An input file is skipped
//! when its output already exists, and outputs are written as `.tmp` and renamed, so an
//! interrupted run resumes. `--threads` Stockfish processes run side by side (one search thread
//! each); a progress line every 30 s gives positions per second.
//!
//! Stockfish's search with a node limit is deterministic for one process and one sequence of
//! positions; the transposition table carries over between positions, so a label can differ
//! slightly with the order the positions are asked in.

use lemonate::nnue::data::{ChessBoard, RECORD_SIZE, RESULT_NONE};
use lemonate::{Board, PieceType, Square};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

const USAGE: &str = "usage: relabel-stockfish --stockfish PATH --out DIR [--nodes 5000] [--threads 4] \
[--rate 1.0] [--rate-from 0] [--seed 1] [--cp-scale 0.94] [--max-score 4000] [--hash 16] [--keep-tactical] [--shuffle] [--limit N] \
[--depth N] [--keep-result] [--orig-out DIR] INPUT...";

#[derive(Debug, Clone, PartialEq)]
struct Config {
    stockfish: PathBuf,
    out: PathBuf,
    nodes: u64,
    threads: usize,
    rate: f64,
    /// Positions below this fraction of the hash were labelled by an earlier run at `--rate` equal to it: skip them.
    rate_from: f64,
    seed: u64,
    cp_scale: f64,
    max_score: i16,
    hash: u32,
    keep_tactical: bool,
    /// Visit the input files in a seeded random order, so a run that is stopped early holds a uniform sample of every source.
    shuffle: bool,
    /// Stop taking new input files after this many positions have been labelled (0: no limit).
    limit: u64,
    /// Search to this depth instead of `nodes` (0: use `nodes`).
    depth: u32,
    /// Keep each record's game result instead of making it a score-only record.
    keep_result: bool,
    /// Also write the unchanged records of the positions that were labelled, under the same names.
    orig_out: Option<PathBuf>,
    inputs: Vec<PathBuf>,
}

fn parse_from(args: &[String]) -> Result<Config, String> {
    let mut cfg = Config {
        stockfish: PathBuf::new(),
        out: PathBuf::new(),
        nodes: 5000,
        threads: 4,
        rate: 1.0,
        rate_from: 0.0,
        seed: 1,
        cp_scale: 0.94,
        max_score: 4000,
        hash: 16,
        keep_tactical: false,
        shuffle: false,
        limit: 0,
        depth: 0,
        keep_result: false,
        orig_out: None,
        inputs: Vec::new(),
    };
    let mut nodes_given = false;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let mut val = |name: &str| -> Result<String, String> {
            i += 1;
            args.get(i)
                .cloned()
                .ok_or_else(|| format!("{name} needs a value\n{USAGE}"))
        };
        let num = |name: &str, s: String| -> Result<f64, String> {
            s.parse::<f64>()
                .map_err(|_| format!("{name}: '{s}' is not a number"))
        };
        match a {
            "--stockfish" | "--engine" => cfg.stockfish = val(a)?.into(),
            "--out" => cfg.out = val(a)?.into(),
            "--nodes" => {
                cfg.nodes = num(a, val(a)?)? as u64;
                nodes_given = true;
            }
            "--threads" => cfg.threads = num(a, val(a)?)? as usize,
            "--rate" => cfg.rate = num(a, val(a)?)?,
            "--rate-from" => cfg.rate_from = num(a, val(a)?)?,
            "--seed" => cfg.seed = num(a, val(a)?)? as u64,
            "--cp-scale" => cfg.cp_scale = num(a, val(a)?)?,
            "--max-score" => cfg.max_score = num(a, val(a)?)? as i16,
            "--hash" => cfg.hash = num(a, val(a)?)? as u32,
            "--limit" => cfg.limit = num(a, val(a)?)? as u64,
            "--depth" => cfg.depth = num(a, val(a)?)? as u32,
            "--orig-out" => cfg.orig_out = Some(val(a)?.into()),
            "--keep-result" => cfg.keep_result = true,
            "--keep-tactical" => cfg.keep_tactical = true,
            "--shuffle" => cfg.shuffle = true,
            s if s.starts_with("--") => return Err(format!("unknown option {s}\n{USAGE}")),
            s => cfg.inputs.push(s.into()),
        }
        i += 1;
    }
    if cfg.stockfish.as_os_str().is_empty()
        || cfg.out.as_os_str().is_empty()
        || cfg.inputs.is_empty()
    {
        return Err(USAGE.into());
    }
    if (cfg.nodes == 0 && cfg.depth == 0)
        || cfg.threads == 0
        || !(cfg.rate > 0.0 && cfg.rate <= 1.0)
        || !(cfg.rate_from >= 0.0 && cfg.rate_from < cfg.rate)
    {
        return Err(format!(
            "--nodes and --threads must be positive, --rate in (0, 1] and --rate-from in [0, --rate)\n{USAGE}"
        ));
    }
    if nodes_given && cfg.depth > 0 {
        return Err(format!(
            "--depth and --nodes are two ways to limit the search; give one\n{USAGE}"
        ));
    }
    Ok(cfg)
}

impl Config {
    /// The `go` limit of a search: `depth N` when `--depth` was given, else `nodes N`.
    fn limit_text(&self) -> String {
        if self.depth > 0 {
            format!("depth {}", self.depth)
        } else {
            format!("nodes {}", self.nodes)
        }
    }
}

/// The placement field plus ` w - - 0 1` for a record, read as White (the side to move) to move.
fn fen_of(cb: &ChessBoard) -> String {
    let mut grid = [None::<u8>; 64];
    for (pc, sq) in cb.pieces() {
        grid[usize::from(sq)] = Some(pc);
    }
    let mut out = String::new();
    for rank in (0..8).rev() {
        let mut empty = 0;
        for file in 0..8 {
            match grid[rank * 8 + file] {
                None => empty += 1,
                Some(pc) => {
                    if empty > 0 {
                        out += &empty.to_string();
                        empty = 0;
                    }
                    let c = b"pnbrqk"[usize::from(pc & 7)] as char;
                    out.push(if pc >> 3 == 0 {
                        c.to_ascii_uppercase()
                    } else {
                        c
                    });
                }
            }
        }
        if empty > 0 {
            out += &empty.to_string();
        }
        if rank > 0 {
            out.push('/');
        }
    }
    out + " w - - 0 1"
}

/// Whether UCI move `m` captures or promotes on `board` (see `import-lichess-evals`).
fn is_tactical(board: &Board, m: &str) -> Option<bool> {
    if !(4..=5).contains(&m.len()) || !m.is_ascii() {
        return None;
    }
    let from = Square::from_algebraic(&m[0..2]).ok()?;
    let to = Square::from_algebraic(&m[2..4]).ok()?;
    let mover = board.piece_at(from)?;
    if mover.color != board.side_to_move() {
        return None;
    }
    if m.len() == 5 {
        return Some(true);
    }
    Some(match board.piece_at(to) {
        Some(p) => p.color != mover.color,
        None => mover.piece_type == PieceType::Pawn && from.file() != to.file(),
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Score {
    Cp(i32),
    Mate(i32),
}

/// The score of an `info` line (`score cp N` / `score mate N`), unless it is a bound.
fn parse_info_score(line: &str) -> Option<Score> {
    let toks: Vec<&str> = line.split_whitespace().collect();
    if toks.first() != Some(&"info") {
        return None;
    }
    let i = toks.iter().position(|&t| t == "score")?;
    let v: i32 = toks.get(i + 2)?.parse().ok()?;
    if matches!(toks.get(i + 3), Some(&"lowerbound") | Some(&"upperbound")) {
        return None;
    }
    match *toks.get(i + 1)? {
        "cp" => Some(Score::Cp(v)),
        "mate" => Some(Score::Mate(v)),
        _ => None,
    }
}

struct Sf {
    child: Child,
    stdin: ChildStdin,
    out: BufReader<ChildStdout>,
}

impl Sf {
    fn start(cfg: &Config) -> Result<Sf, String> {
        let mut child = Command::new(&cfg.stockfish)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("cannot start {}: {e}", cfg.stockfish.display()))?;
        let stdin = child.stdin.take().unwrap();
        let out = BufReader::new(child.stdout.take().unwrap());
        let mut sf = Sf { child, stdin, out };
        sf.send(&format!(
            "uci\nsetoption name Threads value 1\nsetoption name Hash value {}\nisready",
            cfg.hash
        ))?;
        sf.wait_for("readyok")?;
        Ok(sf)
    }

    fn send(&mut self, s: &str) -> Result<(), String> {
        writeln!(self.stdin, "{s}")
            .and_then(|_| self.stdin.flush())
            .map_err(|e| format!("stockfish write: {e}"))
    }

    fn wait_for(&mut self, prefix: &str) -> Result<(), String> {
        let mut line = String::new();
        loop {
            line.clear();
            if self
                .out
                .read_line(&mut line)
                .map_err(|e| format!("stockfish read: {e}"))?
                == 0
            {
                return Err("stockfish exited".into());
            }
            if line.starts_with(prefix) {
                return Ok(());
            }
        }
    }

    /// (score, best move) of a `go` search of `fen` with `limit` (`nodes N` or `depth N`).
    fn search(&mut self, fen: &str, limit: &str) -> Result<(Option<Score>, String), String> {
        self.send(&format!("position fen {fen}\ngo {limit}"))?;
        let mut line = String::new();
        let mut score = None;
        loop {
            line.clear();
            if self
                .out
                .read_line(&mut line)
                .map_err(|e| format!("stockfish read: {e}"))?
                == 0
            {
                return Err("stockfish exited".into());
            }
            if let Some(rest) = line.strip_prefix("bestmove ") {
                let best = rest.split_whitespace().next().unwrap_or("").to_string();
                return Ok((score, best));
            }
            if let Some(s) = parse_info_score(&line) {
                score = Some(s);
            }
        }
    }
}

impl Drop for Sf {
    fn drop(&mut self) {
        let _ = self.send("quit");
        let _ = self.child.wait();
    }
}

fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn name_hash(name: &str) -> u64 {
    name.bytes().fold(0xCBF2_9CE4_8422_2325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01B3)
    })
}

/// Whether position `idx` of file `name` is in the band `[from, rate)` of the seeded hash: a run at `--rate 0.7 --rate-from
/// 0.35` labels exactly the positions a run at `--rate 0.7` would add to one at `--rate 0.35`, so samples nest and
/// extending one never labels a position twice.
fn sampled_between(seed: u64, name: &str, idx: u64, from: f64, rate: f64) -> bool {
    let h = mix(seed ^ mix(name_hash(name)) ^ idx.wrapping_mul(0xD6E8_FEB8_6659_FD93));
    let u = (h >> 11) as f64;
    let full = (1u64 << 53) as f64;
    u >= from * full && (rate >= 1.0 || u < rate * full)
}

#[derive(Default)]
struct Counts {
    read: AtomicU64,
    labelled: AtomicU64,
    bad_record: AtomicU64,
    in_check: AtomicU64,
    dead_draw: AtomicU64,
    tactical: AtomicU64,
    mate: AtomicU64,
    no_score: AtomicU64,
    files_done: AtomicU64,
}

enum Skip {
    BadRecord,
    InCheck,
    DeadDraw,
    Tactical,
    Mate,
    NoScore,
}

/// Labels one record, or says why not.
fn label(cfg: &Config, sf: &mut Sf, cb: &ChessBoard) -> Result<Result<ChessBoard, Skip>, String> {
    if cb.validate().is_err() {
        return Ok(Err(Skip::BadRecord));
    }
    let fen = fen_of(cb);
    let Ok(board) = Board::from_fen(&fen) else {
        return Ok(Err(Skip::BadRecord));
    };
    if board.is_in_check() {
        return Ok(Err(Skip::InCheck));
    }
    if board.is_insufficient_material() {
        return Ok(Err(Skip::DeadDraw));
    }
    let (score, best) = sf.search(&fen, &cfg.limit_text())?;
    let Some(score) = score else {
        return Ok(Err(Skip::NoScore));
    };
    let Score::Cp(cp) = score else {
        return Ok(Err(Skip::Mate));
    };
    if !cfg.keep_tactical && is_tactical(&board, &best).unwrap_or(true) {
        return Ok(Err(Skip::Tactical));
    }
    let max = f64::from(cfg.max_score);
    let s = (f64::from(cp) * cfg.cp_scale).round().clamp(-max, max) as i16;
    Ok(Ok(ChessBoard {
        score: s,
        result: if cfg.keep_result {
            cb.result
        } else {
            RESULT_NONE
        },
        ..*cb
    }))
}

fn input_files(inputs: &[PathBuf]) -> Result<Vec<PathBuf>, String> {
    let mut files = Vec::new();
    for p in inputs {
        if p.is_dir() {
            let mut v: Vec<PathBuf> = std::fs::read_dir(p)
                .map_err(|e| format!("{}: {e}", p.display()))?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|f| {
                    f.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with("chunk-") && n.ends_with(".bin"))
                })
                .collect();
            v.sort();
            files.extend(v);
        } else {
            files.push(p.clone());
        }
    }
    Ok(files)
}

/// `PARENT__FILE.bin`: the directory name keeps files of different sources apart.
fn out_name(p: &Path) -> String {
    let file = p.file_name().and_then(|n| n.to_str()).unwrap_or("x.bin");
    let parent = p
        .parent()
        .and_then(|d| d.file_name())
        .and_then(|n| n.to_str())
        .unwrap_or("");
    format!("{parent}__{file}")
}

fn process_file(cfg: &Config, sf: &mut Sf, path: &Path, counts: &Counts) -> Result<(), String> {
    let name = out_name(path);
    let dest = cfg.out.join(&name);
    if dest.exists() {
        return Ok(());
    }
    let tmp = cfg.out.join(format!("{name}.tmp"));
    let mut data = Vec::new();
    File::open(path)
        .and_then(|mut f| f.read_to_end(&mut data))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if data.len() % RECORD_SIZE != 0 {
        return Err(format!(
            "{}: size {} is not a multiple of {RECORD_SIZE}",
            path.display(),
            data.len()
        ));
    }
    let mut w = BufWriter::new(File::create(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?);
    // The unchanged records of the labelled positions, for a paired comparison.
    let orig = match &cfg.orig_out {
        Some(dir) => {
            let tmp = dir.join(format!("{name}.tmp"));
            let w =
                BufWriter::new(File::create(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?);
            Some((w, tmp, dir.join(&name)))
        }
        None => None,
    };
    let mut orig = orig;
    for (idx, rec) in data.as_chunks::<RECORD_SIZE>().0.iter().enumerate() {
        if !sampled_between(cfg.seed, &name, idx as u64, cfg.rate_from, cfg.rate) {
            continue;
        }
        counts.read.fetch_add(1, Ordering::Relaxed);
        let cb = ChessBoard::from_bytes(rec);
        match label(cfg, sf, &cb)? {
            Ok(out) => {
                w.write_all(&out.to_bytes())
                    .map_err(|e| format!("{}: {e}", tmp.display()))?;
                if let Some((ow, otmp, _)) = orig.as_mut() {
                    ow.write_all(rec)
                        .map_err(|e| format!("{}: {e}", otmp.display()))?;
                }
                counts.labelled.fetch_add(1, Ordering::Relaxed);
            }
            Err(skip) => {
                let c = match skip {
                    Skip::BadRecord => &counts.bad_record,
                    Skip::InCheck => &counts.in_check,
                    Skip::DeadDraw => &counts.dead_draw,
                    Skip::Tactical => &counts.tactical,
                    Skip::Mate => &counts.mate,
                    Skip::NoScore => &counts.no_score,
                };
                c.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    w.flush().map_err(|e| format!("{}: {e}", tmp.display()))?;
    drop(w);
    // The originals first: an output that exists means its originals do too, so a resumed run
    // never skips a file whose pair is missing.
    if let Some((mut ow, otmp, odest)) = orig {
        ow.flush().map_err(|e| format!("{}: {e}", otmp.display()))?;
        drop(ow);
        std::fs::rename(&otmp, &odest).map_err(|e| format!("rename {}: {e}", otmp.display()))?;
    }
    std::fs::rename(&tmp, &dest).map_err(|e| format!("rename {}: {e}", tmp.display()))?;
    counts.files_done.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

fn summary(counts: &Counts, secs: f64) -> String {
    let g = |c: &AtomicU64| c.load(Ordering::Relaxed);
    format!(
        "files {} | sampled {} | labelled {} ({:.0}/s) | skipped: bad record {}, in check {}, dead draw {}, tactical {}, mate {}, no score {}",
        g(&counts.files_done),
        g(&counts.read),
        g(&counts.labelled),
        g(&counts.labelled) as f64 / secs.max(1e-9),
        g(&counts.bad_record),
        g(&counts.in_check),
        g(&counts.dead_draw),
        g(&counts.tactical),
        g(&counts.mate),
        g(&counts.no_score)
    )
}

fn run(cfg: &Config) -> Result<Counts, String> {
    std::fs::create_dir_all(&cfg.out).map_err(|e| format!("{}: {e}", cfg.out.display()))?;
    if let Some(dir) = &cfg.orig_out {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let mut files = input_files(&cfg.inputs)?;
    if cfg.shuffle {
        files.sort_by_key(|p| mix(cfg.seed ^ name_hash(&p.to_string_lossy())));
    }
    let todo: Vec<&PathBuf> = files
        .iter()
        .filter(|p| !cfg.out.join(out_name(p)).exists())
        .collect();
    eprintln!(
        "{} input files, {} still to do, {} threads, go {}",
        files.len(),
        todo.len(),
        cfg.threads,
        cfg.limit_text()
    );
    let counts = Counts::default();
    let next = AtomicUsize::new(0);
    let start = Instant::now();
    let failed = std::sync::Mutex::new(None::<String>);
    std::thread::scope(|s| {
        for _ in 0..cfg.threads {
            s.spawn(|| {
                let mut sf = match Sf::start(cfg) {
                    Ok(sf) => sf,
                    Err(e) => {
                        *failed.lock().unwrap() = Some(e);
                        return;
                    }
                };
                loop {
                    if failed.lock().unwrap().is_some() {
                        return;
                    }
                    if cfg.limit > 0 && counts.labelled.load(Ordering::Relaxed) >= cfg.limit {
                        return;
                    }
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(path) = todo.get(i) else { return };
                    if let Err(e) = process_file(cfg, &mut sf, path, &counts) {
                        *failed.lock().unwrap() = Some(e);
                        return;
                    }
                }
            });
        }
        s.spawn(|| {
            let mut last = Instant::now();
            while next.load(Ordering::Relaxed) < todo.len() + cfg.threads
                && failed.lock().unwrap().is_none()
            {
                std::thread::sleep(Duration::from_secs(1));
                if last.elapsed() >= Duration::from_secs(30) {
                    eprintln!(
                        "{} {}",
                        fmt_elapsed(start.elapsed()),
                        summary(&counts, start.elapsed().as_secs_f64())
                    );
                    last = Instant::now();
                }
                if counts.files_done.load(Ordering::Relaxed) as usize >= todo.len() {
                    break;
                }
            }
        });
    });
    eprintln!(
        "{} {}",
        fmt_elapsed(start.elapsed()),
        summary(&counts, start.elapsed().as_secs_f64())
    );
    match failed.into_inner().unwrap() {
        Some(e) => Err(e),
        None => Ok(counts),
    }
}

fn fmt_elapsed(d: Duration) -> String {
    let s = d.as_secs();
    format!("[{}:{:02}:{:02}]", s / 3600, s / 60 % 60, s % 60)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cfg = match parse_from(&args) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    };
    if let Err(e) = run(&cfg) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fen_roundtrip(fen: &str, expect: &str) {
        let b = Board::from_fen(fen).unwrap();
        let cb = ChessBoard::from_board(&b, 0, 1);
        assert_eq!(fen_of(&cb), expect);
        // and the FEN is a position the engine reads, with the same pieces
        let b2 = Board::from_fen(&fen_of(&cb)).unwrap();
        assert_eq!(ChessBoard::from_board(&b2, 0, 1).occ, cb.occ);
    }

    #[test]
    fn fen_is_the_record_read_as_white_to_move() {
        fen_roundtrip(
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1",
        );
        // Black to move: the board is mirrored and the colours swapped, so the mover is "White"
        fen_roundtrip(
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
            "rnbqkbnr/pppp1ppp/8/4p3/8/8/PPPPPPPP/RNBQKBNR w - - 0 1",
        );
    }

    #[test]
    fn info_scores_skip_bounds_and_read_mates() {
        assert_eq!(
            parse_info_score("info depth 9 seldepth 12 score cp 34 nodes 5000 pv e2e4"),
            Some(Score::Cp(34))
        );
        assert_eq!(
            parse_info_score("info depth 9 score cp -34 lowerbound nodes 1"),
            None
        );
        assert_eq!(
            parse_info_score("info depth 9 score mate -3 nodes 1"),
            Some(Score::Mate(-3))
        );
        assert_eq!(
            parse_info_score("info string NNUE evaluation using nn.nnue"),
            None
        );
        assert_eq!(parse_info_score("bestmove e2e4"), None);
    }

    #[test]
    fn sampling_is_repeatable_and_near_the_rate() {
        let n = (0..100_000)
            .filter(|&i| sampled_between(7, "a.bin", i, 0.0, 0.25))
            .count();
        assert!((24_000..26_000).contains(&n), "{n}");
        assert_eq!(
            sampled_between(7, "a.bin", 5, 0.0, 0.25),
            sampled_between(7, "a.bin", 5, 0.0, 0.25)
        );
        assert!(sampled_between(7, "a.bin", 5, 0.0, 1.0));
        let m = (0..100_000)
            .filter(|&i| {
                sampled_between(7, "b.bin", i, 0.0, 0.25)
                    == sampled_between(7, "a.bin", i, 0.0, 0.25)
            })
            .count();
        assert!(m < 70_000, "files are not independent: {m}");
    }

    #[test]
    fn a_rate_band_adds_exactly_the_positions_a_lower_rate_lacks() {
        let n = 200_000;
        let low = |i: u64| sampled_between(9, "c.bin", i, 0.0, 0.35);
        let band = |i: u64| sampled_between(9, "c.bin", i, 0.35, 0.7);
        let high = |i: u64| sampled_between(9, "c.bin", i, 0.0, 0.7);
        let (mut both, mut union_ne_high) = (0, 0);
        for i in 0..n {
            both += u64::from(low(i) && band(i));
            union_ne_high += u64::from((low(i) || band(i)) != high(i));
        }
        assert_eq!(
            (both, union_ne_high),
            (0, 0),
            "the two samples overlap or do not add up to the larger one"
        );
        let nb = (0..n).filter(|&i| band(i)).count();
        assert!((68_000..72_000).contains(&nb), "{nb}");
        assert!((0..n).all(|i| sampled_between(9, "c.bin", i, 0.0, 0.35) == low(i)));
    }

    #[test]
    fn tactical_moves_are_captures_promotions_and_en_passant() {
        let b = Board::from_fen("4k3/P7/8/3pP3/8/8/8/R3K2r w - d6 0 1").unwrap();
        assert_eq!(is_tactical(&b, "e5d6"), Some(true));
        assert_eq!(is_tactical(&b, "a7a8q"), Some(true));
        assert_eq!(is_tactical(&b, "a1h1"), Some(true));
        assert_eq!(is_tactical(&b, "e1d1"), Some(false));
        assert_eq!(is_tactical(&b, "e8e7"), None);
    }

    #[test]
    fn options_are_parsed_and_checked() {
        let a = |s: &str| s.split_whitespace().map(String::from).collect::<Vec<_>>();
        let c = parse_from(&a(
            "--stockfish sf --out o --nodes 2000 --threads 3 --rate 0.5 x y",
        ))
        .unwrap();
        assert_eq!((c.nodes, c.threads, c.inputs.len()), (2000, 3, 2));
        assert_eq!(c.limit_text(), "nodes 2000");
        // the old behaviour is the default: nodes, score-only records, no originals
        assert_eq!((c.depth, c.keep_result, c.orig_out), (0, false, None));
        let d = parse_from(&a(
            "--engine lem --out o --depth 14 --keep-result --orig-out p x",
        ))
        .unwrap();
        assert_eq!(d.stockfish, PathBuf::from("lem"));
        assert_eq!(d.limit_text(), "depth 14");
        assert_eq!((d.keep_result, d.orig_out), (true, Some("p".into())));
        let e = parse_from(&a("--stockfish sf --out o --nodes 100 --depth 9 x")).unwrap_err();
        assert!(e.contains("--depth and --nodes"), "{e}");
        let e = parse_from(&a("--stockfish sf --out o")).unwrap_err();
        assert!(e.starts_with("usage:"), "{e}");
        let e = parse_from(&a("--stockfish sf --out o --rate 0 x")).unwrap_err();
        assert!(e.contains("--rate in (0, 1]"), "{e}");
        let c = parse_from(&a("--stockfish sf --out o --rate 0.7 --rate-from 0.35 x")).unwrap();
        assert_eq!((c.rate, c.rate_from), (0.7, 0.35));
        let e =
            parse_from(&a("--stockfish sf --out o --rate 0.35 --rate-from 0.35 x")).unwrap_err();
        assert!(e.contains("--rate-from in [0, --rate)"), "{e}");
        let e = parse_from(&a("--stockfish sf --out o --bogus x")).unwrap_err();
        assert!(e.contains("unknown option --bogus"), "{e}");
    }

    /// A shell script that speaks just enough UCI: a mate score for a position whose FEN starts with
    /// `4k3`, otherwise `cp 17` (after a `cp 23 lowerbound` line that must be ignored) and the quiet
    /// best move e1d1. It stands in for Stockfish, so the test runs everywhere; the real Stockfish was
    /// checked by hand (PR text).
    const FAKE_UCI: &str = r#"#!/bin/sh
fen=
while read -r line; do
  case "$line" in
    uci) echo "id name fake"; echo uciok;;
    isready) echo readyok;;
    "position fen "*) fen=${line#position fen };;
    "go "*)
      cp=17
      case "$line" in "go depth "*) cp=40;; esac
      case "$fen" in
        4k3*) echo "info depth 3 score mate 3 nodes 10"; echo "bestmove e1d1";;
        *) echo "info depth 3 score cp $cp nodes 10 pv e1d1"
           echo "info depth 4 score cp 23 lowerbound nodes 12"
           echo "bestmove e1d1";;
      esac;;
    quit) exit 0;;
  esac
done
"#;

    #[test]
    fn labels_a_file_through_a_uci_engine() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("relabel-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("in")).unwrap();
        let sf = dir.join("fake-uci.sh");
        std::fs::write(&sf, FAKE_UCI).unwrap();
        std::fs::set_permissions(&sf, std::fs::Permissions::from_mode(0o755)).unwrap();
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 2 3",
            "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1",
        ];
        let mut bytes = Vec::new();
        for f in fens {
            let cb = ChessBoard::from_board(&Board::from_fen(f).unwrap(), 12345, 1);
            bytes.extend_from_slice(&cb.to_bytes());
        }
        std::fs::write(dir.join("in/chunk-0.bin"), &bytes).unwrap();
        let cfg = parse_from(&[
            "--stockfish".into(),
            sf.display().to_string(),
            "--out".into(),
            dir.join("out").display().to_string(),
            "--threads".into(),
            "1".into(),
            dir.join("in").display().to_string(),
        ])
        .unwrap();
        let counts = run(&cfg).unwrap();
        assert_eq!(counts.read.load(Ordering::Relaxed), 3);
        assert_eq!(counts.labelled.load(Ordering::Relaxed), 2);
        assert_eq!(counts.mate.load(Ordering::Relaxed), 1);
        let out = std::fs::read(dir.join("out/in__chunk-0.bin")).unwrap();
        let (recs, rest) = out.as_chunks::<RECORD_SIZE>();
        assert!(rest.is_empty());
        assert_eq!(recs.len(), 2);
        for rec in recs {
            let cb = ChessBoard::from_bytes(rec);
            // round(17 * 0.94); the `lowerbound` line is not the score
            assert_eq!((cb.score, cb.result), (16, RESULT_NONE));
            assert_eq!(cb.validate(), Ok(()));
        }
        // a second run finds the output and does nothing
        let again = run(&cfg).unwrap();
        assert_eq!(again.read.load(Ordering::Relaxed), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn deeper_relabel_keeps_results_and_writes_the_unchanged_pairs() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("relabel-depth-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("in")).unwrap();
        let sf = dir.join("fake-uci.sh");
        std::fs::write(&sf, FAKE_UCI).unwrap();
        std::fs::set_permissions(&sf, std::fs::Permissions::from_mode(0o755)).unwrap();
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1",
            "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 2 3",
        ];
        let mut inputs = Vec::new();
        let mut bytes = Vec::new();
        for (i, f) in fens.iter().enumerate() {
            // score 5, game result 2 (a win for the side to move): both must survive or not as asked
            let cb = ChessBoard::from_board(&Board::from_fen(f).unwrap(), 5, 2);
            assert_eq!(cb.result, 2, "{i}");
            inputs.push(cb);
            bytes.extend_from_slice(&cb.to_bytes());
        }
        std::fs::write(dir.join("in/chunk-0.bin"), &bytes).unwrap();
        let cfg = parse_from(&[
            "--stockfish".into(),
            sf.display().to_string(),
            "--out".into(),
            dir.join("out").display().to_string(),
            "--orig-out".into(),
            dir.join("orig").display().to_string(),
            "--depth".into(),
            "9".into(),
            "--cp-scale".into(),
            "1".into(),
            "--keep-result".into(),
            "--threads".into(),
            "1".into(),
            dir.join("in").display().to_string(),
        ])
        .unwrap();
        let counts = run(&cfg).unwrap();
        assert_eq!(counts.labelled.load(Ordering::Relaxed), 2);
        assert_eq!(counts.mate.load(Ordering::Relaxed), 1);
        let read = |p: &str| {
            let bytes = std::fs::read(dir.join(p)).unwrap();
            let (recs, rest) = bytes.as_chunks::<RECORD_SIZE>();
            assert!(rest.is_empty(), "{p}");
            recs.iter().map(ChessBoard::from_bytes).collect::<Vec<_>>()
        };
        let relabelled = read("out/in__chunk-0.bin");
        let originals = read("orig/in__chunk-0.bin");
        // the labelled positions are the first and the third; the mate one is in neither file
        assert_eq!(originals, vec![inputs[0], inputs[2]]);
        assert_eq!(relabelled.len(), 2);
        for (new, old) in relabelled.iter().zip(&originals) {
            // `go depth` got the depth engine's score (40, unscaled); the result is kept
            assert_eq!((new.score, new.result), (40, 2));
            assert_eq!(
                ChessBoard {
                    score: old.score,
                    ..*new
                },
                *old
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
