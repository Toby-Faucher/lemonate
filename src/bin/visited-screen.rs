//! A cheap screen for NNUE nets: how well does a net's evaluation fit positions that lemonate's
//! search really reaches in games, judged by the game results and by a strong reference?
//!
//! The fixed validation file (self-play labels) ranks nets differently from the SPRT: net 12 had
//! a worse validation loss than net 11d and played +25 Elo better. This tool builds a second test
//! set from played games and scores nets on it, so only nets that look good there need games.
//!
//! ```text
//! visited-screen sample --out FILE.bin [--per-game 8] [--seed 1] [--min-ply 4] PGN...   (- reads stdin)
//! visited-screen score [--threads 2] --data FILE.bin [--data FILE.bin ...] NET.nnue...
//! visited-screen evals --data FILE.bin NET.nnue      (one evaluation per record, in centipawns)
//! visited-screen correlate --elo ELO.tsv --scores LABEL=SCORES.tsv ... [--baseline LABEL.metric]
//!     [--draws 20000] [--seed 1] [--pair-gap 15]
//! ```
//!
//! 1. `sample` replays PGN games (SAN with fastchess comments such as `{+1.04/15 0.9s}`) and
//!    writes some positions per game as 32-byte `ChessBoard` records (`lemonate::nnue::data`):
//!    the score is the search score the engine that moved printed in its comment, the result is
//!    the game result, the game number is in the record. Positions in check, mate scores and
//!    repeats of a board already written are left out. Which games to read is up to you: games
//!    of lemonate against another engine (the external A/B runs) are the positions its search
//!    has to evaluate in real play.
//! 2. Label them with a stronger reference using `relabel-stockfish` (keeps the result with
//!    `--keep-result`, writes a score-only copy of each position it could label).
//! 3. `score` prints one line per net (tab separated) for each data file: fit to the game
//!    result (`ll_result`, log-loss of sigmoid(eval / 400)), to the labels (`mse_label`, squared
//!    error of the win probability; `rho_label`, Spearman rank correlation), and the trainer's
//!    own `val` and `val_result`, so the same command reads the old validation file.
//! 4. `correlate` compares each metric with the measured Elo of the nets (see
//!    `research/nnue/visited-screen.md`).
//!
//! Evaluation is `Network::evaluate`, the engine's own quantised net on the board of the record
//! read as White to move, so the numbers are what the engine would evaluate (not the trainer's
//! float net). A net's width must fit the build: build with `--features hidden-640` to read
//! every net of width 640 or less.

use lemonate::nnue::Network;
use lemonate::nnue::data::{ChessBoard, RECORD_SIZE};
use lemonate::{Board, Color, Move, MoveType, PieceType, Square};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

const USAGE: &str = "usage:
  visited-screen sample --out FILE.bin [--per-game 8] [--seed 1] [--min-ply 4] PGN...   (- reads stdin)
  visited-screen score [--threads 2] --data FILE.bin [--data FILE.bin ...] NET.nnue...
  visited-screen evals --data FILE.bin NET.nnue
  visited-screen correlate --elo ELO.tsv --scores LABEL=SCORES.tsv ... [--baseline LABEL.metric] [--draws 20000] [--seed 1] [--pair-gap 15]";

/// Scale of the net's output: win probability = sigmoid(centipawns / SCALE).
const SCALE: f64 = 400.0;
/// Share of the game result in the trainer's blended target (its `--wdl` default).
const WDL: f64 = 0.25;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("sample") => sample_cmd(&args[1..]),
        Some("score") => score_cmd(&args[1..]),
        Some("evals") => evals_cmd(&args[1..]),
        Some("correlate") => correlate_cmd(&args[1..]),
        _ => Err(USAGE.to_string()),
    };
    if let Err(e) = result {
        eprintln!("{e}");
        std::process::exit(2);
    }
}

fn splitmix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

// ---------------------------------------------------------------- PGN

/// The score a PGN comment such as `+1.04/15 0.932s` or `-M3/9 0.1s` gives for a move.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CommentScore {
    Cp(i16),
    Mate,
}

fn parse_comment(comment: &str) -> Option<CommentScore> {
    let word = comment.split_whitespace().next()?;
    let value = word.split('/').next()?;
    if value.contains('M') {
        return Some(CommentScore::Mate);
    }
    let pawns: f64 = value.parse().ok()?;
    if !pawns.is_finite() {
        return None;
    }
    Some(CommentScore::Cp(
        (pawns * 100.0).round().clamp(-30000.0, 30000.0) as i16,
    ))
}

/// One move of a game as written: the SAN and the comment's score, if it has one.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SanMove {
    san: String,
    score: Option<CommentScore>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PgnGame {
    /// The start position (`[FEN]`), `None` for the standard one.
    fen: Option<String>,
    /// 0 for a Black win, 1 for a draw, 2 for a White win; `None` for an unfinished game.
    white_result: Option<u8>,
    moves: Vec<SanMove>,
}

fn is_result_token(t: &str) -> bool {
    matches!(t, "1-0" | "0-1" | "1/2-1/2" | "*")
}

/// The move tokens of PGN movetext, each with the score in the comment that follows it.
fn movetext(text: &str) -> Vec<SanMove> {
    let mut out: Vec<SanMove> = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        if c.is_ascii_whitespace() {
            i += 1;
        } else if c == b'{' {
            let end = text[i..].find('}').map_or(text.len(), |e| i + e);
            if let Some(last) = out.last_mut()
                && last.score.is_none()
            {
                last.score = parse_comment(&text[i + 1..end]);
            }
            i = (end + 1).min(text.len());
        } else {
            let start = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'{' {
                i += 1;
            }
            let token = &text[start..i];
            if is_result_token(token) || token.starts_with('$') {
                continue;
            }
            // "12." or "12..." before a move, possibly glued to it ("12.Nf3").
            let san = token
                .trim_start_matches(|ch: char| ch.is_ascii_digit())
                .trim_start_matches('.');
            if !san.is_empty() {
                out.push(SanMove {
                    san: san.to_string(),
                    score: None,
                });
            }
        }
    }
    out
}

/// Split PGN text into games (a game starts at an `[Event` line) and parse each.
fn parse_pgn(text: &str) -> Vec<PgnGame> {
    let mut chunks: Vec<Vec<&str>> = Vec::new();
    for line in text.lines() {
        if line.starts_with("[Event ") || chunks.is_empty() {
            chunks.push(Vec::new());
        }
        if let Some(chunk) = chunks.last_mut() {
            chunk.push(line);
        }
    }
    chunks
        .into_iter()
        .map(|lines| {
            let mut fen = None;
            let mut white_result = None;
            let mut body = String::new();
            for line in lines {
                if let Some(tag) = line.strip_prefix('[') {
                    let (name, rest) = tag.split_once(' ').unwrap_or((tag, ""));
                    let value = rest.trim().trim_end_matches(']').trim_matches('"');
                    match name {
                        "FEN" => fen = Some(value.to_string()),
                        "Result" => {
                            white_result = match value {
                                "1-0" => Some(2),
                                "1/2-1/2" => Some(1),
                                "0-1" => Some(0),
                                _ => None,
                            }
                        }
                        _ => {}
                    }
                } else {
                    body.push_str(line);
                    body.push('\n');
                }
            }
            PgnGame {
                fen,
                white_result,
                moves: movetext(&body),
            }
        })
        .collect()
}

/// The legal move that `san` (standard algebraic notation) names on `board`.
fn parse_san(board: &mut Board, san: &str) -> Result<Move, String> {
    let core = san.trim_end_matches(['+', '#', '!', '?']);
    let legal = board.generate_legal_moves();
    let bad = || format!("move {san:?} is not legal here");
    if matches!(core, "O-O" | "0-0" | "O-O-O" | "0-0-0") {
        let to_file = if core.len() == 3 { 6 } else { 2 };
        return legal
            .into_iter()
            .find(|m| m.move_type == MoveType::Castle && m.to.file() == to_file)
            .ok_or_else(bad);
    }
    let mut chars: Vec<char> = core.chars().collect();
    let mut promotion = None;
    if let Some(p) = chars.iter().position(|&c| c == '=') {
        promotion = chars.get(p + 1).copied();
        chars.truncate(p);
    } else if chars.len() >= 3
        && "QRBN".contains(chars[chars.len() - 1])
        && chars[chars.len() - 2].is_ascii_digit()
    {
        promotion = chars.pop();
    }
    let promotion = match promotion {
        None => None,
        Some('Q') => Some(PieceType::Queen),
        Some('R') => Some(PieceType::Rook),
        Some('B') => Some(PieceType::Bishop),
        Some('N') => Some(PieceType::Knight),
        Some(_) => return Err(bad()),
    };
    let piece = match chars.first() {
        Some('N') => PieceType::Knight,
        Some('B') => PieceType::Bishop,
        Some('R') => PieceType::Rook,
        Some('Q') => PieceType::Queen,
        Some('K') => PieceType::King,
        Some('a'..='h') => PieceType::Pawn,
        _ => return Err(bad()),
    };
    if piece != PieceType::Pawn {
        chars.remove(0);
    }
    chars.retain(|&c| c != 'x');
    if chars.len() < 2 {
        return Err(bad());
    }
    let dest: String = chars[chars.len() - 2..].iter().collect();
    let to = Square::from_algebraic(&dest).map_err(|_| bad())?;
    let from_file = chars[..chars.len() - 2]
        .iter()
        .find(|c| ('a'..='h').contains(c))
        .map(|&c| c as u8 - b'a');
    let from_rank = chars[..chars.len() - 2]
        .iter()
        .find(|c| ('1'..='8').contains(c))
        .map(|&c| c as u8 - b'1');
    let mut found = legal.into_iter().filter(|m| {
        m.piece.piece_type == piece
            && m.to == to
            && from_file.is_none_or(|f| m.from.file() == f)
            && from_rank.is_none_or(|r| m.from.rank() == r)
            && match (m.move_type, promotion) {
                (MoveType::Castle, _) => false,
                (MoveType::Promotion(p), Some(q)) => p == q,
                (MoveType::Promotion(_), None) | (_, Some(_)) => false,
                _ => true,
            }
    });
    match (found.next(), found.next()) {
        (Some(m), None) => Ok(m),
        (None, _) => Err(bad()),
        (Some(_), Some(_)) => Err(format!("move {san:?} is ambiguous here")),
    }
}

// ---------------------------------------------------------------- sample

#[derive(Debug, Clone, PartialEq)]
struct SampleConfig {
    out: PathBuf,
    per_game: usize,
    seed: u64,
    min_ply: usize,
    inputs: Vec<String>,
}

fn flag_value<'a>(it: &mut std::slice::Iter<'a, String>, flag: &str) -> Result<&'a str, String> {
    it.next()
        .map(String::as_str)
        .ok_or_else(|| format!("{flag} needs a value\n{USAGE}"))
}

fn parse_num<T: std::str::FromStr>(s: &str, flag: &str) -> Result<T, String> {
    s.parse()
        .map_err(|_| format!("{flag} {s:?} is not a valid number"))
}

fn parse_sample(args: &[String]) -> Result<SampleConfig, String> {
    let mut cfg = SampleConfig {
        out: PathBuf::new(),
        per_game: 8,
        seed: 1,
        min_ply: 4,
        inputs: Vec::new(),
    };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--out" => cfg.out = PathBuf::from(flag_value(&mut it, a)?),
            "--per-game" => cfg.per_game = parse_num(flag_value(&mut it, a)?, a)?,
            "--seed" => cfg.seed = parse_num(flag_value(&mut it, a)?, a)?,
            "--min-ply" => cfg.min_ply = parse_num(flag_value(&mut it, a)?, a)?,
            s if s.starts_with("--") => return Err(format!("unknown option {s}\n{USAGE}")),
            _ => cfg.inputs.push(a.clone()),
        }
    }
    if cfg.out.as_os_str().is_empty() || cfg.inputs.is_empty() {
        return Err(USAGE.to_string());
    }
    if cfg.per_game == 0 {
        return Err("--per-game must be at least 1".to_string());
    }
    Ok(cfg)
}

#[derive(Debug, Default, PartialEq, Eq)]
struct SampleStats {
    games: usize,
    skipped_games: usize,
    positions: usize,
}

/// Replay `game` and pick up to `cfg.per_game` positions before its moves, by a seeded hash of
/// (seed, game number, ply). A position is left out when the side to move is in check, the move
/// played from it has no score or a mate score, or it comes before `cfg.min_ply`. Errors name
/// the first move that does not replay.
fn game_positions(
    cfg: &SampleConfig,
    game_no: u64,
    game: &PgnGame,
) -> Result<Vec<ChessBoard>, String> {
    let result = game.white_result.ok_or("the game has no result")?;
    let mut board = match &game.fen {
        Some(fen) => Board::from_fen(fen).map_err(|e| format!("bad FEN: {e:?}"))?,
        None => Board::starting_position(),
    };
    let mut picked: Vec<(u64, usize, ChessBoard)> = Vec::new();
    for (ply, m) in game.moves.iter().enumerate() {
        if ply >= cfg.min_ply
            && !board.is_in_check()
            && let Some(CommentScore::Cp(score)) = m.score
        {
            let stm_result = if board.side_to_move() == Color::White {
                result
            } else {
                2 - result
            };
            let mut cb = ChessBoard::from_board(&board, score, stm_result);
            cb.set_game_id(game_no);
            let key =
                splitmix(cfg.seed ^ splitmix(game_no) ^ (ply as u64).wrapping_mul(0x2545_F491));
            picked.push((key, ply, cb));
        }
        let mv = parse_san(&mut board, &m.san).map_err(|e| format!("ply {}: {e}", ply + 1))?;
        if !board.make_move(mv) {
            return Err(format!("ply {}: move {:?} is illegal", ply + 1, m.san));
        }
    }
    picked.sort_by_key(|(key, ..)| *key);
    picked.truncate(cfg.per_game);
    picked.sort_by_key(|(_, ply, _)| *ply);
    Ok(picked.into_iter().map(|(.., cb)| cb).collect())
}

fn sample_cmd(args: &[String]) -> Result<(), String> {
    let cfg = parse_sample(args)?;
    let mut out =
        BufWriter::new(File::create(&cfg.out).map_err(|e| format!("{}: {e}", cfg.out.display()))?);
    let mut seen: HashSet<u64> = HashSet::new();
    let mut stats = SampleStats::default();
    let mut game_no = 0u64;
    for input in &cfg.inputs {
        let mut text = String::new();
        if input == "-" {
            std::io::stdin()
                .read_to_string(&mut text)
                .map_err(|e| format!("stdin: {e}"))?;
        } else {
            text = std::fs::read_to_string(input).map_err(|e| format!("{input}: {e}"))?;
        }
        for game in parse_pgn(&text) {
            game_no += 1;
            stats.games += 1;
            match game_positions(&cfg, game_no, &game) {
                Ok(positions) => {
                    for cb in positions {
                        if seen.insert(cb.board_key()) {
                            out.write_all(&cb.to_bytes())
                                .map_err(|e| format!("{}: {e}", cfg.out.display()))?;
                            stats.positions += 1;
                        }
                    }
                }
                Err(e) => {
                    stats.skipped_games += 1;
                    eprintln!("{input}: game {game_no} skipped: {e}");
                }
            }
        }
    }
    out.flush()
        .map_err(|e| format!("{}: {e}", cfg.out.display()))?;
    eprintln!(
        "{} games read, {} skipped, {} positions written to {}",
        stats.games,
        stats.skipped_games,
        stats.positions,
        cfg.out.display()
    );
    Ok(())
}

// ---------------------------------------------------------------- score

fn read_records(path: &Path) -> Result<Vec<ChessBoard>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if bytes.len() % RECORD_SIZE != 0 {
        return Err(format!(
            "{}: {} bytes is not a whole number of {RECORD_SIZE}-byte records",
            path.display(),
            bytes.len()
        ));
    }
    let (chunks, _) = bytes.as_chunks::<RECORD_SIZE>();
    let records: Vec<ChessBoard> = chunks.iter().map(ChessBoard::from_bytes).collect();
    for (i, cb) in records.iter().enumerate() {
        cb.validate()
            .map_err(|e| format!("{}: record {i}: {e}", path.display()))?;
    }
    Ok(records)
}

/// The record's placement as a FEN read as White (the side to move) to move, no castling rights.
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

/// Net outputs in centipawns for the side to move, one row per net, one column per record.
fn evaluate_all(
    nets: &[Box<Network>],
    records: &[ChessBoard],
    threads: usize,
) -> Result<Vec<Vec<i32>>, String> {
    let per = records.len().div_ceil(threads.max(1)).max(1);
    let parts: Vec<Result<Vec<Vec<i32>>, String>> = std::thread::scope(|s| {
        let handles: Vec<_> = records
            .chunks(per)
            .map(|chunk| {
                s.spawn(move || {
                    let mut rows = vec![Vec::with_capacity(chunk.len()); nets.len()];
                    for cb in chunk {
                        let board = Board::from_fen_unchecked(&fen_of(cb))
                            .map_err(|e| format!("bad record: {e:?}"))?;
                        for (row, net) in rows.iter_mut().zip(nets) {
                            row.push(net.evaluate(&board));
                        }
                    }
                    Ok(rows)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err("worker panicked".to_string()))
            })
            .collect()
    });
    let mut all = vec![Vec::with_capacity(records.len()); nets.len()];
    for part in parts {
        for (row, mut piece) in all.iter_mut().zip(part?) {
            row.append(&mut piece);
        }
    }
    Ok(all)
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Log-loss of `sigmoid(scale * eval / SCALE)` against the result (0, 0.5 or 1), per record.
fn result_log_losses(evals: &[i32], records: &[ChessBoard], scale: f64) -> Vec<f64> {
    evals
        .iter()
        .zip(records)
        .filter(|(_, cb)| cb.has_result())
        .map(|(&e, cb)| {
            let p = sigmoid(scale * f64::from(e) / SCALE).clamp(1e-9, 1.0 - 1e-9);
            let r = f64::from(cb.result) / 2.0;
            -(r * p.ln() + (1.0 - r) * (1.0 - p).ln())
        })
        .collect()
}

fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        f64::NAN
    } else {
        xs.iter().sum::<f64>() / xs.len() as f64
    }
}

/// The scale `a` that minimises the mean result log-loss of `sigmoid(a * eval / SCALE)`: the loss
/// is convex in `a`, so a golden-section search finds it.
fn best_scale(evals: &[i32], records: &[ChessBoard]) -> (f64, f64) {
    let loss = |a: f64| mean(&result_log_losses(evals, records, a));
    let (mut lo, mut hi) = (0.05f64, 6.0f64);
    let phi = (5f64.sqrt() - 1.0) / 2.0;
    let (mut x1, mut x2) = (hi - phi * (hi - lo), lo + phi * (hi - lo));
    let (mut f1, mut f2) = (loss(x1), loss(x2));
    for _ in 0..40 {
        if f1 < f2 {
            hi = x2;
            x2 = x1;
            f2 = f1;
            x1 = hi - phi * (hi - lo);
            f1 = loss(x1);
        } else {
            lo = x1;
            x1 = x2;
            f1 = f2;
            x2 = lo + phi * (hi - lo);
            f2 = loss(x2);
        }
    }
    let a = (lo + hi) / 2.0;
    (a, loss(a))
}

/// Ranks of `xs` from 1, ties share the mean of their ranks.
fn ranks(xs: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..xs.len()).collect();
    order.sort_by(|&a, &b| xs[a].total_cmp(&xs[b]));
    let mut out = vec![0.0; xs.len()];
    let mut i = 0;
    while i < order.len() {
        let mut j = i;
        while j + 1 < order.len() && xs[order[j + 1]] == xs[order[i]] {
            j += 1;
        }
        let rank = (i + j) as f64 / 2.0 + 1.0;
        for &k in &order[i..=j] {
            out[k] = rank;
        }
        i = j + 1;
    }
    out
}

fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let (ma, mb) = (mean(a), mean(b));
    let (mut cov, mut va, mut vb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        cov += (x - ma) * (y - mb);
        va += (x - ma) * (x - ma);
        vb += (y - mb) * (y - mb);
    }
    cov / (va * vb).sqrt()
}

/// Spearman rank correlation (Pearson on the tie-averaged ranks); NaN when one side is constant.
fn spearman(a: &[f64], b: &[f64]) -> f64 {
    pearson(&ranks(a), &ranks(b))
}

/// Standard error of the mean of per-record values `xs`, clustering the records by game
/// (`ids`): records of one game are not independent.
fn cluster_se(xs: &[f64], ids: &[u32]) -> f64 {
    let mut groups: HashMap<u32, (f64, f64)> = HashMap::new();
    for (&x, &id) in xs.iter().zip(ids) {
        let g = groups.entry(id).or_insert((0.0, 0.0));
        g.0 += x;
        g.1 += 1.0;
    }
    let total: f64 = groups.values().map(|g| g.1).sum();
    let m = groups.values().map(|g| g.0).sum::<f64>() / total;
    let g_count = groups.len() as f64;
    if g_count < 2.0 {
        return f64::NAN;
    }
    let ss: f64 = groups.values().map(|g| (g.0 - m * g.1).powi(2)).sum();
    (g_count / (g_count - 1.0) * ss).sqrt() / total
}

/// One net's scores on one data file.
#[derive(Debug, Clone, PartialEq)]
struct Scores {
    n: usize,
    n_result: usize,
    /// The trainer's validation loss: squared error of the win probability against the blended
    /// target (the label and the result, `WDL` of the result).
    val: f64,
    /// The trainer's `val_result`: squared error against the result alone.
    val_result: f64,
    /// Log-loss against the result at the net's own scale (400).
    ll_result: f64,
    /// The same at the best single scale for this net on this data, and that scale.
    ll_cal: f64,
    cal_scale: f64,
    /// Squared error of the win probability against the label's, and the Spearman correlation of
    /// the net's evaluation with the label.
    mse_label: f64,
    rho_label: f64,
}

fn score_net(evals: &[i32], records: &[ChessBoard]) -> Scores {
    let (mut blend, mut result, mut label, mut n_result) = (0.0, 0.0, 0.0, 0usize);
    for (&e, cb) in evals.iter().zip(records) {
        let p = sigmoid(f64::from(e) / SCALE);
        let l = sigmoid(f64::from(cb.score) / SCALE);
        label += (p - l).powi(2);
        if cb.has_result() {
            let r = f64::from(cb.result) / 2.0;
            blend += (p - ((1.0 - WDL) * l + WDL * r)).powi(2);
            result += (p - r).powi(2);
            n_result += 1;
        } else {
            blend += (p - l).powi(2);
        }
    }
    let n = records.len();
    let (cal_scale, ll_cal) = best_scale(evals, records);
    let e: Vec<f64> = evals.iter().map(|&e| f64::from(e)).collect();
    let s: Vec<f64> = records.iter().map(|cb| f64::from(cb.score)).collect();
    Scores {
        n,
        n_result,
        val: blend / n as f64,
        val_result: result / n_result as f64,
        ll_result: mean(&result_log_losses(evals, records, 1.0)),
        ll_cal,
        cal_scale,
        mse_label: label / n as f64,
        rho_label: spearman(&e, &s),
    }
}

const SCORE_HEADER: &str = "net\tn\tn_result\tcal_scale\tval_lo\tval_result_lo\tll_result_lo\tll_cal_lo\tmse_label_lo\trho_label_hi\tdll_result\tdll_se";

fn load_net(path: &Path) -> Result<Box<Network>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Network::from_bytes(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

/// `evals`: the engine's evaluation of every record, one per line, to check another program's
/// arithmetic against (`research/nnue/gpu/test_train.py`).
fn evals_cmd(args: &[String]) -> Result<(), String> {
    let [flag, data, net] = args else {
        return Err(USAGE.to_string());
    };
    if flag != "--data" {
        return Err(USAGE.to_string());
    }
    let records = read_records(Path::new(data))?;
    let rows = evaluate_all(&[load_net(Path::new(net))?], &records, 1)?;
    let mut out = BufWriter::new(std::io::stdout().lock());
    for eval in &rows[0] {
        writeln!(out, "{eval}").map_err(|e| e.to_string())?;
    }
    out.flush().map_err(|e| e.to_string())
}

fn score_cmd(args: &[String]) -> Result<(), String> {
    let (mut threads, mut data, mut nets) = (2usize, Vec::new(), Vec::new());
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--threads" => threads = parse_num(flag_value(&mut it, a)?, a)?,
            "--data" => data.push(PathBuf::from(flag_value(&mut it, a)?)),
            s if s.starts_with("--") => return Err(format!("unknown option {s}\n{USAGE}")),
            _ => nets.push(PathBuf::from(a)),
        }
    }
    if data.is_empty() || nets.is_empty() {
        return Err(USAGE.to_string());
    }
    let loaded = nets
        .iter()
        .map(|path| load_net(path))
        .collect::<Result<Vec<_>, _>>()?;
    let name = |p: &Path| {
        p.file_stem().map_or_else(
            || p.display().to_string(),
            |s| s.to_string_lossy().into_owned(),
        )
    };
    for file in &data {
        let records = read_records(file)?;
        if records.is_empty() {
            return Err(format!("{}: no records", file.display()));
        }
        let evals = evaluate_all(&loaded, &records, threads)?;
        let ids: Vec<u32> = records
            .iter()
            .filter(|cb| cb.has_result())
            .map(ChessBoard::game_id)
            .collect();
        let base = result_log_losses(&evals[0], &records, 1.0);
        println!("# data {} ({} records)", file.display(), records.len());
        println!("{SCORE_HEADER}");
        for (path, row) in nets.iter().zip(&evals) {
            let s = score_net(row, &records);
            let diff: Vec<f64> = result_log_losses(row, &records, 1.0)
                .iter()
                .zip(&base)
                .map(|(a, b)| a - b)
                .collect();
            println!(
                "{}\t{}\t{}\t{:.3}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{:.6}\t{:.4}\t{:.6}\t{:.6}",
                name(path),
                s.n,
                s.n_result,
                s.cal_scale,
                s.val,
                s.val_result,
                s.ll_result,
                s.ll_cal,
                s.mse_label,
                s.rho_label,
                mean(&diff),
                cluster_se(&diff, &ids)
            );
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- correlate

struct Table {
    /// Column names after `net`.
    columns: Vec<String>,
    rows: HashMap<String, Vec<f64>>,
}

/// Read a `score` output (first data block) or any TSV with a header whose first column is the net.
fn read_table(path: &Path) -> Result<Table, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut lines = text
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'));
    let header = lines
        .next()
        .ok_or_else(|| format!("{}: empty", path.display()))?;
    let columns: Vec<String> = header.split('\t').skip(1).map(str::to_string).collect();
    let mut rows = HashMap::new();
    for line in lines {
        if line.starts_with("net\t") {
            break; // a second data block
        }
        let mut parts = line.split('\t');
        let net = parts.next().unwrap_or_default().to_string();
        let vals: Result<Vec<f64>, _> = parts.map(str::parse::<f64>).collect();
        let vals = vals.map_err(|_| format!("{}: bad number in {line:?}", path.display()))?;
        if vals.len() != columns.len() {
            return Err(format!(
                "{}: wrong column count in {line:?}",
                path.display()
            ));
        }
        rows.insert(net, vals);
    }
    Ok(Table { columns, rows })
}

/// Normal deviates for the Elo noise.
struct Gauss(u64);

impl Gauss {
    fn uniform(&mut self) -> f64 {
        self.0 = splitmix(self.0);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    let idx = ((sorted.len() - 1) as f64 * q).round() as usize;
    sorted[idx]
}

/// Fraction of net pairs more than `gap` Elo apart that the metric (higher = better) orders the
/// same way as the Elo; ties in the metric count half. Also the number of such pairs.
fn pair_agreement(metric: &[f64], elo: &[f64], gap: f64) -> (f64, usize) {
    let (mut score, mut pairs) = (0.0, 0usize);
    for i in 0..metric.len() {
        for j in i + 1..metric.len() {
            if (elo[i] - elo[j]).abs() < gap {
                continue;
            }
            pairs += 1;
            let d = (metric[i] - metric[j]) * (elo[i] - elo[j]);
            score += if d > 0.0 {
                1.0
            } else if d == 0.0 {
                0.5
            } else {
                0.0
            };
        }
    }
    (
        if pairs == 0 {
            f64::NAN
        } else {
            score / pairs as f64
        },
        pairs,
    )
}

fn correlate_cmd(args: &[String]) -> Result<(), String> {
    let (mut elo_path, mut scores) = (None, Vec::<(String, PathBuf)>::new());
    let (mut baseline, mut draws, mut seed, mut gap) = (None, 20000usize, 1u64, 15.0f64);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--elo" => elo_path = Some(PathBuf::from(flag_value(&mut it, a)?)),
            "--scores" => {
                let v = flag_value(&mut it, a)?;
                let (label, path) = v
                    .split_once('=')
                    .ok_or_else(|| format!("--scores wants LABEL=FILE, got {v:?}"))?;
                scores.push((label.to_string(), PathBuf::from(path)));
            }
            "--baseline" => baseline = Some(flag_value(&mut it, a)?.to_string()),
            "--draws" => draws = parse_num(flag_value(&mut it, a)?, a)?,
            "--seed" => seed = parse_num(flag_value(&mut it, a)?, a)?,
            "--pair-gap" => gap = parse_num(flag_value(&mut it, a)?, a)?,
            _ => return Err(format!("unknown argument {a}\n{USAGE}")),
        }
    }
    let elo_path = elo_path.ok_or(USAGE)?;
    if scores.is_empty() {
        return Err(USAGE.to_string());
    }
    let elo = read_table(&elo_path)?;
    let tables: Vec<(String, Table)> = scores
        .iter()
        .map(|(l, p)| read_table(p).map(|t| (l.clone(), t)))
        .collect::<Result<_, _>>()?;
    let mut nets: Vec<&String> = elo
        .rows
        .keys()
        .filter(|n| tables.iter().all(|(_, t)| t.rows.contains_key(*n)))
        .collect();
    nets.sort();
    if nets.len() < 3 {
        return Err(format!(
            "only {} nets are in the Elo table and every scores file",
            nets.len()
        ));
    }
    let ecol = elo
        .columns
        .iter()
        .position(|c| c == "elo")
        .ok_or("the Elo table needs an `elo` column")?;
    let scol = elo
        .columns
        .iter()
        .position(|c| c == "sigma")
        .ok_or("the Elo table needs a `sigma` column")?;
    let elos: Vec<f64> = nets.iter().map(|n| elo.rows[*n][ecol]).collect();
    let sigmas: Vec<f64> = nets.iter().map(|n| elo.rows[*n][scol]).collect();
    // Metrics: `_lo` columns are better when lower, `_hi` when higher; others are not metrics.
    let mut metrics: Vec<(String, Vec<f64>)> = Vec::new();
    for (label, t) in &tables {
        for (ci, c) in t.columns.iter().enumerate() {
            let sign = if c.ends_with("_lo") {
                -1.0
            } else if c.ends_with("_hi") {
                1.0
            } else {
                continue;
            };
            let name = format!(
                "{label}.{}",
                c.trim_end_matches("_lo").trim_end_matches("_hi")
            );
            metrics.push((name, nets.iter().map(|n| sign * t.rows[*n][ci]).collect()));
        }
    }
    let mut rng = Gauss(seed);
    let elo_draws: Vec<Vec<f64>> = (0..draws)
        .map(|_| {
            elos.iter()
                .zip(&sigmas)
                .map(|(e, s)| e + s * rng.normal())
                .collect()
        })
        .collect();
    let base_idx = match &baseline {
        Some(b) => Some(
            metrics
                .iter()
                .position(|(n, _)| n == b)
                .ok_or_else(|| format!("--baseline {b}: no such metric"))?,
        ),
        None => None,
    };
    println!(
        "{} nets: {}",
        nets.len(),
        nets.iter()
            .map(|n| n.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    );
    println!(
        "Spearman rho with Elo (point; 5-95% over Elo noise), pairs > {gap} Elo apart ordered right{}",
        if baseline.is_some() {
            ", chance rho beats the baseline"
        } else {
            ""
        }
    );
    let base_rhos: Option<Vec<f64>> = base_idx.map(|b| {
        elo_draws
            .iter()
            .map(|d| spearman(&metrics[b].1, d))
            .collect()
    });
    for (name, m) in &metrics {
        let rho = spearman(m, &elos);
        let mut rhos: Vec<f64> = elo_draws.iter().map(|d| spearman(m, d)).collect();
        let beat = base_rhos
            .as_ref()
            .map(|b| rhos.iter().zip(b).filter(|(x, y)| x > y).count() as f64 / draws as f64);
        rhos.sort_by(f64::total_cmp);
        let (agree, pairs) = pair_agreement(m, &elos, gap);
        let mut line = format!(
            "{name:<22} rho {rho:+.2} [{:+.2}, {:+.2}]  pairs {:.0}% of {pairs}",
            percentile(&rhos, 0.05),
            percentile(&rhos, 0.95),
            agree * 100.0
        );
        if let Some(b) = beat {
            line += &format!("  P(beats baseline) {:.0}%", b * 100.0);
        }
        println!("{line}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const GAME: &str = "[Event \"x\"]\n[Result \"1-0\"]\n[FEN \"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1\"]\n\n\
1. e4 {+0.30/12 0.1s} e5 {-0.20/12 0.1s} 2. Nf3 {+0.25/13 0.1s} Nc6 {-0.25/12 0.1s}\n\
3. Bb5 {+0.40/12 0.1s} a6 {-0.30/11 0.1s} 4. Ba4 {+0.31/12 0.1s} Nf6 {-0.20/12 0.1s}\n\
5. O-O {+0.35/12 0.1s} Be7 {-0.30/12 0.1s} 1-0\n";

    fn cfg(per_game: usize, min_ply: usize) -> SampleConfig {
        SampleConfig {
            out: PathBuf::from("unused"),
            per_game,
            seed: 7,
            min_ply,
            inputs: Vec::new(),
        }
    }

    #[test]
    fn comments_give_centipawns_or_mate() {
        assert_eq!(
            parse_comment("+1.04/15 0.932s"),
            Some(CommentScore::Cp(104))
        );
        assert_eq!(parse_comment("-0.84/19 2.2s"), Some(CommentScore::Cp(-84)));
        assert_eq!(parse_comment("+M12/20 0.1s"), Some(CommentScore::Mate));
        assert_eq!(parse_comment("-M3/9"), Some(CommentScore::Mate));
        assert_eq!(parse_comment("book"), None);
        assert_eq!(parse_comment(""), None);
    }

    #[test]
    fn movetext_skips_numbers_results_and_keeps_scores() {
        let moves = movetext("1. e4 {+0.30/12 0.1s} e5 {-0.20/12} 2.Nf3 2... Nc6 1/2-1/2");
        let got: Vec<(&str, Option<CommentScore>)> =
            moves.iter().map(|m| (m.san.as_str(), m.score)).collect();
        assert_eq!(
            got,
            vec![
                ("e4", Some(CommentScore::Cp(30))),
                ("e5", Some(CommentScore::Cp(-20))),
                ("Nf3", None),
                ("Nc6", None),
            ]
        );
    }

    #[test]
    fn pgn_headers_give_result_and_start_position() {
        let games = parse_pgn(GAME);
        assert_eq!(games.len(), 1);
        assert_eq!(games[0].white_result, Some(2));
        assert_eq!(games[0].moves.len(), 10);
        assert!(
            games[0]
                .fen
                .as_deref()
                .is_some_and(|f| f.starts_with("rnbqkbnr/"))
        );
    }

    fn uci(m: &Move) -> String {
        let promo = match m.move_type {
            MoveType::Promotion(PieceType::Queen) => "q",
            MoveType::Promotion(PieceType::Rook) => "r",
            MoveType::Promotion(PieceType::Bishop) => "b",
            MoveType::Promotion(PieceType::Knight) => "n",
            _ => "",
        };
        format!("{}{}{promo}", m.from.to_algebraic(), m.to.to_algebraic())
    }

    #[test]
    fn san_names_the_right_move() {
        let mut b = Board::from_fen("r3k2r/1P4P1/8/3Pp3/8/8/R6R/4K3 w kq e6 0 1").unwrap();
        assert_eq!(
            uci(&parse_san(&mut b, "dxe6").unwrap()),
            "d5e6",
            "en passant"
        );
        assert_eq!(
            uci(&parse_san(&mut b, "Rad2").unwrap()),
            "a2d2",
            "file given"
        );
        assert_eq!(
            uci(&parse_san(&mut b, "bxa8=Q+").unwrap()),
            "b7a8q",
            "capture promotion"
        );
        assert_eq!(
            uci(&parse_san(&mut b, "b8N").unwrap()),
            "b7b8n",
            "no equals sign"
        );
        assert_eq!(uci(&parse_san(&mut b, "Rh8+").unwrap()), "h2h8");
        let mut b = Board::from_fen("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1").unwrap();
        assert_eq!(uci(&parse_san(&mut b, "O-O-O").unwrap()), "e8c8");
        assert_eq!(uci(&parse_san(&mut b, "O-O").unwrap()), "e8g8");
    }

    #[test]
    fn san_rejects_ambiguous_and_illegal_moves() {
        let mut b = Board::from_fen("4k3/8/8/8/8/8/R6R/4K3 w - - 0 1").unwrap();
        assert_eq!(
            parse_san(&mut b, "Rd2").unwrap_err(),
            "move \"Rd2\" is ambiguous here"
        );
        assert_eq!(
            parse_san(&mut b, "Rb3").unwrap_err(),
            "move \"Rb3\" is not legal here"
        );
        assert_eq!(
            parse_san(&mut b, "Ke5").unwrap_err(),
            "move \"Ke5\" is not legal here"
        );
    }

    #[test]
    fn sample_picks_positions_with_the_side_to_move_result() {
        let game = &parse_pgn(GAME)[0];
        let all = game_positions(&cfg(100, 0), 3, game).unwrap();
        assert_eq!(all.len(), 10);
        assert_eq!(all[0].score, 30);
        assert_eq!(all[0].result, 2, "White to move and White won");
        assert_eq!(all[1].score, -20);
        assert_eq!(all[1].result, 0, "Black to move and White won");
        assert!(all.iter().all(|cb| cb.game_id() == 3));
        let some = game_positions(&cfg(3, 4), 3, game).unwrap();
        assert_eq!(some.len(), 3);
        assert_eq!(
            some,
            game_positions(&cfg(3, 4), 3, game).unwrap(),
            "the same seed picks the same positions"
        );
        assert_eq!(game_positions(&cfg(100, 8), 3, game).unwrap().len(), 2);
    }

    #[test]
    fn sample_names_the_move_that_does_not_replay() {
        let mut game = parse_pgn(GAME).remove(0);
        game.moves[3].san = "Nc3".to_string();
        assert_eq!(
            game_positions(&cfg(8, 0), 1, &game).unwrap_err(),
            "ply 4: move \"Nc3\" is not legal here"
        );
        game.white_result = None;
        assert_eq!(
            game_positions(&cfg(8, 0), 1, &game).unwrap_err(),
            "the game has no result"
        );
    }

    #[test]
    fn sample_skips_mate_scores_and_checks() {
        let mut game = parse_pgn(GAME).remove(0);
        game.moves[0].score = Some(CommentScore::Mate);
        game.moves[1].score = None;
        assert_eq!(game_positions(&cfg(100, 0), 1, &game).unwrap().len(), 8);
        // 1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7# : the mated side has no move to score, and in
        // the position before 3...Nf6 nobody is in check; nothing is left out here.
        let mate = parse_pgn(
            "[Result \"1-0\"]\n\n1. e4 {+0.1/9} e5 {-0.1/9} 2. Qh5 {+0.2/9} Nc6 {-0.2/9} 3. Bc4 {+0.3/9} Nf6 {-5.0/9} 4. Qxf7# {+M1/9} 1-0",
        )
        .remove(0);
        assert_eq!(game_positions(&cfg(100, 0), 1, &mate).unwrap().len(), 6);
        // Black's Kd8 after a check: the position before it has Black in check.
        let check = parse_pgn(
            "[Result \"1/2-1/2\"]\n[FEN \"4k3/8/8/8/8/8/8/4K2R w - - 0 1\"]\n\n1. Rh8+ {+3.0/9} Kd7 {-3.0/9} 2. Kd2 {+3.0/9} Kc7 {-3.0/9} 1/2-1/2",
        )
        .remove(0);
        let got = game_positions(&cfg(100, 0), 1, &check).unwrap();
        assert_eq!(got.len(), 3, "the position with Black in check is left out");
        assert!(got.iter().all(|cb| cb.result == 1));
    }

    #[test]
    fn fen_of_a_record_reads_it_as_white_to_move() {
        let start = Board::starting_position();
        let cb = ChessBoard::from_board(&start, 0, 1);
        assert_eq!(
            fen_of(&cb),
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1"
        );
        let mut b = Board::starting_position();
        let mv = parse_san(&mut b, "e4").unwrap();
        assert!(b.make_move(mv));
        let cb = ChessBoard::from_board(&b, 0, 1);
        assert_eq!(
            fen_of(&cb),
            "rnbqkbnr/pppp1ppp/8/4p3/8/8/PPPPPPPP/RNBQKBNR w - - 0 1",
            "Black to move: the board is mirrored and the colours swapped"
        );
    }

    #[test]
    fn evaluation_of_a_record_is_the_engines_evaluation() {
        let net = Network::from_bytes(include_bytes!("../../nets/lemonate-1.nnue")).unwrap();
        let mut b = Board::starting_position();
        for san in ["e4", "c5", "Nf3", "d6"] {
            let mv = parse_san(&mut b, san).unwrap();
            assert!(b.make_move(mv));
        }
        let cb = ChessBoard::from_board(&b, 0, 1);
        let rows = evaluate_all(std::slice::from_ref(&net), &[cb], 1).unwrap();
        assert_eq!(rows[0], vec![net.evaluate(&b)]);
    }

    #[test]
    fn ranks_share_ties() {
        assert_eq!(ranks(&[3.0, 1.0, 1.0, 2.0]), vec![4.0, 1.5, 1.5, 3.0]);
    }

    #[test]
    fn spearman_known_values() {
        assert_eq!(spearman(&[1.0, 2.0, 3.0], &[10.0, 20.0, 30.0]), 1.0);
        assert_eq!(spearman(&[1.0, 2.0, 3.0], &[3.0, 2.0, 1.0]), -1.0);
        let rho = spearman(&[1.0, 2.0, 2.0, 3.0], &[1.0, 2.0, 3.0, 4.0]);
        assert!((rho - 0.948_683).abs() < 1e-5, "{rho}");
        assert!(spearman(&[1.0, 1.0, 1.0], &[1.0, 2.0, 3.0]).is_nan());
    }

    #[test]
    fn cluster_se_matches_a_hand_computation() {
        // Clusters {1, 1} and {3, 3}: mean 2, residual sums -2 and 2, so the variance of the mean
        // is 2 / 1 * 8 / 16 ... = 1.
        let se = cluster_se(&[1.0, 1.0, 3.0, 3.0], &[1, 1, 2, 2]);
        assert!((se - 1.0).abs() < 1e-12, "{se}");
        assert!(
            cluster_se(&[1.0, 2.0], &[5, 5]).is_nan(),
            "one cluster has no spread"
        );
    }

    fn record(score: i16, result: u8) -> ChessBoard {
        ChessBoard::from_board(&Board::starting_position(), score, result)
    }

    #[test]
    fn scores_of_a_perfect_and_a_blind_net() {
        let recs = [record(0, 1), record(400, 2), record(-400, 0)];
        // Evaluations equal to the labels: no label error, rank correlation 1.
        let s = score_net(&[0, 400, -400], &recs);
        assert_eq!((s.n, s.n_result), (3, 3));
        assert!(s.mse_label < 1e-18);
        assert!((s.rho_label - 1.0).abs() < 1e-12);
        // Against a draw's result 0.5 the zero evaluation is exact, the others are 0.2689 off in
        // probability: result error (0 + 2 * (0.7311 - 1)^2) / 3 for the win and loss.
        let p = 1.0 / (1.0 + (-1.0f64).exp());
        let expect = (2.0 * (1.0 - p).powi(2)) / 3.0;
        assert!(
            (s.val_result - expect).abs() < 1e-12,
            "{} vs {expect}",
            s.val_result
        );
        // A net that always says 0 has log-loss ln 2 whatever the results are.
        let blind = score_net(&[0, 0, 0], &recs);
        assert!((blind.ll_result - 2f64.ln()).abs() < 1e-12);
        assert!(blind.ll_cal <= blind.ll_result + 1e-12);
    }

    #[test]
    fn calibration_finds_the_scale_of_an_underconfident_net() {
        // Results follow sigmoid(eval / 200), so the best scale for eval / 400 is 2.
        let evals: Vec<i32> = (-8..=8).map(|i| i * 50).collect();
        let mut recs = Vec::new();
        for (i, &e) in evals.iter().enumerate() {
            // Results are 0, 1 or 2; mix them so that the mean result is sigmoid(e / 200).
            let p = 1.0 / (1.0 + (-f64::from(e) / 200.0).exp());
            for k in 0..200 {
                recs.push((i, ((k as f64 + 0.5) / 200.0 < p) as u8 * 2));
            }
        }
        let rows: Vec<i32> = recs.iter().map(|(i, _)| evals[*i]).collect();
        let records: Vec<ChessBoard> = recs.iter().map(|(_, r)| record(0, *r)).collect();
        let (a, _) = best_scale(&rows, &records);
        assert!((a - 2.0).abs() < 0.05, "{a}");
    }

    #[test]
    fn pair_agreement_counts_only_separated_pairs() {
        // Elo 0, 10, 40: pairs (0,10) is under the gap of 15 and left out.
        let (frac, pairs) = pair_agreement(&[1.0, 5.0, 3.0], &[0.0, 10.0, 40.0], 15.0);
        assert_eq!(pairs, 2);
        assert_eq!(frac, 0.5, "0 vs 40 right, 10 vs 40 wrong");
    }

    #[test]
    fn correlate_reads_tables_and_reports() {
        let dir = std::env::temp_dir().join(format!("visited-screen-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let elo = dir.join("elo.tsv");
        let sc = dir.join("scores.tsv");
        std::fs::write(
            &elo,
            "net\telo\tsigma\na\t0\t0\nb\t20\t0\nc\t40\t0\nd\t60\t0\n",
        )
        .unwrap();
        std::fs::write(
            &sc,
            "# data x\nnet\tn\tll_result_lo\trho_label_hi\na\t5\t0.7\t0.1\nb\t5\t0.6\t0.2\nc\t5\t0.5\t0.9\nd\t5\t0.4\t0.3\n",
        )
        .unwrap();
        let t = read_table(&sc).unwrap();
        assert_eq!(t.columns, vec!["n", "ll_result_lo", "rho_label_hi"]);
        assert_eq!(t.rows["c"], vec![5.0, 0.5, 0.9]);
        let args: Vec<String> = [
            "--elo",
            elo.to_str().unwrap(),
            "--scores",
            &format!("v={}", sc.display()),
            "--baseline",
            "v.rho_label",
            "--draws",
            "50",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        correlate_cmd(&args).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn options_are_checked() {
        let args = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(
            parse_sample(&args(&["--out", "o.bin", "--per-game", "0", "g.pgn"])).unwrap_err(),
            "--per-game must be at least 1"
        );
        assert_eq!(
            parse_sample(&args(&["--out", "o.bin", "--seed", "x", "g.pgn"])).unwrap_err(),
            "--seed \"x\" is not a valid number"
        );
        assert_eq!(
            parse_sample(&args(&["--bogus"])).unwrap_err(),
            format!("unknown option --bogus\n{USAGE}")
        );
        let ok = parse_sample(&args(&["--out", "o.bin", "a.pgn", "-"])).unwrap();
        assert_eq!(ok.inputs, vec!["a.pgn", "-"]);
        assert_eq!((ok.per_game, ok.seed, ok.min_ply), (8, 1, 4));
    }
}
