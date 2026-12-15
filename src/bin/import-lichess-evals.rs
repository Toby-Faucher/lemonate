//! Converts the Lichess evaluation database (<https://database.lichess.org/#evals>, CC0,
//! `lichess_db_eval.jsonl.zst`) into lemonate's 32-byte training records
//! (`lemonate::nnue::data::ChessBoard`).
//!
//! ```text
//! zstdcat lichess_db_eval.jsonl.zst | nice -n 19 import-lichess-evals --out DIR [--shards 64] \
//!     [--cp-scale 0.94] [--max-score 4000] [--mate-score N] [--limit N]
//! ```
//!
//! Each input line is one position: `{"fen": ..., "evals": [{"pvs": [{"cp"|"mate": ..,
//! "line": ..}, ..], "knodes": .., "depth": ..}, ..]}`, scores from White's point of view. Per
//! position the converter:
//!
//! 1. takes the deepest evaluation (most `depth`, then most `knodes`) and its first (best) line;
//! 2. drops what datagen never writes: a FEN the engine refuses, the side to move in check, dead
//!    drawn material (the engine scores it 0 without the net), a best move that captures or
//!    promotes, and a mate score (kept at +-`--mate-score` when that is given);
//! 3. maps the centipawns to the side to move and to lemonate's scale: `round(cp * cp_scale)`,
//!    clamped to +-`--max-score`. Lichess's own win model is `sigmoid(cp / 271.6)` (its
//!    "winning chances" formula); lemonate's self-play scores fit `sigmoid(score / K)` with K about
//!    255 on net 11a2's data, so 0.94 = 255 / 271.6 puts both on the same expected score;
//! 4. drops a board already written (`ChessBoard::board_key`: castling rights, en passant and a
//!    colour mirror do not make a board different);
//! 5. writes the record with result `RESULT_NONE` (no game), so the trainer fits it on the score
//!    alone, to shard `key % shards`. Each shard is a uniform random subset of the boards, so a
//!    share of the data is a number of shards, whatever order the database is in.
//!
//! The records of a shard are grouped into pseudo-games of `GAME` consecutive records (the
//! `extra` bytes), which keeps the trainer's validation split small; the positions are
//! unrelated, so any grouping keeps training and validation apart.
//!
//! Output: `DIR/shard-NN.bin` (written as `.tmp` and renamed at the end) and `DIR/manifest.txt`
//! with the settings, the counts per reason and the positions per shard. A directory that already
//! holds shards is refused.

use lemonate::nnue::data::{ChessBoard, RECORD_SIZE, RESULT_NONE};
use lemonate::{Board, Color, PieceType, Square};
use std::collections::HashSet;
use std::fs::File;
use std::hash::{BuildHasherDefault, Hasher};
use std::io::{BufRead, BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

const USAGE: &str = "usage: zstdcat lichess_db_eval.jsonl.zst | import-lichess-evals --out DIR \
[--shards 64] [--cp-scale 0.94] [--max-score 4000] [--mate-score N] [--limit N]";

/// Records per pseudo-game (see the module docs).
const GAME: u64 = 128;

#[derive(Debug, Clone, PartialEq)]
struct Config {
    out: PathBuf,
    shards: usize,
    cp_scale: f64,
    max_score: i16,
    /// Score of a mate (sign from the mating side); `None` drops mate scores, as datagen does.
    mate_score: Option<i16>,
    /// Stop after this many written positions.
    limit: u64,
}

fn parse_from(args: &[String]) -> Result<Config, String> {
    let mut cfg = Config {
        out: PathBuf::new(),
        shards: 64,
        cp_scale: 0.94,
        max_score: 4000,
        mate_score: None,
        limit: u64::MAX,
    };
    let mut out = None;
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let v = it
            .next()
            .ok_or_else(|| format!("{flag} needs a value\n{USAGE}"))?;
        let bad = || format!("{flag} {v}: not a valid value");
        match flag.as_str() {
            "--out" => out = Some(PathBuf::from(v)),
            "--shards" => cfg.shards = v.parse().map_err(|_| bad())?,
            "--cp-scale" => cfg.cp_scale = v.parse().map_err(|_| bad())?,
            "--max-score" => cfg.max_score = v.parse().map_err(|_| bad())?,
            "--mate-score" => cfg.mate_score = Some(v.parse().map_err(|_| bad())?),
            "--limit" => cfg.limit = v.parse().map_err(|_| bad())?,
            _ => return Err(format!("unknown flag {flag}\n{USAGE}")),
        }
    }
    cfg.out = out.ok_or_else(|| format!("--out is required\n{USAGE}"))?;
    if !(1..=4096).contains(&cfg.shards) {
        return Err(format!("--shards {} must be 1 to 4096", cfg.shards));
    }
    if !(cfg.cp_scale.is_finite() && cfg.cp_scale > 0.0) {
        return Err(format!("--cp-scale {} must be above 0", cfg.cp_scale));
    }
    if cfg.max_score <= 0 {
        return Err(format!("--max-score {} must be above 0", cfg.max_score));
    }
    if let Some(m) = cfg.mate_score
        && !(1..=cfg.max_score).contains(&m)
    {
        return Err(format!("--mate-score {m} must be 1 to --max-score"));
    }
    Ok(cfg)
}

/// A JSON value, borrowing its strings from the line (the database has no escapes in them).
#[derive(Debug, PartialEq)]
enum Json<'a> {
    Null,
    Bool(bool),
    Num(f64),
    Str(&'a str),
    Arr(Vec<Json<'a>>),
    Obj(Vec<(&'a str, Json<'a>)>),
}

impl<'a> Json<'a> {
    fn get(&self, key: &str) -> Option<&Json<'a>> {
        match self {
            Json::Obj(kv) => kv.iter().find(|(k, _)| *k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    fn num(&self) -> Option<f64> {
        match self {
            Json::Num(n) => Some(*n),
            _ => None,
        }
    }
    fn str(&self) -> Option<&'a str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }
    fn arr(&self) -> Option<&[Json<'a>]> {
        match self {
            Json::Arr(a) => Some(a),
            _ => None,
        }
    }
}

/// Parses one JSON document (the whole of `s`, surrounding white space allowed). Strings with
/// escapes are refused rather than decoded: no field this converter reads has any.
fn parse_json(s: &str) -> Result<Json<'_>, String> {
    let mut p = Parser { s, i: 0 };
    let v = p.value(0)?;
    p.ws();
    if p.i != s.len() {
        return Err(format!("trailing text at byte {}", p.i));
    }
    Ok(v)
}

struct Parser<'a> {
    s: &'a str,
    i: usize,
}

impl<'a> Parser<'a> {
    fn ws(&mut self) {
        let b = self.s.as_bytes();
        while self.i < b.len() && b[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }
    fn peek(&self) -> Option<u8> {
        self.s.as_bytes().get(self.i).copied()
    }
    fn expect(&mut self, c: u8) -> Result<(), String> {
        self.ws();
        if self.peek() == Some(c) {
            self.i += 1;
            Ok(())
        } else {
            Err(format!("expected '{}' at byte {}", c as char, self.i))
        }
    }
    fn value(&mut self, depth: u32) -> Result<Json<'a>, String> {
        if depth > 32 {
            return Err("nested too deeply".into());
        }
        self.ws();
        match self.peek() {
            Some(b'{') => {
                self.i += 1;
                let mut kv = Vec::new();
                self.ws();
                if self.peek() == Some(b'}') {
                    self.i += 1;
                    return Ok(Json::Obj(kv));
                }
                loop {
                    self.ws();
                    let k = self.string()?;
                    self.expect(b':')?;
                    kv.push((k, self.value(depth + 1)?));
                    self.ws();
                    match self.peek() {
                        Some(b',') => self.i += 1,
                        Some(b'}') => {
                            self.i += 1;
                            return Ok(Json::Obj(kv));
                        }
                        _ => return Err(format!("expected ',' or '}}' at byte {}", self.i)),
                    }
                }
            }
            Some(b'[') => {
                self.i += 1;
                let mut a = Vec::new();
                self.ws();
                if self.peek() == Some(b']') {
                    self.i += 1;
                    return Ok(Json::Arr(a));
                }
                loop {
                    a.push(self.value(depth + 1)?);
                    self.ws();
                    match self.peek() {
                        Some(b',') => self.i += 1,
                        Some(b']') => {
                            self.i += 1;
                            return Ok(Json::Arr(a));
                        }
                        _ => return Err(format!("expected ',' or ']' at byte {}", self.i)),
                    }
                }
            }
            Some(b'"') => Ok(Json::Str(self.string()?)),
            Some(b't') if self.s[self.i..].starts_with("true") => {
                self.i += 4;
                Ok(Json::Bool(true))
            }
            Some(b'f') if self.s[self.i..].starts_with("false") => {
                self.i += 5;
                Ok(Json::Bool(false))
            }
            Some(b'n') if self.s[self.i..].starts_with("null") => {
                self.i += 4;
                Ok(Json::Null)
            }
            Some(c) if c == b'-' || c.is_ascii_digit() => {
                let start = self.i;
                let b = self.s.as_bytes();
                while self.i < b.len()
                    && matches!(b[self.i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
                {
                    self.i += 1;
                }
                let t = &self.s[start..self.i];
                t.parse()
                    .map(Json::Num)
                    .map_err(|_| format!("bad number {t:?}"))
            }
            _ => Err(format!("unexpected input at byte {}", self.i)),
        }
    }
    fn string(&mut self) -> Result<&'a str, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("expected a string at byte {}", self.i));
        }
        let start = self.i + 1;
        let b = self.s.as_bytes();
        let mut j = start;
        while j < b.len() && b[j] != b'"' {
            if b[j] == b'\\' {
                return Err("escaped strings are not supported".into());
            }
            j += 1;
        }
        if j == b.len() {
            return Err("unterminated string".into());
        }
        self.i = j + 1;
        Ok(&self.s[start..j])
    }
}

/// A database score, from White's point of view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Score {
    Cp(i64),
    /// Moves to mate; positive when White mates.
    Mate(i64),
}

/// The best line of a position's deepest evaluation.
#[derive(Debug, PartialEq, Eq)]
struct Entry<'a> {
    fen: &'a str,
    score: Score,
    /// First move of the line in UCI notation.
    best: &'a str,
}

/// Picks the deepest evaluation (most `depth`, then most `knodes`, then the first) of a parsed
/// line and its first principal variation.
fn deepest<'a>(v: &Json<'a>) -> Result<Entry<'a>, String> {
    let fen = v.get("fen").and_then(Json::str).ok_or("no fen")?;
    let evals = v.get("evals").and_then(Json::arr).ok_or("no evals")?;
    let mut best: Option<(f64, f64, &Json)> = None;
    for e in evals {
        let depth = e
            .get("depth")
            .and_then(Json::num)
            .ok_or("an eval without depth")?;
        let knodes = e.get("knodes").and_then(Json::num).unwrap_or(0.0);
        if best.is_none_or(|(d, k, _)| (depth, knodes) > (d, k)) {
            best = Some((depth, knodes, e));
        }
    }
    let (_, _, e) = best.ok_or("no evals")?;
    let pv = e
        .get("pvs")
        .and_then(Json::arr)
        .and_then(|p| p.first())
        .ok_or("an eval without pvs")?;
    let int = |n: f64| -> Result<i64, String> {
        if n.fract() == 0.0 && n.abs() < 1e9 {
            Ok(n as i64)
        } else {
            Err(format!("score {n} is not an integer"))
        }
    };
    let score = match (
        pv.get("cp").and_then(Json::num),
        pv.get("mate").and_then(Json::num),
    ) {
        (Some(cp), None) => Score::Cp(int(cp)?),
        (None, Some(m)) => Score::Mate(int(m)?),
        _ => return Err("a pv without exactly one of cp and mate".into()),
    };
    let line = pv
        .get("line")
        .and_then(Json::str)
        .ok_or("a pv without line")?;
    let best = line.split_whitespace().next().ok_or("an empty line")?;
    Ok(Entry { fen, score, best })
}

/// Why a position was not written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Skip {
    BadLine,
    BadFen,
    TooManyPieces,
    InCheck,
    DeadDraw,
    BadMove,
    Tactical,
    Mate,
    Duplicate,
}

const SKIPS: [(Skip, &str); 9] = [
    (Skip::BadLine, "unreadable line"),
    (Skip::BadFen, "FEN the engine refuses"),
    (Skip::TooManyPieces, "more than 32 pieces"),
    (Skip::InCheck, "side to move in check"),
    (Skip::DeadDraw, "dead drawn material"),
    (Skip::BadMove, "best move unreadable"),
    (Skip::Tactical, "best move a capture or promotion"),
    (Skip::Mate, "mate score"),
    (Skip::Duplicate, "board already written"),
];

/// Whether UCI move `m` captures or promotes on `board`. A king moving onto its own rook
/// (Chess960-style castling notation) is not a capture; a pawn moving diagonally to an empty
/// square is en passant, a capture. `None` if `m` is not a move from a square holding a piece of
/// the side to move.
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

/// lemonate's side-to-move score for a White-relative database score, or `None` for a mate
/// without `--mate-score`.
fn map_score(cfg: &Config, score: Score, stm: Color) -> Option<i16> {
    let white = match score {
        Score::Cp(cp) => {
            let max = f64::from(cfg.max_score);
            (cp as f64 * cfg.cp_scale).round().clamp(-max, max) as i16
        }
        Score::Mate(m) => {
            let v = cfg.mate_score?;
            if m > 0 { v } else { -v }
        }
    };
    Some(if stm == Color::White { white } else { -white })
}

/// Converts one line to a record, or says why not. Does not dedupe.
fn convert(cfg: &Config, line: &str) -> Result<ChessBoard, Skip> {
    let json = parse_json(line).map_err(|_| Skip::BadLine)?;
    let e = deepest(&json).map_err(|_| Skip::BadLine)?;
    let board = Board::from_fen(e.fen).map_err(|_| Skip::BadFen)?;
    // Positions set up by hand can hold more pieces than a game can; the record has room for 32.
    if board.all_pieces().count_pieces() > 32 {
        return Err(Skip::TooManyPieces);
    }
    if board.is_in_check() {
        return Err(Skip::InCheck);
    }
    if board.is_insufficient_material() {
        return Err(Skip::DeadDraw);
    }
    if is_tactical(&board, e.best).ok_or(Skip::BadMove)? {
        return Err(Skip::Tactical);
    }
    let score = map_score(cfg, e.score, board.side_to_move()).ok_or(Skip::Mate)?;
    let cb = ChessBoard::from_board(&board, score, RESULT_NONE);
    debug_assert_eq!(cb.validate(), Ok(()));
    Ok(cb)
}

/// The keys are already well mixed hashes, so the set uses them as they are.
#[derive(Default)]
struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!("only u64 keys are hashed")
    }
    fn write_u64(&mut self, k: u64) {
        self.0 = k;
    }
}

/// The streaming part: dedupe, shard, number pseudo-games. Separate from the I/O for tests.
struct Sharder {
    seen: HashSet<u64, BuildHasherDefault<KeyHasher>>,
    counts: Vec<u64>,
    skipped: [u64; SKIPS.len()],
    read: u64,
    written: u64,
}

impl Sharder {
    fn new(shards: usize) -> Self {
        Sharder {
            seen: HashSet::default(),
            counts: vec![0; shards],
            skipped: [0; SKIPS.len()],
            read: 0,
            written: 0,
        }
    }

    /// The shard and record for `line`, or `None` (counted) when it is skipped.
    fn push(&mut self, cfg: &Config, line: &str) -> Option<(usize, ChessBoard)> {
        self.read += 1;
        let res = convert(cfg, line).and_then(|cb| {
            if self.seen.insert(cb.board_key()) {
                Ok(cb)
            } else {
                Err(Skip::Duplicate)
            }
        });
        match res {
            Ok(mut cb) => {
                let shard = (cb.board_key() % self.counts.len() as u64) as usize;
                cb.set_game_id(self.counts[shard] / GAME);
                self.counts[shard] += 1;
                self.written += 1;
                Some((shard, cb))
            }
            Err(skip) => {
                let i = SKIPS.iter().position(|(s, _)| *s == skip).unwrap();
                self.skipped[i] += 1;
                None
            }
        }
    }
}

fn shard_name(shard: usize) -> String {
    format!("shard-{shard:04}.bin")
}

fn run(cfg: &Config, input: impl BufRead) -> Result<Sharder, String> {
    std::fs::create_dir_all(&cfg.out).map_err(|e| format!("{}: {e}", cfg.out.display()))?;
    for e in std::fs::read_dir(&cfg.out).map_err(|e| format!("{}: {e}", cfg.out.display()))? {
        let p = e.map_err(|e| e.to_string())?.path();
        if p.extension().is_some_and(|x| x == "bin" || x == "tmp") {
            return Err(format!(
                "{} already holds shards ({}); use an empty directory",
                cfg.out.display(),
                p.display()
            ));
        }
    }
    let tmp = |s: usize| cfg.out.join(format!("{}.tmp", shard_name(s)));
    let mut writers = (0..cfg.shards)
        .map(|s| {
            File::create(tmp(s))
                .map(|f| BufWriter::with_capacity(1 << 16, f))
                .map_err(|e| format!("{}: {e}", tmp(s).display()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut sh = Sharder::new(cfg.shards);
    let start = Instant::now();
    for line in input.lines() {
        let line = line.map_err(|e| format!("reading input line {}: {e}", sh.read + 1))?;
        if let Some((s, cb)) = sh.push(cfg, &line) {
            let bytes: [u8; RECORD_SIZE] = cb.to_bytes();
            writers[s]
                .write_all(&bytes)
                .map_err(|e| format!("{}: {e}", tmp(s).display()))?;
            if sh.written >= cfg.limit {
                break;
            }
        }
        if sh.read.is_multiple_of(10_000_000) {
            eprintln!(
                "{} lines read, {} written, {:.0} s",
                sh.read,
                sh.written,
                start.elapsed().as_secs_f64()
            );
        }
    }
    for (s, w) in writers.into_iter().enumerate() {
        let f = w
            .into_inner()
            .map_err(|e| format!("{}: {e}", tmp(s).display()))?;
        f.sync_all()
            .map_err(|e| format!("{}: {e}", tmp(s).display()))?;
        std::fs::rename(tmp(s), cfg.out.join(shard_name(s)))
            .map_err(|e| format!("{}: {e}", tmp(s).display()))?;
    }
    std::fs::write(cfg.out.join("manifest.txt"), manifest(cfg, &sh))
        .map_err(|e| format!("manifest: {e}"))?;
    eprintln!("done in {:.0} s", start.elapsed().as_secs_f64());
    Ok(sh)
}

fn manifest(cfg: &Config, sh: &Sharder) -> String {
    let mut m = String::new();
    m += "# import-lichess-evals: Lichess evaluation database (CC0) as lemonate training records\n";
    m += &format!(
        "# settings: shards {} cp_scale {} max_score {} mate_score {} limit {}\n",
        cfg.shards,
        cfg.cp_scale,
        cfg.max_score,
        cfg.mate_score.map_or("skip".into(), |m| m.to_string()),
        if cfg.limit == u64::MAX {
            "none".into()
        } else {
            cfg.limit.to_string()
        }
    );
    m += &format!(
        "# result: {RESULT_NONE} (none) in every record: the trainer fits these on the score alone\n"
    );
    m += &format!(
        "# lines read: {}\n# positions written: {}\n",
        sh.read, sh.written
    );
    for ((_, why), n) in SKIPS.iter().zip(sh.skipped) {
        m += &format!("# skipped, {why}: {n}\n");
    }
    m += "# shard positions\n";
    for (s, n) in sh.counts.iter().enumerate() {
        m += &format!("{} {n}\n", shard_name(s));
    }
    m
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
    let stdin = std::io::stdin();
    match run(&cfg, stdin.lock()) {
        Ok(sh) => eprint!("{}", manifest(&cfg, &sh)),
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> Config {
        parse_from(&["--out".into(), "x".into()]).unwrap()
    }

    fn line(fen: &str, evals: &str) -> String {
        format!(r#"{{"fen":"{fen}","evals":[{evals}]}}"#)
    }

    fn ev(score: &str, line: &str, depth: u32, knodes: u64) -> String {
        format!(
            r#"{{"pvs":[{{{score},"line":"{line}"}},{{"cp":-5,"line":"a2a3"}}],"knodes":{knodes},"depth":{depth}}}"#
        )
    }

    /// The FEN placement field of a record, read back as White to move (side-to-move relative).
    fn placement(cb: &ChessBoard) -> String {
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
        out
    }

    #[test]
    fn json_parser_reads_the_database_shape() {
        let v = parse_json(r#" {"a": [1, -2.5e1, true, false, null], "b": {"c": "d"}, "e": []} "#)
            .unwrap();
        assert_eq!(
            v.get("a"),
            Some(&Json::Arr(vec![
                Json::Num(1.0),
                Json::Num(-25.0),
                Json::Bool(true),
                Json::Bool(false),
                Json::Null
            ]))
        );
        assert_eq!(v.get("b").and_then(|b| b.get("c")), Some(&Json::Str("d")));
        assert_eq!(v.get("e"), Some(&Json::Arr(vec![])));
        assert_eq!(
            parse_json("{\"a\":1} x").unwrap_err(),
            "trailing text at byte 8"
        );
        assert_eq!(
            parse_json(r#"{"a":"\n"}"#).unwrap_err(),
            "escaped strings are not supported"
        );
        assert_eq!(
            parse_json(r#"{"a":"#).unwrap_err(),
            "unexpected input at byte 5"
        );
    }

    #[test]
    fn the_deepest_eval_and_its_first_line_are_used() {
        let fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq -";
        let l = line(
            fen,
            &[
                ev(r#""cp":10"#, "e7e5 g1f3", 30, 900),
                ev(r#""cp":20"#, "c7c5 g1f3", 40, 100),
                ev(r#""cp":30"#, "e7e6 d2d4", 40, 200),
                ev(r#""mate":3"#, "d7d5", 12, 99999),
            ]
            .join(","),
        );
        let e = deepest(&parse_json(&l).unwrap()).unwrap();
        assert_eq!(
            e,
            Entry {
                fen,
                score: Score::Cp(30),
                best: "e7e6"
            }
        );
        let no_score = line(fen, r#"{"pvs":[{"line":"e7e5"}],"depth":1}"#);
        assert_eq!(
            deepest(&parse_json(&no_score).unwrap()).unwrap_err(),
            "a pv without exactly one of cp and mate"
        );
    }

    #[test]
    fn fen_round_trips_through_the_record() {
        // White to move: the record is the board as it is.
        let fen = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq -";
        let cb = convert(&cfg(), &line(fen, &ev(r#""cp":25"#, "e1g1", 30, 1))).unwrap();
        assert_eq!(
            placement(&cb),
            "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R"
        );
        assert_eq!((cb.score, cb.result), (24, RESULT_NONE));
        // Black to move: mirrored vertically with the colours swapped, the score negated.
        let fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3";
        let cb = convert(&cfg(), &line(fen, &ev(r#""cp":-40"#, "e7e5", 30, 1))).unwrap();
        assert_eq!(
            placement(&cb),
            "rnbqkbnr/pppp1ppp/8/4p3/8/8/PPPPPPPP/RNBQKBNR"
        );
        assert_eq!(cb.score, 38);
        assert_eq!(cb.validate(), Ok(()));
    }

    #[test]
    fn scores_are_scaled_signed_and_clamped() {
        let c = cfg();
        assert_eq!(map_score(&c, Score::Cp(100), Color::White), Some(94));
        assert_eq!(map_score(&c, Score::Cp(100), Color::Black), Some(-94));
        assert_eq!(map_score(&c, Score::Cp(-1), Color::White), Some(-1));
        assert_eq!(map_score(&c, Score::Cp(0), Color::Black), Some(0));
        assert_eq!(map_score(&c, Score::Cp(8308), Color::White), Some(4000));
        assert_eq!(
            map_score(&c, Score::Cp(-1_000_000), Color::White),
            Some(-4000)
        );
        let mut wide = c.clone();
        wide.cp_scale = 1.0;
        wide.max_score = i16::MAX;
        assert_eq!(
            map_score(&wide, Score::Cp(-1_000_000), Color::Black),
            Some(i16::MAX)
        );
    }

    #[test]
    fn mates_are_dropped_unless_given_a_score() {
        let c = cfg();
        assert_eq!(map_score(&c, Score::Mate(3), Color::White), None);
        let fen = "6k1/6p1/8/4K3/4NN2/8/8/8 w - -";
        let l = line(fen, &ev(r#""mate":15"#, "e5e6", 95, 1));
        assert_eq!(convert(&c, &l), Err(Skip::Mate));
        let mut keep = c.clone();
        keep.mate_score = Some(3000);
        assert_eq!(map_score(&keep, Score::Mate(3), Color::White), Some(3000));
        assert_eq!(map_score(&keep, Score::Mate(-3), Color::White), Some(-3000));
        assert_eq!(map_score(&keep, Score::Mate(-3), Color::Black), Some(3000));
        assert_eq!(map_score(&keep, Score::Mate(2), Color::Black), Some(-3000));
        assert_eq!(convert(&keep, &l).map(|cb| cb.score), Ok(3000));
    }

    #[test]
    fn datagen_filters_apply() {
        let c = cfg();
        // In check (the black king on e8 by the bishop on b5).
        let check = "rnbqkbnr/ppp2ppp/8/1B1pp3/4P3/8/PPPP1PPP/RNBQK1NR b KQkq -";
        assert_eq!(
            convert(&c, &line(check, &ev(r#""cp":0"#, "c7c6", 30, 1))),
            Err(Skip::InCheck)
        );
        let start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -";
        let capture = "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -";
        assert_eq!(
            convert(&c, &line(capture, &ev(r#""cp":0"#, "e4d5", 30, 1))),
            Err(Skip::Tactical)
        );
        let ep = "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6";
        assert_eq!(
            convert(&c, &line(ep, &ev(r#""cp":0"#, "e5f6", 30, 1))),
            Err(Skip::Tactical)
        );
        let promo = "8/4P1k1/8/8/8/8/6K1/8 w - -";
        assert_eq!(
            convert(&c, &line(promo, &ev(r#""cp":900"#, "e7e8q", 30, 1))),
            Err(Skip::Tactical)
        );
        let dead = "8/8/4k3/8/8/3NK3/8/8 w - -";
        assert_eq!(
            convert(&c, &line(dead, &ev(r#""cp":0"#, "e3f4", 30, 1))),
            Err(Skip::DeadDraw)
        );
        assert_eq!(
            convert(&c, &line(start, &ev(r#""cp":0"#, "e7e5", 30, 1))),
            Err(Skip::BadMove)
        );
        assert_eq!(
            convert(&c, &line(start, &ev(r#""cp":0"#, "zz", 30, 1))),
            Err(Skip::BadMove)
        );
        assert_eq!(
            convert(
                &c,
                &line("8/8/8/8/8/8/8/8 w - -", &ev(r#""cp":0"#, "a1a2", 30, 1))
            ),
            Err(Skip::BadFen)
        );
        assert_eq!(convert(&c, "not json"), Err(Skip::BadLine));
        let crowded = "rnbqkbnr/pppppppp/pppppppp/8/8/PPPPPPPP/PPPPPPPP/RNBQKBNR w - -";
        if Board::from_fen(crowded).is_ok() {
            let l = line(crowded, &ev(r#""cp":0"#, "a3a4", 30, 1));
            assert_eq!(convert(&c, &l), Err(Skip::TooManyPieces));
        }
        // Castling written king-to-rook is not a capture.
        let castle = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq -";
        assert_eq!(
            is_tactical(&Board::from_fen(castle).unwrap(), "e1h1"),
            Some(false)
        );
        assert_eq!(
            convert(&c, &line(start, &ev(r#""cp":17"#, "e2e4", 30, 1))).map(|cb| cb.score),
            Ok(16)
        );
    }

    #[test]
    fn repeated_boards_are_written_once_and_shards_number_games() {
        let mut c = cfg();
        c.shards = 1;
        let mut sh = Sharder::new(1);
        let a = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3";
        // The same board without the en passant square or castling rights: a duplicate.
        let a2 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b - -";
        // The colour mirror of `a` with White to move: the same side-to-move-relative board.
        let mirror = "rnbqkbnr/pppp1ppp/8/4p3/8/8/PPPPPPPP/RNBQKBNR w KQkq -";
        let first = sh
            .push(&c, &line(a, &ev(r#""cp":-30"#, "e7e5", 30, 1)))
            .unwrap();
        assert_eq!(first.0, 0);
        assert!(
            sh.push(&c, &line(a2, &ev(r#""cp":0"#, "e7e5", 30, 1)))
                .is_none()
        );
        assert!(
            sh.push(&c, &line(mirror, &ev(r#""cp":30"#, "e2e4", 30, 1)))
                .is_none()
        );
        assert_eq!((sh.read, sh.written, sh.skipped[8]), (3, 1, 2));
        // Pseudo-games of GAME records each: distinct boards from a rook on a1 and the kings
        // moved around (placements the engine refuses are skipped and take no number).
        let mut ids = vec![first.1.game_id()];
        let mut seen = 1;
        for bk in 60..64 {
            for wk in 1..56 {
                let mut grid = ['.'; 64];
                grid[0] = 'R';
                grid[wk] = 'K';
                grid[bk] = 'k';
                let ranks: Vec<String> = (0..8)
                    .rev()
                    .map(|r| grid[r * 8..r * 8 + 8].iter().collect::<String>())
                    .collect();
                let mut placement = ranks.join("/");
                for n in (1..=8).rev() {
                    placement = placement.replace(&".".repeat(n), &n.to_string());
                }
                let l = line(
                    &format!("{placement} w - -"),
                    &ev(r#""cp":500"#, "a1b1", 30, 1),
                );
                if let Some((_, cb)) = sh.push(&c, &l) {
                    ids.push(cb.game_id());
                    seen += 1;
                }
            }
        }
        assert!(seen > GAME as usize, "{seen} boards");
        let expect: Vec<u32> = (0..seen as u64).map(|i| (i / GAME) as u32).collect();
        assert_eq!(ids, expect);
    }

    #[test]
    fn shards_split_by_key_and_run_writes_them_with_a_manifest() {
        let dir = std::env::temp_dir().join(format!("lemonate-import-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut c = cfg();
        c.out = dir.clone();
        c.shards = 4;
        let fens = [
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq -",
            "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq -",
            "rnbqkbnr/pppppppp/8/8/2P5/8/PP1PPPPP/RNBQKBNR b KQkq -",
            "rnbqkbnr/pppppppp/8/8/8/5N2/PPPPPPPP/RNBQKB1R b KQkq -",
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b - -",
        ];
        let input: String = fens
            .iter()
            .map(|f| line(f, &ev(r#""cp":-20"#, "e7e5", 30, 1)) + "\n")
            .collect();
        let sh = run(&c, input.as_bytes()).unwrap();
        assert_eq!((sh.read, sh.written), (5, 4));
        let mut total = 0;
        for s in 0..4 {
            let bytes = std::fs::read(dir.join(shard_name(s))).unwrap();
            for rec in bytes.as_chunks::<RECORD_SIZE>().0 {
                let cb = ChessBoard::from_bytes(rec);
                assert_eq!(cb.board_key() % 4, s as u64);
                assert_eq!((cb.score, cb.result), (19, RESULT_NONE));
                total += 1;
            }
        }
        assert_eq!(total, 4);
        let m = std::fs::read_to_string(dir.join("manifest.txt")).unwrap();
        assert!(m.contains("# positions written: 4\n"), "{m}");
        assert!(m.contains("# skipped, board already written: 1\n"), "{m}");
        // A second run into the same directory is refused.
        let err = run(&c, input.as_bytes()).err().unwrap();
        assert!(err.contains("already holds shards"), "{err}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn flags_are_checked() {
        let p = |a: &[&str]| parse_from(&a.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert_eq!(p(&[]).unwrap_err(), format!("--out is required\n{USAGE}"));
        assert_eq!(
            p(&["--out", "x", "--shards", "0"]).unwrap_err(),
            "--shards 0 must be 1 to 4096"
        );
        assert_eq!(
            p(&["--out", "x", "--cp-scale", "-1"]).unwrap_err(),
            "--cp-scale -1 must be above 0"
        );
        assert_eq!(
            p(&["--out", "x", "--mate-score", "5000"]).unwrap_err(),
            "--mate-score 5000 must be 1 to --max-score"
        );
        assert_eq!(p(&["--out", "x", "--limit", "5"]).unwrap().limit, 5);
        assert_eq!(
            p(&["--out", "x", "--bogus", "1"]).unwrap_err(),
            format!("unknown flag --bogus\n{USAGE}")
        );
    }
}
