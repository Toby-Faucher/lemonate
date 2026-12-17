//! Converts Stockfish's NNUE training data in `.binpack` format (for instance the files of
//! <https://huggingface.co/datasets/official-stockfish/master-binpacks>, licensed ODbL 1.0) into
//! lemonate's 32-byte training records (`lemonate::nnue::data::ChessBoard`). The decoder is
//! `lemonate::nnue::binpack`.
//!
//! ```text
//! import-binpack --out DIR [--shards 64] [--cp-scale auto|F] [--target-k 255] [--max-score 4000]
//!     [--sample-rate R | --target-positions N] [--seed N] [--limit N] [--dedupe] [--score-only]
//!     [--fit-blocks 64] [--progress-secs 30] INPUT...
//! import-binpack --fit-scale [--fit-blocks 64] [--target-k 255] INPUT...
//! ```
//!
//! `INPUT` is a `.binpack` file (`-` reads standard input). A binpack holds games: every entry
//! is a position with the move played in it (Stockfish's best move there), its search score from
//! the side to move's point of view and the game result. Per entry the converter:
//!
//! 1. keeps it with probability `--sample-rate` (default 1), decided by a hash of (`--seed`, input
//!    number, entry number), so a run is repeatable and takes a uniform sample of the whole file,
//!    not its first part. `--target-positions N` picks the rate for about `N` written positions:
//!    it reads the same blocks as the scale fit, counts their entries and the share that passes
//!    the filters, and scales that up to the size of the input (the estimate is in the output;
//!    `--limit N` stays an exact cap, at the price of covering only the start of the input when
//!    the rate was too high);
//! 2. drops what datagen never writes (the same filters as `import-lichess-evals`): the side to
//!    move in check, dead drawn material, a best move that captures (en passant included) or
//!    promotes, a mate score (`|score| >= 31000`), and the generator's "no score" marker
//!    (`VALUE_NONE`, 32002; the generators write it for positions they do not want trained on,
//!    among them most of those in check);
//! 3. maps the score to lemonate's scale: `round(score * cp_scale)`, clamped to +-`--max-score`;
//! 4. optionally drops a board already written (`--dedupe`; the keys cost 16 bytes each in memory);
//! 5. writes the record with the game result (loss 0, draw 1, win 2, from the side to move's
//!    side), or with `RESULT_NONE` under `--score-only`, to shard `key % shards`. Each shard is a
//!    uniform random subset of the boards, so a share of the data is a number of shards.
//!
//! # Score scale
//!
//! Lemonate's scores follow `result ~ sigmoid(score / 255)` (`K = 255`, fitted on its own
//! self-play data, see `research/nnue/README.md`; `import-lichess-evals` and `relabel-stockfish`
//! put Stockfish's centipawns on it with a factor of 0.94). Stockfish's binpack scores are in the
//! generator's internal units, which differ by data set and Stockfish version, so the factor is
//! fitted per input: `--cp-scale auto` (the default) reads `--fit-blocks` blocks spread evenly
//! over each file, keeps the entries that pass the filters above, fits `K` of
//! `result ~ sigmoid(score / K)` by least squares and uses `cp_scale = target_k / K`
//! (`--target-k`, default 255). `--fit-scale` runs just that and prints it; `--cp-scale F` skips it.
//! The fit and the factor are in `manifest.txt`.
//!
//! A fit that gives a factor outside 0.1 to 5 is refused (pass `--cp-scale` to use it anyway): it
//! means the scores of that input hardly predict its results, as happens for search scores in
//! some other unit or for labels that are not scores at all.
//!
//! # Output
//!
//! `DIR/shard-NNNN.bin` (written as `.tmp` and renamed at the end) and `DIR/manifest.txt` with
//! the settings, the fit, the counts per reason and the positions per shard. A directory that
//! already holds shards is refused. The records of a shard are grouped into pseudo-games of
//! `GAME` consecutive records (the `extra` bytes), as in `import-lichess-evals`.
//!
//! # Licence of the data
//!
//! The binpacks of `official-stockfish/master-binpacks` are licensed under the Open Database
//! License 1.0 (ODbL): <https://opendatacommons.org/licenses/odbl/1-0/>. The records this tool
//! writes are a Derivative Database of them and a net trained on them is a Produced Work: see
//! "Stockfish binpack data" in `research/nnue/README.md` for the notice to ship with such a net.
//! This tool and the decoder are lemonate's own (MIT); they contain no code of Stockfish or of
//! the `sfbinpack` crate (GPL-3).

use lemonate::nnue::binpack::{Entry, MATE_BOUND, Reader, VALUE_NONE};
use lemonate::nnue::data::{ChessBoard, RECORD_SIZE, RESULT_NONE};
use std::collections::HashSet;
use std::fs::File;
use std::hash::{BuildHasherDefault, Hasher};
use std::io::{BufReader, BufWriter, Cursor, Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::time::Instant;

const USAGE: &str = "usage: import-binpack --out DIR [--shards 64] [--cp-scale auto|F] [--target-k 255] \
[--max-score 4000] [--sample-rate R | --target-positions N] [--seed N] [--limit N] [--dedupe] [--score-only] \
[--fit-blocks 64] [--progress-secs 30] INPUT...\n       import-binpack --fit-scale [--fit-blocks 64] [--target-k 255] INPUT...";

/// Records per pseudo-game (see the module docs).
const GAME: u64 = 128;

/// Fewest positions a scale fit needs.
const MIN_FIT_POSITIONS: u64 = 1000;

#[derive(Debug, Clone, PartialEq)]
enum Scale {
    Fixed(f64),
    Auto,
}

#[derive(Debug, Clone, PartialEq)]
struct Config {
    out: Option<PathBuf>,
    shards: usize,
    scale: Scale,
    target_k: f64,
    max_score: i16,
    sample_rate: f64,
    /// Choose `sample_rate` for about this many written positions.
    target_positions: Option<u64>,
    seed: u64,
    /// Stop after this many written positions.
    limit: u64,
    dedupe: bool,
    score_only: bool,
    fit_only: bool,
    fit_blocks: usize,
    progress_secs: u64,
    inputs: Vec<String>,
}

fn parse_from(args: &[String]) -> Result<Config, String> {
    let mut cfg = Config {
        out: None,
        shards: 64,
        scale: Scale::Auto,
        target_k: 255.0,
        max_score: 4000,
        sample_rate: 1.0,
        target_positions: None,
        seed: 1,
        limit: u64::MAX,
        dedupe: false,
        score_only: false,
        fit_only: false,
        fit_blocks: 64,
        progress_secs: 30,
        inputs: Vec::new(),
    };
    let mut rate_given = false;
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        if !flag.starts_with("--") {
            cfg.inputs.push(flag.clone());
            continue;
        }
        match flag.as_str() {
            "--dedupe" => cfg.dedupe = true,
            "--score-only" => cfg.score_only = true,
            "--fit-scale" => cfg.fit_only = true,
            _ => {
                let v = it
                    .next()
                    .ok_or_else(|| format!("{flag} needs a value\n{USAGE}"))?;
                let bad = || format!("{flag} {v}: not a valid value");
                match flag.as_str() {
                    "--out" => cfg.out = Some(PathBuf::from(v)),
                    "--shards" => cfg.shards = v.parse().map_err(|_| bad())?,
                    "--cp-scale" if v == "auto" => cfg.scale = Scale::Auto,
                    "--cp-scale" => cfg.scale = Scale::Fixed(v.parse().map_err(|_| bad())?),
                    "--target-k" => cfg.target_k = v.parse().map_err(|_| bad())?,
                    "--max-score" => cfg.max_score = v.parse().map_err(|_| bad())?,
                    "--sample-rate" => {
                        cfg.sample_rate = v.parse().map_err(|_| bad())?;
                        rate_given = true;
                    }
                    "--target-positions" => {
                        cfg.target_positions = Some(v.parse().map_err(|_| bad())?)
                    }
                    "--seed" => cfg.seed = v.parse().map_err(|_| bad())?,
                    "--limit" => cfg.limit = v.parse().map_err(|_| bad())?,
                    "--fit-blocks" => cfg.fit_blocks = v.parse().map_err(|_| bad())?,
                    "--progress-secs" => cfg.progress_secs = v.parse().map_err(|_| bad())?,
                    _ => return Err(format!("unknown flag {flag}\n{USAGE}")),
                }
            }
        }
    }
    if cfg.inputs.is_empty() {
        return Err(format!("no input file\n{USAGE}"));
    }
    if cfg.out.is_none() && !cfg.fit_only {
        return Err(format!("--out is required\n{USAGE}"));
    }
    if !(1..=4096).contains(&cfg.shards) {
        return Err(format!("--shards {} must be 1 to 4096", cfg.shards));
    }
    if let Scale::Fixed(f) = cfg.scale
        && !(f.is_finite() && f > 0.0)
    {
        return Err(format!("--cp-scale {f} must be above 0"));
    }
    if !(cfg.target_k.is_finite() && cfg.target_k > 0.0) {
        return Err(format!("--target-k {} must be above 0", cfg.target_k));
    }
    if cfg.max_score <= 0 {
        return Err(format!("--max-score {} must be above 0", cfg.max_score));
    }
    if !(cfg.sample_rate > 0.0 && cfg.sample_rate <= 1.0) {
        return Err(format!(
            "--sample-rate {} must be above 0 and at most 1",
            cfg.sample_rate
        ));
    }
    if rate_given && cfg.target_positions.is_some() {
        return Err("use --sample-rate or --target-positions, not both".into());
    }
    if cfg.target_positions == Some(0) {
        return Err("--target-positions must be above 0".into());
    }
    if cfg.fit_blocks == 0 {
        return Err("--fit-blocks must be at least 1".into());
    }
    let stdin = cfg.inputs.iter().filter(|i| *i == "-").count();
    if stdin > 1 || (stdin == 1 && cfg.inputs.len() > 1) {
        return Err("`-` (standard input) must be the only input".into());
    }
    Ok(cfg)
}

/// Why an entry was not written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Skip {
    NoScore,
    Mate,
    InCheck,
    DeadDraw,
    Tactical,
    Duplicate,
}

const SKIPS: [(Skip, &str); 6] = [
    (Skip::NoScore, "no score (VALUE_NONE)"),
    (Skip::Mate, "mate score"),
    (Skip::InCheck, "side to move in check"),
    (Skip::DeadDraw, "dead drawn material"),
    (Skip::Tactical, "best move a capture or promotion"),
    (Skip::Duplicate, "board already written"),
];

/// The filters of the module docs, which do not depend on the score scale.
fn check(e: &Entry) -> Result<(), Skip> {
    if e.score == VALUE_NONE {
        return Err(Skip::NoScore);
    }
    let raw = i32::from(e.score).abs();
    if raw >= i32::from(MATE_BOUND) {
        return Err(Skip::Mate);
    }
    if e.pos.in_check() {
        return Err(Skip::InCheck);
    }
    if e.pos.is_insufficient_material() {
        return Err(Skip::DeadDraw);
    }
    if e.is_tactical() {
        return Err(Skip::Tactical);
    }
    Ok(())
}

/// The score of lemonate's record for a raw `score`: `round(score * scale)` clamped to
/// +-`max_score`, and whether the clamp did anything.
fn map_score(cfg: &Config, scale: f64, score: i16) -> (i16, bool) {
    let max = f64::from(cfg.max_score);
    let v = (f64::from(score) * scale).round();
    (v.clamp(-max, max) as i16, v.abs() > max)
}

/// The record of an entry that passes the filters, with whether its score was clamped.
fn convert(cfg: &Config, scale: f64, e: &Entry) -> Result<(ChessBoard, bool), Skip> {
    check(e)?;
    let (score, clamped) = map_score(cfg, scale, e.score);
    let result = if cfg.score_only {
        RESULT_NONE
    } else {
        (e.result + 1) as u8
    };
    let cb = e.pos.to_chess_board(score, result);
    debug_assert_eq!(cb.validate(), Ok(()));
    Ok((cb, clamped))
}

fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The threshold below which a hash keeps an entry, for `--sample-rate`.
fn keep_threshold(rate: f64) -> u64 {
    if rate >= 1.0 {
        u64::MAX
    } else {
        (rate * 18_446_744_073_709_551_616.0) as u64
    }
}

/// Whether entry number `idx` of input number `input` is in the sample.
fn keep(seed: u64, input: u64, idx: u64, threshold: u64) -> bool {
    threshold == u64::MAX || mix(mix(seed ^ mix(input)).wrapping_add(idx)) < threshold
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

/// The streaming part: sample, convert, dedupe, shard, number pseudo-games. Separate from the
/// I/O for tests.
struct Sharder {
    seen: HashSet<u64, BuildHasherDefault<KeyHasher>>,
    counts: Vec<u64>,
    skipped: [u64; SKIPS.len()],
    /// Entries read, entries in the sample, records written.
    entries: u64,
    sampled: u64,
    written: u64,
    clamped: u64,
    /// Written records by game result (loss, draw, win, none).
    results: [u64; 4],
}

impl Sharder {
    fn new(shards: usize) -> Self {
        Sharder {
            seen: HashSet::default(),
            counts: vec![0; shards],
            skipped: [0; SKIPS.len()],
            entries: 0,
            sampled: 0,
            written: 0,
            clamped: 0,
            results: [0; 4],
        }
    }

    /// The shard and record for a sampled entry, or `None` (counted) when it is skipped.
    fn push(&mut self, cfg: &Config, scale: f64, e: &Entry) -> Option<(usize, ChessBoard)> {
        self.sampled += 1;
        let res = convert(cfg, scale, e).and_then(|(cb, clamped)| {
            if cfg.dedupe && !self.seen.insert(cb.board_key()) {
                Err(Skip::Duplicate)
            } else {
                Ok((cb, clamped))
            }
        });
        match res {
            Ok((mut cb, clamped)) => {
                let shard = (cb.board_key() % self.counts.len() as u64) as usize;
                cb.set_game_id(self.counts[shard] / GAME);
                self.counts[shard] += 1;
                self.written += 1;
                self.clamped += u64::from(clamped);
                self.results[usize::from(cb.result)] += 1;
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

// --- the score scale fit ---

/// Per raw score: positions, and the sum of their results (loss 0, draw 1, win 2) and of the
/// squares of those, for the least-squares fit.
struct Hist {
    n: Vec<u64>,
    sum: Vec<u64>,
    sq: Vec<u64>,
    blocks: u64,
    /// Entries and bytes of the blocks read, and the bytes of the inputs they were taken from.
    entries: u64,
    block_bytes: u64,
    input_bytes: u64,
}

impl Hist {
    fn new() -> Self {
        Hist {
            n: vec![0; 1 << 16],
            sum: vec![0; 1 << 16],
            sq: vec![0; 1 << 16],
            blocks: 0,
            entries: 0,
            block_bytes: 0,
            input_bytes: 0,
        }
    }

    fn add(&mut self, score: i16, result: u8) {
        let i = (i32::from(score) + 32768) as usize;
        self.n[i] += 1;
        self.sum[i] += u64::from(result);
        self.sq[i] += u64::from(result) * u64::from(result);
    }

    fn positions(&self) -> u64 {
        self.n.iter().sum()
    }

    /// Entries the inputs hold, and the share of them that pass the filters, as the blocks read
    /// show them; `None` when no block was read.
    fn estimate(&self) -> Option<(f64, f64)> {
        if self.entries == 0 || self.block_bytes == 0 {
            return None;
        }
        let entries = self.entries as f64 / self.block_bytes as f64 * self.input_bytes as f64;
        Some((entries, self.positions() as f64 / self.entries as f64))
    }

    /// Mean squared error of `sigmoid(score / k)` against the result (0, 1/2, 1).
    fn mse(&self, k: f64) -> f64 {
        let (mut err, mut n) = (0.0, 0u64);
        for (i, &c) in self.n.iter().enumerate().filter(|(_, c)| **c > 0) {
            let s = 1.0 / (1.0 + (-(i as f64 - 32768.0) / k).exp());
            // sum of (s - r/2)^2 over the positions with this score
            err += c as f64 * s * s - s * self.sum[i] as f64 + self.sq[i] as f64 / 4.0;
            n += c;
        }
        err / n as f64
    }

    /// The `K` that minimises [`Hist::mse`] (golden-section search on its logarithm), or `None`
    /// with fewer than [`MIN_FIT_POSITIONS`] positions.
    fn fit(&self) -> Option<Fit> {
        let n = self.positions();
        if n < MIN_FIT_POSITIONS {
            return None;
        }
        let g = (5f64.sqrt() - 1.0) / 2.0;
        let (mut lo, mut hi) = (20f64.ln(), 20_000f64.ln());
        let f = |x: f64| self.mse(x.exp());
        let (mut a, mut b) = (hi - g * (hi - lo), lo + g * (hi - lo));
        let (mut fa, mut fb) = (f(a), f(b));
        for _ in 0..60 {
            if fa < fb {
                hi = b;
                b = a;
                fb = fa;
                a = hi - g * (hi - lo);
                fa = f(a);
            } else {
                lo = a;
                a = b;
                fa = fb;
                b = lo + g * (hi - lo);
                fb = f(b);
            }
        }
        let k = ((lo + hi) / 2.0).exp();
        Some(Fit {
            k,
            mse: self.mse(k),
            positions: n,
            blocks: self.blocks,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
struct Fit {
    k: f64,
    mse: f64,
    positions: u64,
    blocks: u64,
}

/// The start and size of the first block at or after byte `from` of `src` (length `len`): a
/// `BINP` header whose size ends on another header or on the end of the input, so that a stray
/// `BINP` inside a block is not taken for one.
fn find_block<S: Read + Seek>(
    src: &mut S,
    from: u64,
    len: u64,
) -> Result<Option<(u64, u64)>, String> {
    const CHUNK: usize = 1 << 20;
    let err = |e: std::io::Error| format!("reading the input: {e}");
    let mut buf = vec![0u8; CHUNK + 3];
    let mut pos = from;
    while pos + 8 <= len {
        src.seek(SeekFrom::Start(pos)).map_err(err)?;
        let want = ((len - pos) as usize).min(buf.len());
        src.read_exact(&mut buf[..want]).map_err(err)?;
        for i in 0..want.saturating_sub(7) {
            if &buf[i..i + 4] != b"BINP" {
                continue;
            }
            let start = pos + i as u64;
            let size = u64::from(u32::from_le_bytes(buf[i + 4..i + 8].try_into().unwrap()));
            let end = start + 8 + size;
            if end > len || size == 0 {
                continue;
            }
            let ends_cleanly = end == len || {
                let mut next = [0u8; 4];
                src.seek(SeekFrom::Start(end)).map_err(err)?;
                src.read_exact(&mut next).map_err(err)?;
                &next == b"BINP"
            };
            if ends_cleanly {
                return Ok(Some((start, size)));
            }
        }
        pos += (want - 7) as u64;
        if want < 8 {
            break;
        }
    }
    Ok(None)
}

/// Fits the scale on `blocks` blocks spread evenly over each file of `inputs`.
fn sample_blocks(inputs: &[String], blocks: usize, cfg_wants_target: bool) -> Result<Hist, String> {
    let mut hist = Hist::new();
    for path in inputs {
        if path == "-" {
            return Err(if cfg_wants_target {
                "--target-positions needs files, not standard input: pass --sample-rate".into()
            } else {
                "the scale cannot be fitted on standard input: pass --cp-scale".into()
            });
        }
        let mut f = File::open(path).map_err(|e| format!("{path}: {e}"))?;
        let len = f.metadata().map_err(|e| format!("{path}: {e}"))?.len();
        hist.input_bytes += len;
        let mut done = HashSet::new();
        for b in 0..blocks as u64 {
            let target =
                (u128::from(len) * u128::from(2 * b + 1) / u128::from(2 * blocks as u64)) as u64;
            // No block starts after the target (a short file, or the last block of a long one):
            // take the first block instead; a block is counted once.
            let found = match find_block(&mut f, target, len)? {
                Some(b) => Some(b),
                None => find_block(&mut f, 0, len)?,
            };
            let Some((start, size)) = found else {
                continue;
            };
            if !done.insert(start) {
                continue;
            }
            f.seek(SeekFrom::Start(start))
                .map_err(|e| format!("{path}: {e}"))?;
            let mut data = vec![0u8; 8 + size as usize];
            f.read_exact(&mut data)
                .map_err(|e| format!("{path}: {e}"))?;
            hist.block_bytes += data.len() as u64;
            let mut r = Reader::new(Cursor::new(data));
            while let Some(e) = r.next_entry().map_err(|e| format!("{path}: {e}"))? {
                hist.entries += 1;
                if check(e).is_ok() {
                    hist.add(e.score, (e.result + 1) as u8);
                }
            }
            hist.blocks += 1;
        }
    }
    Ok(hist)
}

/// The fit of `hist`, or why there is none.
fn fit_of(hist: &Hist) -> Result<Fit, String> {
    hist.fit().ok_or_else(|| {
        format!(
            "only {} positions in {} blocks: too few to fit the score scale (need {MIN_FIT_POSITIONS}); pass --cp-scale",
            hist.positions(),
            hist.blocks
        )
    })
}

/// Factors a fit may give without a second look: a Stockfish-scale input comes out near 0.5 to 1.
const PLAUSIBLE_SCALE: std::ops::RangeInclusive<f64> = 0.1..=5.0;

fn implausible(cfg: &Config, fit: &Fit) -> String {
    format!(
        "the fitted cp_scale {:.5} is outside {} to {}: the scores of this input hardly predict its results (K {:.0}), so it is probably not a Stockfish-scale search score",
        cfg.target_k / fit.k,
        PLAUSIBLE_SCALE.start(),
        PLAUSIBLE_SCALE.end(),
        fit.k
    )
}

fn describe_fit(cfg: &Config, fit: &Fit) -> String {
    format!(
        "fit: K {:.2} (result ~ sigmoid(score / K), mse {:.5}) on {} positions of {} blocks; cp_scale = {} / K = {:.5}",
        fit.k,
        fit.mse,
        fit.positions,
        fit.blocks,
        cfg.target_k,
        cfg.target_k / fit.k
    )
}

// --- the conversion run ---

fn shard_name(shard: usize) -> String {
    format!("shard-{shard:04}.bin")
}

/// Where a run ended: it read everything, or stopped at `--limit` after `bytes` of `total`.
struct Progress {
    bytes: u64,
    total: u64,
    stopped: bool,
}

fn open_input(path: &str) -> Result<(Box<dyn Read>, u64), String> {
    if path == "-" {
        return Ok((Box::new(std::io::stdin().lock()), 0));
    }
    let f = File::open(path).map_err(|e| format!("{path}: {e}"))?;
    let len = f.metadata().map_err(|e| format!("{path}: {e}"))?.len();
    Ok((Box::new(f), len))
}

fn run(cfg: &Config, scale: f64, fit: Option<&Fit>) -> Result<(Sharder, Progress), String> {
    let out = cfg.out.as_ref().expect("checked by parse_from");
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    for e in std::fs::read_dir(out).map_err(|e| format!("{}: {e}", out.display()))? {
        let p = e.map_err(|e| e.to_string())?.path();
        if p.extension().is_some_and(|x| x == "bin" || x == "tmp") {
            return Err(format!(
                "{} already holds shards ({}); use an empty directory",
                out.display(),
                p.display()
            ));
        }
    }
    let tmp = |s: usize| out.join(format!("{}.tmp", shard_name(s)));
    let mut writers = (0..cfg.shards)
        .map(|s| {
            File::create(tmp(s))
                .map(|f| BufWriter::with_capacity(1 << 16, f))
                .map_err(|e| format!("{}: {e}", tmp(s).display()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut sh = Sharder::new(cfg.shards);
    let threshold = keep_threshold(cfg.sample_rate);
    let start = Instant::now();
    let mut last_report = start;
    let mut progress = Progress {
        bytes: 0,
        total: 0,
        stopped: false,
    };
    'inputs: for (fi, path) in cfg.inputs.iter().enumerate() {
        let (src, len) = open_input(path)?;
        progress.total += len;
        let mut r = Reader::new(BufReader::with_capacity(1 << 20, src));
        let mut idx = 0u64;
        let base = progress.bytes;
        while let Some(e) = r.next_entry()? {
            idx += 1;
            sh.entries += 1;
            if keep(cfg.seed, fi as u64, idx, threshold)
                && let Some((s, cb)) = sh.push(cfg, scale, e)
            {
                let bytes: [u8; RECORD_SIZE] = cb.to_bytes();
                writers[s]
                    .write_all(&bytes)
                    .map_err(|e| format!("{}: {e}", tmp(s).display()))?;
                if sh.written >= cfg.limit {
                    progress.bytes = base + r.bytes_read();
                    progress.stopped = true;
                    break 'inputs;
                }
            }
            if idx & 0xFFFF == 0 && last_report.elapsed().as_secs() >= cfg.progress_secs {
                last_report = Instant::now();
                let secs = start.elapsed().as_secs_f64();
                let done = base + r.bytes_read();
                let pct = if progress.total > 0 {
                    format!(
                        ", {:.1}% of the input",
                        100.0 * done as f64 / progress.total as f64
                    )
                } else {
                    String::new()
                };
                eprintln!(
                    "{} entries ({:.2}M/s), {} sampled, {} written{pct}, {secs:.0} s",
                    sh.entries,
                    sh.entries as f64 / secs / 1e6,
                    sh.sampled,
                    sh.written,
                );
            }
        }
        progress.bytes = base + r.bytes_read();
    }
    for (s, w) in writers.into_iter().enumerate() {
        let f = w
            .into_inner()
            .map_err(|e| format!("{}: {e}", tmp(s).display()))?;
        f.sync_all()
            .map_err(|e| format!("{}: {e}", tmp(s).display()))?;
        std::fs::rename(tmp(s), out.join(shard_name(s)))
            .map_err(|e| format!("{}: {e}", tmp(s).display()))?;
    }
    let text = manifest(
        cfg,
        scale,
        fit,
        &sh,
        &progress,
        start.elapsed().as_secs_f64(),
    );
    std::fs::write(out.join("manifest.txt"), &text).map_err(|e| format!("manifest: {e}"))?;
    eprintln!("done in {:.0} s", start.elapsed().as_secs_f64());
    eprint!("{text}");
    Ok((sh, progress))
}

fn manifest(
    cfg: &Config,
    scale: f64,
    fit: Option<&Fit>,
    sh: &Sharder,
    progress: &Progress,
    secs: f64,
) -> String {
    let mut m = String::new();
    m += "# import-binpack: Stockfish binpack training data (ODbL 1.0, https://opendatacommons.org/licenses/odbl/1-0/) as lemonate training records\n";
    m += "# a net trained on these records is a Produced Work of that data: see research/nnue/README.md, \"Stockfish binpack data\"\n";
    m += &format!("# inputs: {}\n", cfg.inputs.join(" "));
    if let Some(t) = cfg.target_positions {
        m += &format!("# target positions {t}: sample_rate estimated from the input's blocks\n");
    }
    m += &format!(
        "# settings: shards {} cp_scale {scale} max_score {} sample_rate {} seed {} limit {} dedupe {} score_only {}\n",
        cfg.shards,
        cfg.max_score,
        cfg.sample_rate,
        cfg.seed,
        if cfg.limit == u64::MAX {
            "none".into()
        } else {
            cfg.limit.to_string()
        },
        cfg.dedupe,
        cfg.score_only,
    );
    if let Some(f) = fit {
        m += &format!("# {}\n", describe_fit(cfg, f));
    }
    m += &format!(
        "# entries read: {}\n# entries in the sample: {}\n# positions written: {}\n",
        sh.entries, sh.sampled, sh.written
    );
    for ((_, why), n) in SKIPS.iter().zip(sh.skipped) {
        m += &format!("# skipped, {why}: {n}\n");
    }
    m += &format!("# scores clamped to +-{}: {}\n", cfg.max_score, sh.clamped);
    m += &format!(
        "# results written (loss draw win none): {} {} {} {}\n",
        sh.results[0], sh.results[1], sh.results[2], sh.results[3]
    );
    if progress.total > 0 {
        m += &format!(
            "# input read: {} of {} bytes ({:.2}%){}\n",
            progress.bytes,
            progress.total,
            100.0 * progress.bytes as f64 / progress.total as f64,
            if progress.stopped {
                ": stopped at --limit, so the sample covers only that part of the input"
            } else {
                ""
            }
        );
    }
    m += &format!("# seconds: {secs:.1}\n");
    m += "# shard positions\n";
    for (s, n) in sh.counts.iter().enumerate() {
        m += &format!("{} {n}\n", shard_name(s));
    }
    m
}

fn real_main(args: &[String]) -> Result<(), String> {
    let mut cfg = parse_from(args)?;
    // The blocks the fit reads also say how big the input is and how much of it passes the filters.
    let needs_blocks = cfg.scale == Scale::Auto || cfg.fit_only || cfg.target_positions.is_some();
    let hist = if needs_blocks {
        Some(sample_blocks(
            &cfg.inputs,
            cfg.fit_blocks,
            cfg.target_positions.is_some() && cfg.scale != Scale::Auto && !cfg.fit_only,
        )?)
    } else {
        None
    };
    let fit = match (&cfg.scale, &hist) {
        (Scale::Auto, Some(h)) => Some(fit_of(h)?),
        (Scale::Fixed(_), Some(h)) if cfg.fit_only => Some(fit_of(h)?),
        _ => None,
    };
    if let Some(f) = &fit {
        eprintln!("{}", describe_fit(&cfg, f));
    }
    if cfg.fit_only {
        let f = fit.expect("fitted above");
        println!("K {:.4}\ncp_scale {:.5}", f.k, cfg.target_k / f.k);
        if let Some((entries, kept)) = hist.as_ref().and_then(Hist::estimate) {
            println!("entries_estimate {entries:.0}\nkept_fraction {kept:.4}");
        }
        if !PLAUSIBLE_SCALE.contains(&(cfg.target_k / f.k)) {
            eprintln!("warning: {}", implausible(&cfg, &f));
        }
        return Ok(());
    }
    let scale = match (&cfg.scale, &fit) {
        (Scale::Fixed(s), _) => *s,
        (Scale::Auto, Some(f)) => {
            let s = cfg.target_k / f.k;
            if !PLAUSIBLE_SCALE.contains(&s) {
                return Err(format!(
                    "{}; pass --cp-scale to use it anyway",
                    implausible(&cfg, f)
                ));
            }
            s
        }
        (Scale::Auto, None) => unreachable!("fitted above"),
    };
    if let Some(target) = cfg.target_positions {
        let (entries, kept) = hist.as_ref().and_then(Hist::estimate).ok_or(
            "no block of the input could be read to estimate its size: pass --sample-rate",
        )?;
        let all = entries * kept;
        cfg.sample_rate = (target as f64 / all).min(1.0);
        eprintln!(
            "target {target} positions: the input holds about {entries:.0} entries, {:.1}% of them pass the filters (about {all:.0} positions), so --sample-rate {:.6}{}",
            100.0 * kept,
            cfg.sample_rate,
            if all < target as f64 {
                " (all of it: the input is smaller than the target)"
            } else {
                ""
            }
        );
    }
    run(&cfg, scale, fit.as_ref())?;
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(e) = real_main(&args) {
        eprintln!("error: {e}");
        std::process::exit(if e.contains("usage:") { 2 } else { 1 });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lemonate::Board;

    fn cfg() -> Config {
        parse_from(&["--out".into(), "x".into(), "in.binpack".into()]).unwrap()
    }

    /// A block holding one chain: the stem for `fen` (no castling or en passant, any side to
    /// move) with the move `from`-`to` and the given score and result for the side to move.
    fn one_entry(fen: &str, from: u8, to: u8, kind: u16, score: i16, result: i8) -> Vec<u8> {
        let board = Board::from_fen(fen).unwrap();
        let mut occ = 0u64;
        let mut nibbles = Vec::new();
        for sq in 0..64u8 {
            if let Some(p) = board.piece_at(lemonate::Square::from_index(usize::from(sq))) {
                occ |= 1 << sq;
                let black = p.color == lemonate::Color::Black;
                let n = if p.piece_type == lemonate::PieceType::King
                    && black
                    && board.side_to_move() == lemonate::Color::Black
                {
                    15
                } else {
                    (p.piece_type as u8) * 2 + u8::from(black)
                };
                nibbles.push(n);
            }
        }
        let mut stem = vec![0u8; 34];
        stem[0..8].copy_from_slice(&occ.to_be_bytes());
        for (i, n) in nibbles.iter().enumerate() {
            stem[8 + i / 2] |= n << (4 * (i & 1));
        }
        let mv = kind << 14 | u16::from(from) << 8 | u16::from(to) << 2;
        stem[24..26].copy_from_slice(&mv.to_be_bytes());
        stem[26..28].copy_from_slice(&lemonate::nnue::binpack::zigzag(score).to_be_bytes());
        let res = lemonate::nnue::binpack::zigzag(i16::from(result));
        stem[28..30].copy_from_slice(&(res << 14).to_be_bytes());
        let mut data = b"BINP".to_vec();
        data.extend_from_slice(&34u32.to_le_bytes());
        data.extend_from_slice(&stem);
        data
    }

    fn entry(fen: &str, from: u8, to: u8, kind: u16, score: i16, result: i8) -> Entry {
        let data = one_entry(fen, from, to, kind, score, result);
        let mut r = Reader::new(data.as_slice());
        r.next_entry().unwrap().unwrap().clone()
    }

    const SQ_E2: u8 = 12;
    const SQ_E4: u8 = 28;
    const KIWI: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1";

    #[test]
    fn flags_are_parsed_and_checked() {
        let c = parse_from(
            &"--out d --shards 8 --cp-scale 0.7 --sample-rate 0.5 --seed 3 --limit 9 --dedupe --score-only a.binpack b.binpack"
                .split(' ')
                .map(String::from)
                .collect::<Vec<_>>(),
        )
        .unwrap();
        assert_eq!(c.out, Some(PathBuf::from("d")));
        assert_eq!(c.scale, Scale::Fixed(0.7));
        assert_eq!((c.shards, c.seed, c.limit, c.sample_rate), (8, 3, 9, 0.5));
        assert!(c.dedupe && c.score_only);
        assert_eq!(c.inputs, ["a.binpack", "b.binpack"]);
        assert_eq!(cfg().scale, Scale::Auto, "the default is to fit the scale");
        let bad =
            |s: &str| parse_from(&s.split(' ').map(String::from).collect::<Vec<_>>()).unwrap_err();
        assert!(bad("--out d").starts_with("no input file"));
        assert!(bad("a.binpack").starts_with("--out is required"));
        assert!(bad("--out d --shards 0 a").starts_with("--shards 0 must be 1 to 4096"));
        assert!(
            bad("--out d --sample-rate 1.5 a")
                .starts_with("--sample-rate 1.5 must be above 0 and at most 1")
        );
        assert!(bad("--out d --cp-scale x a").starts_with("--cp-scale x: not a valid value"));
        assert!(bad("--out d --nodes 1 a").starts_with("unknown flag --nodes"));
        assert_eq!(
            bad("--out d --sample-rate 0.5 --target-positions 9 a"),
            "use --sample-rate or --target-positions, not both"
        );
        assert_eq!(
            bad("--out d --target-positions 0 a"),
            "--target-positions must be above 0"
        );
        assert!(bad("--out d - a").starts_with("`-` (standard input) must be the only input"));
        assert_eq!(
            parse_from(&["--fit-scale".into(), "a".into()]).unwrap().out,
            None
        );
    }

    #[test]
    fn sampling_is_repeatable_uniform_and_depends_on_the_seed() {
        let t = keep_threshold(0.25);
        let picks = |seed, input| (0..100_000u64).filter(|&i| keep(seed, input, i, t)).count();
        let n = picks(1, 0);
        assert!((24_000..26_000).contains(&n), "{n}");
        assert_eq!(picks(1, 0), n);
        let same: usize = (0..100_000u64)
            .filter(|&i| keep(1, 0, i, t) && keep(2, 0, i, t))
            .count();
        assert!(
            (5_000..8_000).contains(&same),
            "another seed is another sample ({same} in both)"
        );
        let other_input: usize = (0..100_000u64)
            .filter(|&i| keep(1, 0, i, t) && keep(1, 1, i, t))
            .count();
        assert!((5_000..8_000).contains(&other_input), "{other_input}");
        assert!((0..1000u64).all(|i| keep(1, 0, i, keep_threshold(1.0))));
    }

    #[test]
    fn a_quiet_position_becomes_the_record_of_its_board() {
        let c = cfg();
        for (fen, from, to) in [
            (KIWI, SQ_E2, SQ_E4),
            (
                "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b - - 0 1",
                52,
                36,
            ),
        ] {
            let e = entry(fen, from, to, 0, 100, 1);
            let (cb, clamped) = convert(&c, 0.5, &e).unwrap();
            assert!(!clamped);
            // 100 * 0.5, a win for the side to move (result 2), as ChessBoard::from_board packs it.
            let want = ChessBoard::from_board(&Board::from_fen(fen).unwrap(), 50, 2);
            assert_eq!(cb, want, "{fen}");
            assert_eq!(cb.validate(), Ok(()));
        }
        let e = entry(KIWI, SQ_E2, SQ_E4, 0, -3, -1);
        let (cb, _) = convert(&c, 0.5, &e).unwrap();
        assert_eq!(
            (cb.score, cb.result),
            (-2, 0),
            "round(-1.5) is -2: halves go away from zero"
        );
        let mut so = cfg();
        so.score_only = true;
        let (cb, _) = convert(&so, 1.0, &e).unwrap();
        assert_eq!((cb.score, cb.result), (-3, RESULT_NONE));
    }

    #[test]
    fn scores_are_scaled_clamped_and_filtered() {
        let c = cfg();
        assert_eq!(map_score(&c, 0.94, 100), (94, false));
        assert_eq!(map_score(&c, 0.94, -100), (-94, false));
        assert_eq!(map_score(&c, 1.0, 9000), (4000, true));
        assert_eq!(map_score(&c, 1.0, -9000), (-4000, true));
        assert_eq!(map_score(&c, 1.0, 4000), (4000, false));
        let skip = |e: &Entry| convert(&c, 1.0, e).unwrap_err();
        assert_eq!(
            skip(&entry(KIWI, SQ_E2, SQ_E4, 0, VALUE_NONE, 0)),
            Skip::NoScore
        );
        assert_eq!(skip(&entry(KIWI, SQ_E2, SQ_E4, 0, 31_000, 0)), Skip::Mate);
        assert_eq!(skip(&entry(KIWI, SQ_E2, SQ_E4, 0, -31_500, 0)), Skip::Mate);
        let kept = |e: &Entry| convert(&c, 1.0, e).map(|(cb, clamped)| (cb.score, clamped));
        assert_eq!(
            kept(&entry(KIWI, SQ_E2, SQ_E4, 0, 30_999, 0)),
            Ok((4000, true))
        );
        // In check (White's king on e1 against a rook on e8), dead material (K+B v K), a
        // capture and a promotion as the best move.
        let in_check = "4r2k/8/8/8/8/8/8/4K3 w - - 0 1";
        assert_eq!(skip(&entry(in_check, 4, 3, 0, 0, 0)), Skip::InCheck);
        let dead = "7k/8/8/8/8/8/8/4KB2 w - - 0 1";
        assert_eq!(skip(&entry(dead, 4, 3, 0, 0, 0)), Skip::DeadDraw);
        let capture = "7k/8/3p4/8/4N3/8/8/4K3 w - - 0 1";
        assert_eq!(skip(&entry(capture, 28, 43, 0, 0, 0)), Skip::Tactical);
        assert_eq!(
            kept(&entry(capture, 28, 38, 0, 0, 0)),
            Ok((0, false)),
            "a quiet knight move"
        );
        let promotion = "7k/4P3/8/8/8/8/8/4K3 w - - 0 1";
        assert_eq!(skip(&entry(promotion, 52, 60, 1, 0, 0)), Skip::Tactical);
        assert_eq!(
            kept(&entry(promotion, 4, 3, 0, 0, 0)),
            Ok((0, false)),
            "a king move"
        );
    }

    #[test]
    fn the_sharder_numbers_shards_and_games_and_dedupes_on_request() {
        let mut c = cfg();
        c.shards = 4;
        c.dedupe = true;
        let mut sh = Sharder::new(4);
        let quiet = entry(KIWI, SQ_E2, SQ_E4, 0, 10, 1);
        let (shard, cb) = sh.push(&c, 1.0, &quiet).unwrap();
        assert_eq!(shard as u64, cb.board_key() % 4);
        assert_eq!((cb.game_id(), cb.result), (0, 2));
        assert_eq!(sh.push(&c, 1.0, &quiet), None, "the same board again");
        let capture = entry("7k/8/3p4/8/4N3/8/8/4K3 w - - 0 1", 28, 43, 0, 0, 0);
        assert_eq!(sh.push(&c, 1.0, &capture), None);
        assert_eq!((sh.sampled, sh.written, sh.results), (3, 1, [0, 0, 1, 0]));
        let skipped = |why: Skip| sh.skipped[SKIPS.iter().position(|(s, _)| *s == why).unwrap()];
        assert_eq!((skipped(Skip::Duplicate), skipped(Skip::Tactical)), (1, 1));
        c.dedupe = false;
        assert!(
            sh.push(&c, 1.0, &quiet).is_some(),
            "without --dedupe a board is written again"
        );
        // A shard's 129th record starts the second pseudo-game.
        let mut sh = Sharder::new(1);
        c.shards = 1;
        let ids: Vec<u32> = (0..130)
            .map(|_| sh.push(&c, 1.0, &quiet).unwrap().1.game_id())
            .collect();
        assert_eq!((ids[0], ids[127], ids[128], ids[129]), (0, 0, 1, 1));
    }

    #[test]
    fn the_fit_finds_the_k_the_results_were_drawn_from() {
        for k0 in [80.0, 255.0, 600.0, 1500.0] {
            let mut h = Hist::new();
            for score in (-3000..=3000).step_by(5) {
                let p = 1.0 / (1.0 + (-f64::from(score) / k0).exp());
                // 1000 positions whose mean result is p: that many wins, the rest losses.
                let wins = (1000.0 * p).round() as u64;
                for i in 0..1000u64 {
                    h.add(score as i16, if i < wins { 2 } else { 0 });
                }
            }
            h.blocks = 3;
            let fit = h.fit().unwrap();
            assert!((fit.k / k0 - 1.0).abs() < 0.01, "K {k0}: fitted {}", fit.k);
            assert_eq!((fit.positions, fit.blocks), (1201 * 1000, 3));
        }
        let mut few = Hist::new();
        few.add(10, 2);
        assert_eq!(few.fit(), None, "one position is no fit");
        assert_eq!(Hist::new().fit(), None);
    }

    /// `n` blocks of `size` bytes with a stray `BINP` inside the second.
    fn blocks(n: usize, size: usize) -> Vec<u8> {
        let mut out = Vec::new();
        for i in 0..n {
            out.extend_from_slice(b"BINP");
            out.extend_from_slice(&(size as u32).to_le_bytes());
            let mut body = vec![i as u8; size];
            if i == 1 {
                body[40..44].copy_from_slice(b"BINP");
                body[44..48].copy_from_slice(&7u32.to_le_bytes());
            }
            out.extend_from_slice(&body);
        }
        out
    }

    #[test]
    fn blocks_are_found_from_any_offset_and_stray_headers_are_skipped() {
        let data = blocks(4, 1000);
        let len = data.len() as u64;
        let block = |from| find_block(&mut Cursor::new(data.clone()), from, len).unwrap();
        assert_eq!(block(0), Some((0, 1000)));
        assert_eq!(
            block(1),
            Some((1008, 1000)),
            "the next one from just past a header"
        );
        // Inside the second block, at its stray `BINP` or before it, the next real header is the third.
        assert_eq!(block(1008 + 40), Some((2016, 1000)));
        assert_eq!(block(1500), Some((2016, 1000)));
        assert_eq!(block(3024), Some((3024, 1000)));
        assert_eq!(block(3025), None, "no block starts in the last one's body");
        // A header whose size runs past the end of the input is not one.
        let mut cut = blocks(2, 1000);
        cut.truncate(cut.len() - 1);
        let l = cut.len() as u64;
        assert_eq!(find_block(&mut Cursor::new(cut), 1, l).unwrap(), None);
    }

    #[test]
    fn the_manifest_says_where_the_run_stopped() {
        let c = cfg();
        let sh = Sharder::new(2);
        let m = |p: &Progress| manifest(&c, 0.5, None, &sh, p, 1.0);
        let done = m(&Progress {
            bytes: 100,
            total: 100,
            stopped: false,
        });
        assert!(
            done.contains("# input read: 100 of 100 bytes (100.00%)\n"),
            "{done}"
        );
        let cut = m(&Progress {
            bytes: 25,
            total: 100,
            stopped: true,
        });
        assert!(
            cut.contains("# input read: 25 of 100 bytes (25.00%): stopped at --limit"),
            "{cut}"
        );
        assert!(cut.contains("ODbL 1.0"));
        assert!(
            m(&Progress {
                bytes: 5,
                total: 0,
                stopped: false
            })
            .find("# input read")
            .is_none()
        );
    }
}
