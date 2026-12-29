//! CPU trainer for the `(768 -> H) x 2 -> 1` SCReLU network with piece-count output buckets in
//! `lemonate::nnue`.
//!
//! Reads bulletformat `ChessBoard` files (from `datagen`), trains in f32 with Adam on the
//! mean squared error between `sigmoid(out)` and a blend of `sigmoid(score / 400)` and the game
//! result, and writes the quantised net in the engine's format (`lemonate::nnue::Network`).
//! The trainer is deterministic for a given data set, seed and thread count.
//!
//! ```text
//! nnue-trainer --data DIR [--data DIR2] --out net.nnue [--epochs 40] [--threads 4]
//! nnue-trainer --data DIR [--data DIR2] --stats [--limit N]   # positions per output bucket
//! nnue-trainer ... --init old.f32 --replicate-output --lr 0.0003   # warm start from a one-bucket net
//! ```
//!
//! Optional recipe flags, all off by default (a default run is bit-identical to a trainer
//! without them):
//!
//! - `--avg-last N`: export the average of the float weights after each of the last N epochs.
//! - `--init-sparse`: first-layer init scaled for the at most 32 active inputs of 768.
//! - `--loss-power P`: minimise `|sigmoid(out) - target|^P` instead of the squared error.
//! - `--val FILE`: validate on a fixed held-out `.bin` file instead of a split of the training
//!   data, so the validation loss of different nets is comparable.
//! - `--dedupe`: keep only the first copy of each board.
//! - `--sam-rho F`: sharpness-aware minimisation (Foret et al. 2021): each batch takes its Adam
//!   step with the gradient at the weights moved by `F` along the batch gradient (2 passes per
//!   batch).
//! - `--stream [--shuffle-buffer N] [--stream-chunk N]`: read the data in chunks instead of
//!   loading it, so memory is bounded by the shuffle buffer and not by the amount of data (see
//!   the `stream` module).
//! - `--arch v3 [--king-buckets N]`: the v3 input feature set (`lemonate::nnue::InputArch`):
//!   each perspective's board mirrored so its king is on files a-d, and N king buckets (1, 2 or
//!   4, by that king's rank; default 1) of 768 inputs each. The net is written as a v3 file.
//!   `--arch v2` (the default) is the plain 768 inputs.
//! - `--arch v4 [--king-buckets N]`: the v3 inputs with a dense head per output bucket instead
//!   of one output layer (`lemonate::nnue::Head`): pairwise products of each perspective's
//!   clamped accumulator halves, then `H -> L1 -> L2 -> 1` with clipped ReLU (see
//!   [`head_forward`]). The net is written as a v4 file (int8 head weights, int32 biases).
//! - `--factoriser` (with `--king-buckets 2` or `4`): a shared block of 768 inputs on top of the king buckets'
//!   own (`InputArch::MirroredFactored`): every piece activates its bucket's input and the shared one, so what
//!   the buckets have in common is learnt once and each bucket learns only its difference (the standard cure for
//!   king buckets that overfit). The buckets' inputs start at zero. The net is written with the shared block
//!   summed into every bucket, so the file is the plain v3/v4 net and the engine does not change; the `.f32`
//!   keeps the shared block (`--init` it with the same flags).
//! - `--init-ft FILE.f32` (with `--arch v4`): start the feature transformer (first-layer weights
//!   and bias) from a v3 net's `.f32` with the same king buckets and draw the head at random.
//! - `--init FILE.f32 --epochs 0 --quant-report FILE.epd`: also print how far the written
//!   (quantised) net's evaluations are from the float net's on the positions of an EPD file.
//! - `--init FILE.f32 --grow`: start from a narrower net (any hidden width below this build's
//!   `H`, read from the file's size) widened so the quantised net computes exactly the same
//!   function, see [`grow`]. Build with `--features hidden-640` for `H` = 640.
//! - `--init FILE.f32 --epochs 0`: write the starting net (`--out` and its `.f32`) without
//!   training; `--data` is then not needed. With `--grow` this is the grown, untrained net.
//! - `--lr-schedule cosine|linear`: decay the learning rate smoothly, every batch, from `--lr` to
//!   0 over the whole run (by the share of the training samples seen), instead of the default
//!   `step` schedule (x0.3 at 50%, 75% and 90% of the epochs).
//!
//! - `--stream --export-shards DIR --shards N [--shard-range A..B]`: train nothing; write the run's
//!   training data as N randomly mixed files with its validation set and starting weights, for the
//!   GPU trainer (see the `export` module).
//!
//! Every run logs the validation loss against the blended target (`val`, the quantity trained
//! on) and against the game result alone (`val_result`).

mod export;
mod kernels;
mod stream;

use lemonate::nnue::data::{ChessBoard, RECORD_SIZE};
use lemonate::nnue::{
    BUCKETS, HIDDEN, INPUTS, InputArch, L1, L2, MAX_OUTPUT_WEIGHT, NetHeader, Q_ACT, Q_HEAD, QA,
    QB, SCALE, bucket,
};
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::mpsc;
use std::time::Instant;

const H: usize = HIDDEN;
/// Most worker threads `--threads` accepts; each holds a full gradient vector.
const MAX_THREADS: usize = 256;
/// Weights are kept within this bound so the quantised i16 values cannot overflow.
const CLIP: f32 = 1.98;

#[derive(Debug)]
struct Config {
    data: Vec<PathBuf>,
    out: PathBuf,
    epochs: usize,
    threads: usize,
    batch: usize,
    lr: f32,
    wdl: f32,
    seed: u64,
    validation: f64,
    limit: usize,
    /// Print the bucket histogram of the data and exit.
    stats: bool,
    /// Float weights (`.f32`) to start from instead of a random net.
    init: Option<PathBuf>,
    /// `init` is a one-bucket net: copy its output layer into every bucket.
    replicate_output: bool,
    /// `init` is a narrower net: widen it to `H` keeping its function, see [`grow`].
    grow: bool,
    /// Export the mean of the weights after each of the last `avg_last` epochs (0: off, export
    /// the final weights).
    avg_last: usize,
    /// Scale the first-layer init for sparse inputs, see [`init`].
    init_sparse: bool,
    /// `--factoriser`: a shared block of inputs added to every king bucket's (`InputArch::MirroredFactored`).
    factoriser: bool,
    /// Exponent of the error in the loss; 2 is the squared error.
    loss_power: f32,
    /// A fixed validation file (never trained on) used instead of the split of the data.
    val_file: Option<PathBuf>,
    /// Drop every board that repeats an earlier one.
    dedupe: bool,
    /// Sharpness-aware minimisation radius (0: off), see [`sam_perturb`].
    sam_rho: f32,
    /// Read the data in chunks instead of holding it, see the `stream` module.
    stream: bool,
    /// Positions the streaming shuffle buffer holds.
    shuffle_buffer: usize,
    /// Positions per chunk, the unit the streaming mode reads and orders.
    stream_chunk: usize,
    /// Input feature set (`--arch`, `--king-buckets`).
    arch: InputArch,
    /// How the learning rate falls over the run (`--lr-schedule`).
    lr_schedule: LrSchedule,
    /// A dense head instead of one output layer per bucket (`--arch v4`).
    head: bool,
    /// `--init-ft`: a v3 net's `.f32` whose feature transformer a v4 run starts from.
    init_ft: Option<PathBuf>,
    /// `--quant-report`: an EPD file to compare the float and the quantised net on.
    quant_report: Option<PathBuf>,
    /// `--export-shards`: write the data for the GPU trainer instead of training.
    export: Option<export::Export>,
}

/// The learning-rate schedule: `Step` is the long-standing default (per epoch), the others are
/// smooth, evaluated per batch from the share of the run's samples already trained on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LrSchedule {
    Step,
    Cosine,
    Linear,
}

impl LrSchedule {
    fn parse(name: &str) -> Option<LrSchedule> {
        match name {
            "step" => Some(LrSchedule::Step),
            "cosine" => Some(LrSchedule::Cosine),
            "linear" => Some(LrSchedule::Linear),
            _ => None,
        }
    }
}

impl Default for Config {
    fn default() -> Self {
        Config {
            data: Vec::new(),
            out: PathBuf::new(),
            epochs: 40,
            threads: 4,
            batch: 16384,
            lr: 0.001,
            wdl: 0.25,
            seed: 1,
            validation: 0.01,
            limit: usize::MAX,
            stats: false,
            init: None,
            replicate_output: false,
            grow: false,
            avg_last: 0,
            init_sparse: false,
            factoriser: false,
            loss_power: 2.0,
            val_file: None,
            dedupe: false,
            sam_rho: 0.0,
            stream: false,
            shuffle_buffer: stream::DEFAULT_SHUFFLE_BUFFER,
            stream_chunk: stream::DEFAULT_CHUNK,
            arch: InputArch::Plain,
            lr_schedule: LrSchedule::Step,
            head: false,
            init_ft: None,
            quant_report: None,
            export: None,
        }
    }
}

const USAGE: &str = "usage: nnue-trainer --data DIR [--data DIR ...] --out FILE [--epochs 40] \
[--threads 4] [--batch 16384] [--lr 0.001] [--wdl 0.25] [--seed 1] [--validation 0.01] [--limit N] \
[--init FILE.f32 [--replicate-output | --grow]] [--avg-last N] [--init-sparse] [--loss-power 2.0] \
[--val FILE.bin] [--dedupe] [--sam-rho 0] [--arch v2|v3|v4] [--king-buckets 1|2|4] \
[--init-ft FILE.f32] [--factoriser] [--quant-report FILE.epd (with --epochs 0)] \
[--lr-schedule step|cosine|linear] \
[--stream [--shuffle-buffer 50000000] [--stream-chunk 65536] \
[--export-shards DIR --shards N [--shard-range A..B] (instead of --out)]]
       nnue-trainer --data DIR [--data DIR ...] --stats [--limit N]";

fn parse_args() -> Result<Config, String> {
    parse_from(&std::env::args().skip(1).collect::<Vec<String>>())
}

fn parse_from(args: &[String]) -> Result<Config, String> {
    let mut cfg = Config::default();
    let mut validation_given = false;
    // The first of --shuffle-buffer and --stream-chunk on the line; both need --stream.
    let mut stream_only: Option<&str> = None;
    let mut arch_name = String::from("v2");
    let mut king_buckets: Option<u8> = None;
    let mut export_dir: Option<PathBuf> = None;
    let mut shards: Option<usize> = None;
    let mut shard_range: Option<Range<usize>> = None;
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--stats" => {
                cfg.stats = true;
                continue;
            }
            "--replicate-output" => {
                cfg.replicate_output = true;
                continue;
            }
            "--grow" => {
                cfg.grow = true;
                continue;
            }
            "--init-sparse" => {
                cfg.init_sparse = true;
                continue;
            }
            "--factoriser" => {
                cfg.factoriser = true;
                continue;
            }
            "--dedupe" => {
                cfg.dedupe = true;
                continue;
            }
            "--stream" => {
                cfg.stream = true;
                continue;
            }
            _ => {}
        }
        let v = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
        if v.starts_with("--") {
            return Err(format!("{flag} needs a value, got the flag {v}"));
        }
        let bad = format!("{flag}: bad value {v}");
        match flag.as_str() {
            "--data" => cfg.data.push(PathBuf::from(v)),
            "--out" => cfg.out = PathBuf::from(v),
            "--epochs" => cfg.epochs = v.parse().map_err(|_| bad.clone())?,
            "--threads" => cfg.threads = v.parse().map_err(|_| bad.clone())?,
            "--batch" => cfg.batch = v.parse().map_err(|_| bad.clone())?,
            "--lr" => cfg.lr = v.parse().map_err(|_| bad.clone())?,
            "--wdl" => cfg.wdl = v.parse().map_err(|_| bad.clone())?,
            "--seed" => cfg.seed = v.parse().map_err(|_| bad.clone())?,
            "--validation" => {
                cfg.validation = v.parse().map_err(|_| bad.clone())?;
                validation_given = true;
            }
            "--val" => cfg.val_file = Some(PathBuf::from(v)),
            "--limit" => cfg.limit = v.parse().map_err(|_| bad.clone())?,
            "--init" => cfg.init = Some(PathBuf::from(v)),
            "--init-ft" => cfg.init_ft = Some(PathBuf::from(v)),
            "--quant-report" => cfg.quant_report = Some(PathBuf::from(v)),
            "--avg-last" => cfg.avg_last = v.parse().map_err(|_| bad.clone())?,
            "--loss-power" => cfg.loss_power = v.parse().map_err(|_| bad.clone())?,
            "--sam-rho" => cfg.sam_rho = v.parse().map_err(|_| bad.clone())?,
            "--arch" => arch_name = v.clone(),
            "--lr-schedule" => {
                cfg.lr_schedule = LrSchedule::parse(v)
                    .ok_or_else(|| format!("--lr-schedule {v} must be step, cosine or linear"))?
            }
            "--export-shards" => export_dir = Some(PathBuf::from(v)),
            "--shards" => shards = Some(v.parse().map_err(|_| bad.clone())?),
            "--shard-range" => {
                shard_range = Some(export::parse_range(v).ok_or_else(|| bad.clone())?)
            }
            "--king-buckets" => king_buckets = Some(v.parse().map_err(|_| bad.clone())?),
            "--shuffle-buffer" => {
                cfg.shuffle_buffer = v.parse().map_err(|_| bad.clone())?;
                stream_only.get_or_insert("--shuffle-buffer");
            }
            "--stream-chunk" => {
                cfg.stream_chunk = v.parse().map_err(|_| bad.clone())?;
                stream_only.get_or_insert("--stream-chunk");
            }
            _ => return Err(format!("unknown flag {flag}")),
        }
    }
    cfg.export = match (export_dir, shards) {
        (Some(dir), Some(shards)) => {
            let range = shard_range.unwrap_or(0..shards);
            if range.is_empty() || range.end > shards {
                return Err(format!(
                    "--shard-range {range:?} is not within --shards {shards}"
                ));
            }
            if !cfg.stream || cfg.val_file.is_some() || !cfg.out.as_os_str().is_empty() {
                return Err(
                    "--export-shards needs --stream and takes neither --val nor --out".into(),
                );
            }
            Some(export::Export { dir, shards, range })
        }
        (None, None) if shard_range.is_none() => None,
        _ => return Err("--export-shards and --shards go together".into()),
    };
    // `--epochs 0 --init FILE` only writes the starting net: it reads no data.
    let export_only =
        !cfg.stats && cfg.epochs == 0 && (cfg.init.is_some() || cfg.init_ft.is_some());
    if cfg.data.is_empty() && !export_only {
        return Err("--data is required".into());
    }
    cfg.head = arch_name == "v4";
    cfg.arch = match (arch_name.as_str(), king_buckets) {
        ("v2", None) => InputArch::Plain,
        ("v2", Some(_)) => return Err("--king-buckets needs --arch v3 or v4".into()),
        ("v3" | "v4", None) => InputArch::Mirrored { king_buckets: 1 },
        ("v3" | "v4", Some(n @ (1 | 2 | 4))) => InputArch::Mirrored { king_buckets: n },
        ("v3" | "v4", Some(n)) => return Err(format!("--king-buckets {n} must be 1, 2 or 4")),
        (a, _) => return Err(format!("--arch {a} must be v2, v3 or v4")),
    };
    if cfg.factoriser {
        let InputArch::Mirrored { king_buckets } = cfg.arch else {
            return Err("--factoriser needs --arch v3 or v4".into());
        };
        if king_buckets < 2 {
            return Err("--factoriser shares weights between king buckets, so it needs --king-buckets 2 or 4".into());
        }
        if cfg.init_ft.is_some() || cfg.grow {
            return Err("--factoriser cannot be combined with --init-ft or --grow".into());
        }
        cfg.arch = InputArch::MirroredFactored { king_buckets };
    }
    if cfg.head && cfg.grow {
        return Err("--grow widens a v2 or v3 net; a v4 head needs this build's width".into());
    }
    if cfg.init_ft.is_some() && !cfg.head {
        return Err(
            "--init-ft starts a v4 net's feature transformer, so it needs --arch v4".into(),
        );
    }
    if cfg.init_ft.is_some() && cfg.init.is_some() {
        return Err("--init-ft and --init cannot be combined (--init takes a whole v4 net)".into());
    }
    if cfg.replicate_output && cfg.arch != InputArch::Plain {
        return Err("--replicate-output widens a one-bucket v1 net, so it needs --arch v2".into());
    }
    if cfg.threads == 0 || cfg.threads > MAX_THREADS {
        return Err(format!("--threads must be 1 to {MAX_THREADS}"));
    }
    if cfg.batch == 0 {
        return Err("--batch must be at least 1".into());
    }
    if cfg.limit == 0 {
        return Err("--limit must be at least 1".into());
    }
    if !cfg.stats {
        if cfg.epochs == 0 && !export_only {
            return Err("--epochs must be at least 1 (0 only with --init or --init-ft)".into());
        }
        if !(cfg.lr.is_finite() && cfg.lr > 0.0) {
            return Err(format!("--lr {} must be a finite number above 0", cfg.lr));
        }
        if !(0.0..=1.0).contains(&cfg.wdl) {
            return Err(format!("--wdl {} must be between 0 and 1", cfg.wdl));
        }
        if !(0.0..1.0).contains(&cfg.validation) {
            return Err(format!(
                "--validation {} must be at least 0 and below 1 (a fraction of the games)",
                cfg.validation
            ));
        }
    }
    if !cfg.stats && cfg.export.is_none() && cfg.out.as_os_str().is_empty() {
        return Err("--out is required (or --stats)".into());
    }
    if cfg.val_file.is_some() && validation_given {
        return Err(
            "--val replaces the validation split, so it cannot be combined with --validation"
                .into(),
        );
    }
    if cfg.replicate_output && cfg.init.is_none() {
        return Err("--replicate-output needs --init".into());
    }
    if cfg.grow && cfg.init.is_none() {
        return Err("--grow needs --init (the narrower net's .f32)".into());
    }
    if cfg.grow && cfg.replicate_output {
        return Err("--grow and --replicate-output cannot be combined".into());
    }
    if cfg.quant_report.is_some() && !export_only {
        return Err(
            "--quant-report checks a written net: use it with --epochs 0 and --init".into(),
        );
    }
    if export_only && cfg.stream {
        return Err("--epochs 0 writes the starting net and reads no data; drop --stream".into());
    }
    if cfg.avg_last > cfg.epochs {
        return Err(format!(
            "--avg-last {} is more than --epochs {}",
            cfg.avg_last, cfg.epochs
        ));
    }
    if cfg.init_sparse && cfg.init_ft.is_some() {
        return Err(
            "--init-sparse has no effect with --init-ft (the first layer comes from the file)"
                .into(),
        );
    }
    if cfg.init_sparse && cfg.init.is_some() {
        return Err("--init-sparse has no effect with --init (weights come from the file)".into());
    }
    if !(cfg.loss_power.is_finite() && cfg.loss_power >= 1.0) {
        return Err(format!(
            "--loss-power {} must be a finite number of at least 1",
            cfg.loss_power
        ));
    }
    if !(cfg.sam_rho.is_finite() && cfg.sam_rho >= 0.0) {
        return Err(format!(
            "--sam-rho {} must be a finite number of at least 0 (0 is off)",
            cfg.sam_rho
        ));
    }
    if let (false, Some(flag)) = (cfg.stream, stream_only) {
        return Err(format!("{flag} only applies with --stream"));
    }
    if cfg.stream {
        if cfg.dedupe {
            return Err(
                "--dedupe cannot be combined with --stream: finding repeated boards \
                        needs every board in memory (--val still counts the training boards \
                        that are in its file)"
                    .into(),
            );
        }
        if cfg.stream_chunk == 0 {
            return Err("--stream-chunk must be at least 1".into());
        }
        if cfg.shuffle_buffer < cfg.stream_chunk {
            return Err(format!(
                "--shuffle-buffer {} must be at least --stream-chunk {}: a whole chunk has to fit in the buffer",
                cfg.shuffle_buffer, cfg.stream_chunk
            ));
        }
    }
    Ok(cfg)
}

/// Most pieces on a board, so most active inputs per perspective (out of `INPUTS`).
const MAX_ACTIVE: usize = 32;

/// Most active inputs of one perspective: every piece, and with a factoriser the piece's shared input as well.
const MAX_INPUTS: usize = 2 * MAX_ACTIVE;

/// One training position's features and target, decoded from its record when used.
struct Sample {
    /// Feature indices from the side to move's view, then the other side's.
    stm: [u16; MAX_INPUTS],
    ntm: [u16; MAX_INPUTS],
    len: usize,
    /// Output bucket, from the piece count.
    bucket: usize,
    target: f32,
}

/// [`decode_for`] with the plain v2 inputs.
#[cfg(test)]
fn decode(cb: &ChessBoard, wdl: f32) -> Sample {
    decode_for(InputArch::Plain, cb, wdl)
}

/// The sample of `cb` with input feature set `arch`. The record is side-to-move relative, so
/// the side to move's view is the record as it is and the other side's is the board flipped
/// (`sq ^ 56`) with the colours swapped; each view's own king square picks its transform.
fn decode_for(arch: InputArch, cb: &ChessBoard, wdl: f32) -> Sample {
    let (stm_king, ntm_king) = (usize::from(cb.ksq), usize::from(cb.opp_ksq));
    let mut s = Sample {
        stm: [0; MAX_INPUTS],
        ntm: [0; MAX_INPUTS],
        len: 0,
        bucket: bucket(cb.occ.count_ones()),
        target: 0.0,
    };
    for (pc, sq) in cb.pieces() {
        let colour = usize::from(pc >> 3);
        let piece = usize::from(pc & 7);
        let sq = usize::from(sq);
        let (a, b) = (
            arch.feature(stm_king, colour, piece, sq),
            arch.feature(ntm_king, colour ^ 1, piece, sq ^ 56),
        );
        s.stm[s.len] = a as u16;
        s.ntm[s.len] = b as u16;
        s.len += 1;
        // The factorised form also activates the input all king buckets share.
        if let (Some(va), Some(vb)) = (arch.virtual_feature(a), arch.virtual_feature(b)) {
            s.stm[s.len] = va as u16;
            s.ntm[s.len] = vb as u16;
            s.len += 1;
        }
    }
    let score = sigmoid(f32::from(cb.score) / SCALE as f32);
    s.target = if cb.has_result() {
        let result = f32::from(cb.result) / 2.0;
        (1.0 - wdl) * score + wdl * result
    } else {
        // No game (an imported evaluation): the score is the whole target.
        score
    };
    s
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// The positions of every `.bin` file under the data directories, with the index of the file
/// each came from (`files[i]` belongs to `boards[i]`).
struct Loaded {
    boards: Vec<ChessBoard>,
    files: Vec<u32>,
}

/// The `.bin` files under `dirs`, sorted by path. A missing directory and a directory without
/// data are errors.
fn bin_files(dirs: &[PathBuf]) -> Result<Vec<PathBuf>, String> {
    let mut files = Vec::new();
    for dir in dirs {
        let entries =
            std::fs::read_dir(dir).map_err(|e| format!("data directory {}: {e}", dir.display()))?;
        let before = files.len();
        for e in entries {
            let p = e
                .map_err(|e| format!("data directory {}: {e}", dir.display()))?
                .path();
            if p.extension().is_some_and(|x| x == "bin") {
                files.push(p);
            }
        }
        if files.len() == before {
            return Err(format!("no .bin files in {}", dir.display()));
        }
    }
    files.sort();
    Ok(files)
}

/// Appends the records of one file's `bytes` to `out`, all tagged with `index` as their file.
/// A length that is not a whole number of records (a truncated copy) and a record that is not a
/// position are errors naming the file.
fn parse_records(
    f: &std::path::Path,
    bytes: &[u8],
    index: u32,
    out: &mut Loaded,
) -> Result<(), String> {
    let (records, rest) = bytes.as_chunks::<RECORD_SIZE>();
    if !rest.is_empty() {
        return Err(format!(
            "{} is {} bytes, not a whole number of {RECORD_SIZE}-byte records (truncated?)",
            f.display(),
            bytes.len()
        ));
    }
    for (i, rec) in records.iter().enumerate() {
        let cb = ChessBoard::from_bytes(rec);
        cb.validate()
            .map_err(|e| format!("{}: record {i}: {e}", f.display()))?;
        out.boards.push(cb);
        out.files.push(index);
    }
    Ok(())
}

/// Reads the `.bin` files of `dirs` in name order, stopping once `limit` positions are in. A
/// missing directory, a directory without data, a file that is not a whole number of records
/// (a truncated copy) and a record that is not a position are all errors naming the file.
fn load_dirs(dirs: &[PathBuf], limit: usize) -> Result<Loaded, String> {
    let files = bin_files(dirs)?;
    let mut out = Loaded {
        boards: Vec::new(),
        files: Vec::new(),
    };
    for (index, f) in files.iter().enumerate() {
        let bytes = std::fs::read(f).map_err(|e| format!("{}: {e}", f.display()))?;
        parse_records(f, &bytes, index as u32, &mut out)?;
        if out.boards.len() >= limit {
            out.boards.truncate(limit);
            out.files.truncate(limit);
            break;
        }
    }
    if out.boards.is_empty() {
        return Err("the data holds no positions".into());
    }
    if u32::try_from(out.boards.len()).is_err() {
        return Err(format!(
            "{} positions are more than the trainer indexes (use --limit)",
            out.boards.len()
        ));
    }
    Ok(out)
}

/// A fixed validation file: its positions and the SHA-256 of its bytes (lower-case hex).
struct ValFile {
    boards: Vec<ChessBoard>,
    sha256: String,
}

/// Reads the held-out validation file `path`, a single `.bin` file of records. It must not be one
/// of the training files (`train_dirs`' own `.bin` files): the point of the file is that no
/// training batch has seen it.
fn load_val_file(path: &std::path::Path, train_dirs: &[PathBuf]) -> Result<ValFile, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("--val {}: {e}", path.display()))?;
    let canon = path
        .canonicalize()
        .map_err(|e| format!("--val {}: {e}", path.display()))?;
    for f in bin_files(train_dirs)? {
        if f.canonicalize().is_ok_and(|c| c == canon) {
            return Err(format!(
                "--val {} is one of the training files; the validation file must be held out",
                path.display()
            ));
        }
    }
    let mut loaded = Loaded {
        boards: Vec::new(),
        files: Vec::new(),
    };
    parse_records(path, &bytes, 0, &mut loaded)?;
    if loaded.boards.is_empty() {
        return Err(format!("--val {} holds no positions", path.display()));
    }
    Ok(ValFile {
        boards: loaded.boards,
        sha256: sha256_hex(&bytes),
    })
}

/// The identity of a board for `--dedupe` and the `--val` overlap count: a 64-bit hash of the
/// 24 board bytes (occupancy and piece nibbles), not the score, result or game id. Pieces are
/// side-to-move relative, so a position and its colour mirror with the other side to move are
/// the same board to the net, and the same key. With 100M positions the chance of one false
/// match is about 3 in 10,000.
fn board_key(cb: &ChessBoard) -> u64 {
    cb.board_key()
}

/// Removes every board that repeats an earlier one (the first copy stays, order is kept) and
/// returns how many went. With `exclude`, boards whose key is in it go as well, first copy or not
/// (the positions of the validation file, which training must not see).
fn dedupe(data: &mut Loaded, exclude: &HashSet<u64>) -> usize {
    let before = data.boards.len();
    let mut seen: HashSet<u64> = HashSet::with_capacity(before);
    let keep: Vec<bool> = data
        .boards
        .iter()
        .map(|b| {
            let k = board_key(b);
            !exclude.contains(&k) && seen.insert(k)
        })
        .collect();
    let mut i = 0;
    data.boards.retain(|_| {
        i += 1;
        keep[i - 1]
    });
    i = 0;
    data.files.retain(|_| {
        i += 1;
        keep[i - 1]
    });
    before - data.boards.len()
}

/// SHA-256 of `data` as lower-case hex (FIPS 180-4), for the `--val` file's identity in the log.
fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    // Message, a 1 bit, zeros, then the bit length as a big-endian u64, in whole 64-byte blocks.
    let mut tail = data[data.len() - data.len() % 64..].to_vec();
    tail.push(0x80);
    while tail.len() % 64 != 56 {
        tail.push(0);
    }
    tail.extend_from_slice(&((data.len() as u64) * 8).to_be_bytes());
    let whole = &data[..data.len() - data.len() % 64];
    for block in whole
        .as_chunks::<64>()
        .0
        .iter()
        .chain(tail.as_chunks::<64>().0)
    {
        let mut w = [0u32; 64];
        for (i, c) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*c);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let mut v = h;
        for i in 0..64 {
            let s1 = v[4].rotate_right(6) ^ v[4].rotate_right(11) ^ v[4].rotate_right(25);
            let ch = (v[4] & v[5]) ^ (!v[4] & v[6]);
            let t1 = v[7]
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = v[0].rotate_right(2) ^ v[0].rotate_right(13) ^ v[0].rotate_right(22);
            let maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            let t2 = s0.wrapping_add(maj);
            v = [
                t1.wrapping_add(t2),
                v[0],
                v[1],
                v[2],
                v[3].wrapping_add(t1),
                v[4],
                v[5],
                v[6],
            ];
        }
        for (a, b) in h.iter_mut().zip(v) {
            *a = a.wrapping_add(b);
        }
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

/// Picks the games of the validation set: `sizes[g]` is the number of positions of game `g`
/// (games in order of first appearance) and `total` the number of positions in all. Games are
/// taken in a seeded random order until about `fraction` of the positions (at most 200,000) are
/// chosen; a game that would take the set past twice that, or leave nothing to train on, is left
/// out. Returns which games are in, the positions they hold and how many games there are. Both
/// the in-memory split and `--stream` call this, so they hold out the same games for a seed.
fn choose_val_games(
    sizes: &[usize],
    total: usize,
    fraction: f64,
    rng: &mut Rng,
) -> (Vec<bool>, usize, usize) {
    let target = ((total as f64 * fraction) as usize).min(200_000);
    let mut order: Vec<usize> = (0..sizes.len()).collect();
    rng.shuffle(&mut order);
    let mut chosen = vec![false; sizes.len()];
    let (mut taken, mut n_games) = (0, 0);
    for g in order {
        if taken >= target {
            break;
        }
        let len = sizes[g];
        if taken + len > 2 * target || taken + len >= total {
            continue;
        }
        taken += len;
        n_games += 1;
        chosen[g] = true;
    }
    (chosen, taken, n_games)
}

/// Splits off a validation set made of whole games, so no game has positions on both sides.
///
/// A position's game is its file and the game id `datagen` stores in the record (see
/// `ChessBoard::game_id`). Files from before that hold id 0 throughout, so for them a game is a
/// whole file: coarser, but still never split. Games are picked in a seeded random order until
/// about `fraction` of the positions (at most 200,000) are chosen; a game that would take the
/// set past twice that, or leave nothing to train on, is left out. Returns `(validation, train)`
/// and the number of games in the validation set.
fn split_by_game(
    data: Loaded,
    fraction: f64,
    rng: &mut Rng,
) -> (Vec<ChessBoard>, Vec<ChessBoard>, usize) {
    let Loaded { mut boards, files } = data;
    let total = boards.len();
    // Games in order of first appearance, each a list of runs of consecutive positions.
    let mut index: HashMap<(u32, u32), usize> = HashMap::new();
    let mut games: Vec<(usize, Vec<Range<usize>>)> = Vec::new();
    let mut start = 0;
    while start < total {
        let key = (files[start], boards[start].game_id());
        let mut end = start + 1;
        while end < total && (files[end], boards[end].game_id()) == key {
            end += 1;
        }
        let g = *index.entry(key).or_insert_with(|| {
            games.push((0, Vec::new()));
            games.len() - 1
        });
        games[g].0 += end - start;
        games[g].1.push(start..end);
        start = end;
    }
    let sizes: Vec<usize> = games.iter().map(|g| g.0).collect();
    let (val_game, taken, n_games) = choose_val_games(&sizes, total, fraction, rng);
    let mut is_val = vec![false; total];
    for (g, (_, runs)) in games.iter().enumerate() {
        if val_game[g] {
            for r in runs {
                is_val[r.clone()].fill(true);
            }
        }
    }
    let mut val = Vec::with_capacity(taken);
    let mut i = 0;
    boards.retain(|b| {
        let v = is_val[i];
        i += 1;
        if v {
            val.push(*b);
        }
        !v
    });
    (val, boards, n_games)
}

/// xorshift64*; drives the shuffles and the initial weights.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn uniform(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = (self.next() % (i as u64 + 1)) as usize;
            v.swap(i, j);
        }
    }
}

/// All trainable parameters, flat: feature weights `[INPUTS][H]`, feature bias `[H]`,
/// output weights `[BUCKETS][2H]` (side to move first), output bias `[BUCKETS]`.
const FW: usize = 0;
const FB: usize = FW + INPUTS * H;
const OW: usize = FB + H;
const OB: usize = OW + BUCKETS * 2 * H;
const PARAMS: usize = OB + BUCKETS;
/// Parameters of the one-bucket (v1) layout, the `.f32` files of nets 1-8.
const V1_PARAMS: usize = OW + 2 * H + 1;

/// Parameters of one output bucket's dense head (v4), in the engine file's order: L1 weights
/// `[L1][H]`, L1 bias `[L1]`, L2 weights `[L2][L1]`, L2 bias `[L2]`, output weights `[L2]`,
/// output bias.
const HEAD: usize = L1 * H + L1 + L2 * L1 + L2 + L2 + 1;
/// Offsets inside a bucket's head block.
const HW1: usize = 0;
const HB1: usize = HW1 + L1 * H;
const HW2: usize = HB1 + L1;
const HB2: usize = HW2 + L2 * L1;
const HW3: usize = HB2 + L2;
const HB3: usize = HW3 + L2;
const _: () = assert!(HB3 + 1 == HEAD);
/// Parameters after the feature weights: flat (bias, output layer) and dense head (bias, heads).
const FLAT_TAIL: usize = H + BUCKETS * 2 * H + BUCKETS;
const HEAD_TAIL: usize = H + BUCKETS * HEAD;
// `Layout::of` tells the two apart by the remainder modulo H.
const _: () = assert!(FLAT_TAIL % H != HEAD_TAIL % H);

/// Offsets of the parameter blocks for any input count; the constants above are those of the
/// plain 768 inputs. The order is the same for every feature set, so the `.f32` file is the
/// engine file's order in f32: feature weights `[inputs][H]`, feature bias, output weights,
/// output bias. With a dense head (`head`, v4) the output layer is replaced by `BUCKETS` head
/// blocks of [`HEAD`] parameters starting at `ow`; `ob` is then `params` (no output bias block).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Layout {
    fb: usize,
    ow: usize,
    ob: usize,
    params: usize,
    head: bool,
}

impl Layout {
    const fn new(arch: InputArch) -> Layout {
        Layout::with_inputs(arch.inputs(), false)
    }

    /// The layout of a v4 net (dense head) with inputs `arch`.
    const fn dense(arch: InputArch) -> Layout {
        Layout::with_inputs(arch.inputs(), true)
    }

    /// [`new`](Self::new) or [`dense`](Self::dense).
    const fn for_net(arch: InputArch, head: bool) -> Layout {
        Layout::with_inputs(arch.inputs(), head)
    }

    const fn with_inputs(inputs: usize, head: bool) -> Layout {
        let fb = FW + inputs * H;
        let ow = fb + H;
        if head {
            let params = ow + BUCKETS * HEAD;
            return Layout {
                fb,
                ow,
                ob: params,
                params,
                head,
            };
        }
        let ob = ow + BUCKETS * 2 * H;
        Layout {
            fb,
            ow,
            ob,
            params: ob + BUCKETS,
            head,
        }
    }

    /// The layout of a parameter vector of `len` weights (one made by [`init_for`] or
    /// [`init_dense`]): the tail after the feature weights tells flat from dense.
    #[inline]
    const fn of(len: usize) -> Layout {
        if len >= FLAT_TAIL && (len - FLAT_TAIL).is_multiple_of(H) {
            Layout::with_inputs((len - FLAT_TAIL) / H, false)
        } else {
            Layout::with_inputs((len - HEAD_TAIL) / H, true)
        }
    }

    /// Bucket `b`'s head block (dense layouts).
    #[inline]
    fn head_block(self, b: usize) -> std::ops::Range<usize> {
        let start = self.ow + b * HEAD;
        start..start + HEAD
    }
}

/// Random starting weights.
///
/// The first layer is uniform in `+-a`, so each weight has variance `a^2 / 3`. A dense layer
/// takes `a = 1/sqrt(fan_in)` (fan in 768) on the assumption that all `fan_in` inputs carry
/// unit-variance values, which makes a hidden pre-activation (bias zero) have variance
/// `fan_in * a^2 / 3 = 1/3`. The real inputs are one-hot: at most `MAX_ACTIVE = 32` of the 768
/// are 1 and the rest 0, so the pre-activation is the sum of only `k <= 32` weights and the
/// dense init leaves it with variance `k/768 * 1/3`, 24 times too small at `k = 32`.
/// `sparse` sizes the first layer for `k = MAX_ACTIVE` instead: `a = 1/sqrt(MAX_ACTIVE)`, so
/// `Var(pre) = MAX_ACTIVE * a^2 / 3 = 1/3`, the value the dense init assumes (a board with
/// fewer pieces gets proportionally less). The output layer is the same either way.
///
/// A v3 net draws its larger first layer with the same bound: only one king bucket's 768
/// inputs are active in a position, so the fan in a hidden neuron sees is unchanged.
#[cfg(test)]
fn init(rng: &mut Rng, sparse: bool) -> Vec<f32> {
    init_for(InputArch::Plain, rng, sparse)
}

/// [`init`] for input feature set `arch`.
fn init_for(arch: InputArch, rng: &mut Rng, sparse: bool) -> Vec<f32> {
    let l = Layout::new(arch);
    let mut p = vec![0f32; l.params];
    // Uniform in +-1/sqrt(fan_in), as for a dense layer (fan in 768 and 2H).
    let fan_in = if sparse { MAX_ACTIVE } else { INPUTS };
    let a = 1.0 / (fan_in as f32).sqrt();
    for w in &mut p[FW..l.fb] {
        *w = (rng.uniform() * 2.0 - 1.0) * a;
    }
    let b = 1.0 / ((2 * H) as f32).sqrt();
    for w in &mut p[l.ow..l.ow + 2 * H] {
        *w = (rng.uniform() * 2.0 - 1.0) * b;
    }
    zero_buckets(arch, &mut p);
    replicate_output(&mut p);
    p
}

/// A factorised net starts with the king buckets' own inputs at zero, so every bucket begins as the shared block alone
/// (the usual start of a net without king buckets) and each learns only what it adds to it.
fn zero_buckets(arch: InputArch, p: &mut [f32]) {
    if let InputArch::MirroredFactored { king_buckets } = arch {
        p[FW..FW + usize::from(king_buckets) * INPUTS * H].fill(0.0);
    }
}

/// Random starting weights of a v4 net (dense head) with inputs `arch`: the feature
/// transformer as in [`init_for`] (or `ft`, the first `fb + H` weights of a v3 net, with
/// `--init-ft`), and one head drawn uniform in `+-1/sqrt(fan_in)` per layer with zero biases,
/// copied into every bucket (as [`init_for`] copies its output layer).
fn init_dense(arch: InputArch, rng: &mut Rng, sparse: bool, ft: Option<&[f32]>) -> Vec<f32> {
    let l = Layout::dense(arch);
    let mut p = vec![0f32; l.params];
    match ft {
        Some(ft) => p[..l.ow].copy_from_slice(&ft[..l.ow]),
        None => {
            let fan_in = if sparse { MAX_ACTIVE } else { INPUTS };
            let a = 1.0 / (fan_in as f32).sqrt();
            for w in &mut p[FW..l.fb] {
                *w = (rng.uniform() * 2.0 - 1.0) * a;
            }
        }
    }
    zero_buckets(arch, &mut p);
    let head = &mut p[l.head_block(0)];
    for (range, fan_in) in [(HW1..HB1, H), (HW2..HB2, L1), (HW3..HB3, L2)] {
        let a = 1.0 / (fan_in as f32).sqrt();
        for w in &mut head[range] {
            *w = (rng.uniform() * 2.0 - 1.0) * a;
        }
    }
    for b in 1..BUCKETS {
        p.copy_within(l.head_block(0), l.head_block(b).start);
    }
    p
}

/// `--init-ft`: the feature transformer (weights and bias) of the v3 net in `path` (inputs
/// `arch`, this build's width), for [`init_dense`].
fn load_ft(arch: InputArch, path: &std::path::Path) -> Result<Vec<f32>, String> {
    let w = read_f32(path)?;
    let flat = Layout::new(arch);
    if w.len() != flat.params {
        return Err(format!(
            "{}: {} weights, expected {} (a v3 net with {} inputs at hidden {H})",
            path.display(),
            w.len(),
            flat.params,
            arch.inputs()
        ));
    }
    Ok(w[..flat.ow].to_vec())
}

/// Copy bucket 0's output row and bias into every other bucket.
fn replicate_output(p: &mut [f32]) {
    let l = Layout::of(p.len());
    for b in 1..BUCKETS {
        p.copy_within(l.ow..l.ow + 2 * H, l.ow + b * 2 * H);
        p[l.ob + b] = p[l.ob];
    }
}

/// Error naming the first weight that is NaN or infinite.
fn check_finite(p: &[f32]) -> Result<(), String> {
    match p.iter().position(|x| !x.is_finite()) {
        Some(i) => Err(format!("weight {i} is {} (not finite)", p[i])),
        None => Ok(()),
    }
}

/// [`load_init_for`] with the plain v2 inputs.
#[cfg(test)]
fn load_init(path: &std::path::Path, replicate: bool) -> Result<Vec<f32>, String> {
    load_init_for(InputArch::Plain, path, replicate)
}

/// Float weights from a `.f32` file written by [`save`] for a net with inputs `arch`. A file of
/// the one-bucket layout (nets 1-8) is widened with `replicate`; it is an error without it, so
/// a bucketed run never starts from a different layout by accident. The file only gives the
/// weight count, so a v2 file also loads as a v3 net with one king bucket (same count): a warm
/// start whose features on the e-h king side then start from the mirrored squares' weights.
#[cfg(test)]
fn load_init_for(
    arch: InputArch,
    path: &std::path::Path,
    replicate: bool,
) -> Result<Vec<f32>, String> {
    load_init_net(arch, false, path, replicate)
}

/// [`load_init_for`] for a flat or (`head`) a dense-head net.
fn load_init_net(
    arch: InputArch,
    head: bool,
    path: &std::path::Path,
    replicate: bool,
) -> Result<Vec<f32>, String> {
    let params = Layout::for_net(arch, head).params;
    let mut w = read_f32(path)?;
    if head {
        return match (w.len(), replicate) {
            (_, true) => Err("--replicate-output widens a one-bucket v1 net, not a v4 one".into()),
            (n, false) if n == params => Ok(w),
            (n, false) => Err(format!(
                "{}: {n} weights, expected {params} for a v4 net (dense head) with {} inputs at \
                 hidden {H}; to start from a v3 net use --init-ft",
                path.display(),
                arch.inputs()
            )),
        };
    }
    match (w.len(), replicate) {
        (n, false) if n == params => Ok(w),
        (V1_PARAMS, true) if arch == InputArch::Plain => {
            let old_bias = w[V1_PARAMS - 1];
            w.truncate(OW + 2 * H);
            w.resize(PARAMS, 0.0);
            w[OB] = old_bias;
            replicate_output(&mut w);
            Ok(w)
        }
        (V1_PARAMS, false) => Err(format!(
            "{} has one output layer; pass --replicate-output to copy it into all {BUCKETS} buckets",
            path.display()
        )),
        (n, true) if n == params => Err(format!(
            "{} already has {BUCKETS} buckets; drop --replicate-output",
            path.display()
        )),
        (n, _) => Err(format!(
            "{}: {n} weights, expected {params} (or {V1_PARAMS} for one bucket) at hidden {H} \
             for {arch:?}",
            path.display()
        )),
    }
}

/// The floats of a `.f32` file (all finite).
fn read_f32(path: &std::path::Path) -> Result<Vec<f32>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let (words, rest) = bytes.as_chunks::<4>();
    if !rest.is_empty() {
        return Err(format!("{}: not a whole number of f32", path.display()));
    }
    let w: Vec<f32> = words.iter().map(|b| f32::from_le_bytes(*b)).collect();
    check_finite(&w).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(w)
}

/// `--init FILE --grow`: the `.f32` of a net with inputs `arch` and fewer hidden neurons than
/// `H` (its width follows from its size), widened by [`grow`]. Returns the weights and the
/// file's width.
fn load_grow_for(
    arch: InputArch,
    path: &std::path::Path,
    rng: &mut Rng,
) -> Result<(Vec<f32>, usize), String> {
    let w = read_f32(path)?;
    // inputs * h + h + BUCKETS * 2h + BUCKETS weights.
    let per_neuron = arch.inputs() + 1 + 2 * BUCKETS;
    let n = w.len();
    if n <= BUCKETS || !(n - BUCKETS).is_multiple_of(per_neuron) {
        return Err(format!(
            "{}: {n} weights is no {BUCKETS}-bucket net with {} inputs at any hidden width",
            path.display(),
            arch.inputs()
        ));
    }
    let h = (n - BUCKETS) / per_neuron;
    if h >= H {
        return Err(format!(
            "{}: hidden {h}; --grow needs a net narrower than this build's {H} \
             (build with --features hidden-640 for 640)",
            path.display()
        ));
    }
    Ok((grow(arch, &w, h, rng), h))
}

/// The weights of a net of hidden width `h < H` (inputs `arch`, the `.f32` order) at width `H`,
/// with neurons `h..H` zero: the same function exactly, in floats and quantised.
fn pad(arch: InputArch, src: &[f32], h: usize) -> Vec<f32> {
    let l = Layout::new(arch);
    let inputs = arch.inputs();
    let (src_ow, src_ob) = (inputs * h + h, inputs * h + h + BUCKETS * 2 * h);
    assert!(h <= H && src.len() == src_ob + BUCKETS);
    let mut p = vec![0f32; l.params];
    for f in 0..=inputs {
        // Row `inputs` is the feature bias.
        p[f * H..][..h].copy_from_slice(&src[f * h..][..h]);
    }
    for half in 0..2 * BUCKETS {
        p[l.ow + half * H..][..h].copy_from_slice(&src[src_ow + half * h..][..h]);
    }
    p[l.ob..].copy_from_slice(&src[src_ob..]);
    p
}

/// `--grow`: net `src` of hidden width `h < H` widened to `H` so that the quantised net
/// computes exactly the same integer function (Net2Net, Chen, Goodfellow and Shlens 2015,
/// arXiv:1511.05641). Each new neuron `k` in `h..H` clones column `j`, spread evenly over
/// `0..h`: the same input weights and bias, so the same accumulator in the engine; each of
/// `j`'s 16 output weights (8 buckets x 2 halves) is split between `j` and `k` in whole
/// quantisation steps that sum to `j`'s old quantised weight, so `j` and `k` together add what
/// `j` did alone. Their halves and the loader's row bound are unchanged too (the parts share
/// the sign of the whole).
///
/// Two clones of one column would otherwise train as one: Adam's step is the same for
/// gradients that differ by a constant factor. So the shares are drawn per weight from
/// [1/4, 3/4] (no fixed ratio between the two columns' gradients), and the clone's input
/// weights and bias are moved by a random amount inside their quantisation cell (the same
/// integer, a different float).
fn grow(arch: InputArch, src: &[f32], h: usize, rng: &mut Rng) -> Vec<f32> {
    assert!(0 < h && h < H, "grow from {h} to {H}");
    let l = Layout::new(arch);
    let mut p = pad(arch, src, h);
    let qb = QB as f32;
    for k in h..H {
        let j = (k - h) * h / (H - h);
        for f in 0..=arch.inputs() {
            p[f * H + k] = jitter(p[f * H + j], QA as f32, rng);
        }
        for half in 0..2 * BUCKETS {
            let o = l.ow + half * H;
            let q = (p[o + j] * qb).round();
            let moved = (q * (0.25 + 0.5 * rng.uniform())).round();
            // Whole multiples of 1/64: exact in f32, so they quantise back to these integers.
            p[o + j] = (q - moved) / qb;
            p[o + k] = moved / qb;
        }
    }
    p
}

/// `x` moved by up to 0.4 of a quantisation step `1/scale` without changing its quantised
/// value `round(x * scale)` (nor leaving the weight clip).
fn jitter(x: f32, scale: f32, rng: &mut Rng) -> f32 {
    let q = (x * scale).round();
    let y = ((q + 0.8 * (rng.uniform() - 0.5)) / scale).clamp(-CLIP, CLIP);
    if (y * scale).round() == q { y } else { x }
}

fn screlu(x: f32) -> f32 {
    let c = x.clamp(0.0, 1.0);
    c * c
}

/// Forward pass; fills the two accumulators and returns the raw output (of the dense head
/// for a v4 layout).
fn forward(p: &[f32], s: &Sample, acc: &mut [f32; 2 * H]) -> f32 {
    accumulate(p, s, acc);
    if Layout::of(p.len()).head {
        return head_forward(p, s.bucket, acc, &mut Acts::default());
    }
    output(p, s, acc)
}

/// Clipped ReLU, the dense head's activation (`lemonate::nnue::Head`).
fn crelu(x: f32) -> f32 {
    x.clamp(0.0, 1.0)
}

/// The dense head's activations of one sample, for the backward pass.
struct Acts {
    /// Pairwise products: the side to move's `H / 2`, then the other side's.
    x: [f32; H],
    z1: [f32; L1],
    h1: [f32; L1],
    z2: [f32; L2],
    h2: [f32; L2],
}

impl Default for Acts {
    fn default() -> Acts {
        Acts {
            x: [0.0; H],
            z1: [0.0; L1],
            h1: [0.0; L1],
            z2: [0.0; L2],
            h2: [0.0; L2],
        }
    }
}

/// The dense head of bucket `bucket` (v4) on filled accumulators: for each perspective
/// `x[i] = crelu(acc[i]) * crelu(acc[i + H / 2])`, then `h1 = crelu(W1 x + b1)`,
/// `h2 = crelu(W2 h1 + b2)` and the output `w3 . h2 + b3`. The engine computes the same with
/// `x` at 127, int8 weights at 64 and int32 sums. Fills `a` for [`head_backward`].
fn head_forward(p: &[f32], bucket: usize, acc: &[f32; 2 * H], a: &mut Acts) -> f32 {
    const HALF: usize = H / 2;
    let hp = &p[Layout::of(p.len()).head_block(bucket)];
    for side in 0..2 {
        let v = &acc[side * H..][..H];
        for i in 0..HALF {
            a.x[side * HALF + i] = crelu(v[i]) * crelu(v[i + HALF]);
        }
    }
    for j in 0..L1 {
        let z = hp[HB1 + j] + dot(&a.x, &hp[HW1 + j * H..][..H]);
        a.z1[j] = z;
        a.h1[j] = crelu(z);
    }
    for j in 0..L2 {
        let z = hp[HB2 + j] + dot(&a.h1, &hp[HW2 + j * L1..][..L1]);
        a.z2[j] = z;
        a.h2[j] = crelu(z);
    }
    hp[HB3] + dot(&a.h2, &hp[HW3..HB3])
}

/// Partial sums [`dot`] keeps: independent chains the compiler turns into vector registers.
const DOT_LANES: usize = 16;
const _: () = assert!(H.is_multiple_of(DOT_LANES) && L1.is_multiple_of(DOT_LANES));
const _: () = assert!(L2.is_multiple_of(DOT_LANES));

/// `sum(a[i] * b[i])` for slices of a multiple of `DOT_LANES` floats, as `DOT_LANES` partial
/// sums (lane `i % DOT_LANES`) added in lane order at the end: a fixed order, so the same bits
/// on every run, and one a single running sum could not vectorise.
#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert!(a.len() == b.len() && a.len().is_multiple_of(DOT_LANES));
    let mut acc = [0f32; DOT_LANES];
    for (x, y) in a
        .as_chunks::<DOT_LANES>()
        .0
        .iter()
        .zip(b.as_chunks::<DOT_LANES>().0)
    {
        for k in 0..DOT_LANES {
            acc[k] += x[k] * y[k];
        }
    }
    acc.iter().sum()
}

/// The backward pass of [`head_forward`] for `d_out` (the loss's derivative by the output):
/// adds the head's gradients into `g` and returns the accumulators' gradient.
fn head_backward(
    p: &[f32],
    bucket: usize,
    acc: &[f32; 2 * H],
    a: &Acts,
    d_out: f32,
    g: &mut [f32],
) -> [f32; 2 * H] {
    const HALF: usize = H / 2;
    let block = Layout::of(p.len()).head_block(bucket);
    let hp = &p[block.clone()];
    let gh = &mut g[block];
    let inside = |z: f32| z > 0.0 && z < 1.0;
    gh[HB3] += d_out;
    let mut d_z2 = [0f32; L2];
    for j in 0..L2 {
        gh[HW3 + j] += d_out * a.h2[j];
        d_z2[j] = if inside(a.z2[j]) {
            d_out * hp[HW3 + j]
        } else {
            0.0
        };
    }
    let mut d_h1 = [0f32; L1];
    for (j, &d) in d_z2.iter().enumerate() {
        if d == 0.0 {
            continue;
        }
        gh[HB2 + j] += d;
        for i in 0..L1 {
            gh[HW2 + j * L1 + i] += d * a.h1[i];
            d_h1[i] += d * hp[HW2 + j * L1 + i];
        }
    }
    let mut d_x = [0f32; H];
    for j in 0..L1 {
        if !inside(a.z1[j]) || d_h1[j] == 0.0 {
            continue;
        }
        let d = d_h1[j];
        gh[HB1 + j] += d;
        let (gw, w) = (&mut gh[HW1 + j * H..][..H], &hp[HW1 + j * H..][..H]);
        for i in 0..H {
            gw[i] += d * a.x[i];
            d_x[i] += d * w[i];
        }
    }
    let mut d_acc = [0f32; 2 * H];
    for side in 0..2 {
        let (v, d) = (&acc[side * H..][..H], &mut d_acc[side * H..][..H]);
        for i in 0..HALF {
            let dx = d_x[side * HALF + i];
            let (lo, hi) = (v[i], v[i + HALF]);
            if inside(lo) {
                d[i] = dx * crelu(hi);
            }
            if inside(hi) {
                d[i + HALF] = dx * crelu(lo);
            }
        }
    }
    d_acc
}

/// Fills the two accumulators of `s`: the feature bias plus each active feature's row.
fn accumulate(p: &[f32], s: &Sample, acc: &mut [f32; 2 * H]) {
    let l = Layout::of(p.len());
    let k = kernels::Kernels::detect();
    let (w, bias) = (&p[FW..l.fb], &p[l.fb..l.ow]);
    let (us, them) = acc.split_at_mut(H);
    kernels::add_rows(k, w, bias, &s.stm[..s.len], us);
    kernels::add_rows(k, w, bias, &s.ntm[..s.len], them);
}

/// The raw output from filled accumulators: the bucket's bias plus the SCReLU products, added
/// one at a time in index order.
fn output(p: &[f32], s: &Sample, acc: &[f32; 2 * H]) -> f32 {
    let l = Layout::of(p.len());
    let ow = &p[l.ow + s.bucket * 2 * H..][..2 * H];
    let mut out = p[l.ob + s.bucket];
    for i in 0..2 * H {
        out += screlu(acc[i]) * ow[i];
    }
    out
}

/// Samples whose forward passes run together in [`part_gradient`]: one per lane of
/// [`kernels::screlu_dots`].
const GROUP: usize = kernels::LANES;

/// [`output`] of `GROUP` samples at once ([`kernels::screlu_dots`]). Each output is the same
/// chain of additions in the same order as [`output`], so the same bits.
fn outputs(p: &[f32], s: &[Sample; GROUP], acc: &[[f32; 2 * H]; GROUP]) -> [f32; GROUP] {
    let l = Layout::of(p.len());
    let ow: [&[f32]; GROUP] = std::array::from_fn(|j| &p[l.ow + s[j].bucket * 2 * H..][..2 * H]);
    let bias: [f32; GROUP] = std::array::from_fn(|j| p[l.ob + s[j].bucket]);
    let acc: [&[f32]; GROUP] = std::array::from_fn(|j| &acc[j][..]);
    kernels::screlu_dots(kernels::Kernels::detect(), acc, ow, bias)
}

/// The loss `|err|^power` and its derivative with respect to `err`. At `power == 2` these are
/// exactly `err * err` and `2 * err`, the arithmetic of the squared-error trainer. The
/// derivative is taken as 0 at `err == 0`, where it is 0 for every `power > 1`.
fn power_loss(err: f32, power: f32) -> (f32, f32) {
    if power == 2.0 {
        (err * err, 2.0 * err)
    } else if err == 0.0 {
        (0.0, 0.0)
    } else {
        let a = err.abs();
        (a.powf(power), power * a.powf(power - 1.0) * err.signum())
    }
}

/// Adds this sample's gradient into `g` and returns its loss (`|err|^power`).
#[cfg(test)]
fn backward(p: &[f32], s: &Sample, g: &mut [f32], acc: &mut [f32; 2 * H], power: f32) -> f32 {
    let out = forward(p, s, acc);
    backward_from(p, s, acc, out, g, power)
}

/// [`backward`] after the forward pass: `acc` and `out` are what [`forward`] gave for `s`.
fn backward_from(
    p: &[f32],
    s: &Sample,
    acc: &[f32; 2 * H],
    out: f32,
    g: &mut [f32],
    power: f32,
) -> f32 {
    let l = Layout::of(p.len());
    if l.head {
        let mut a = Acts::default();
        head_forward(p, s.bucket, acc, &mut a);
        return dense_backward_from(p, s, acc, &a, out, g, power);
    }
    let pred = sigmoid(out);
    let err = pred - s.target;
    let (loss, d_err) = power_loss(err, power);
    let d_out = d_err * pred * (1.0 - pred);
    g[l.ob + s.bucket] += d_out;
    let ow = &p[l.ow + s.bucket * 2 * H..][..2 * H];
    let g_ow = &mut g[l.ow + s.bucket * 2 * H..][..2 * H];
    let mut d_acc = [0f32; 2 * H];
    for i in 0..2 * H {
        let x = acc[i];
        g_ow[i] += d_out * screlu(x);
        d_acc[i] = if x > 0.0 && x < 1.0 {
            d_out * ow[i] * 2.0 * x
        } else {
            0.0
        };
    }
    feature_backward(p, s, &d_acc, g);
    loss
}

/// [`backward_from`] for a dense head: `acc`, `a` and `out` are what [`accumulate`] and
/// [`head_forward`] gave for `s`.
fn dense_backward_from(
    p: &[f32],
    s: &Sample,
    acc: &[f32; 2 * H],
    a: &Acts,
    out: f32,
    g: &mut [f32],
    power: f32,
) -> f32 {
    let pred = sigmoid(out);
    let (loss, d_err) = power_loss(pred - s.target, power);
    let d_out = d_err * pred * (1.0 - pred);
    let d_acc = head_backward(p, s.bucket, acc, a, d_out, g);
    feature_backward(p, s, &d_acc, g);
    loss
}

/// Adds the feature transformer's gradients for the accumulators' gradient `d_acc` into `g`.
fn feature_backward(p: &[f32], s: &Sample, d_acc: &[f32; 2 * H], g: &mut [f32]) {
    let l = Layout::of(p.len());
    let (d_us, d_them) = d_acc.split_at(H);
    for (gb, (a, b)) in g[l.fb..l.ow].iter_mut().zip(d_us.iter().zip(d_them)) {
        *gb += a + b;
    }
    let k = kernels::Kernels::detect();
    let g_w = &mut g[FW..l.fb];
    kernels::scatter_rows(k, g_w, &s.stm[..s.len], d_us);
    kernels::scatter_rows(k, g_w, &s.ntm[..s.len], d_them);
}

#[cfg(test)]
fn loss_only(p: &[f32], s: &Sample, power: f32) -> f32 {
    let mut acc = [0f32; 2 * H];
    let e = sigmoid(forward(p, s, &mut acc)) - s.target;
    power_loss(e, power).0
}

/// Mean loss over `val` against the blended target (`wdl` as in training) and against the game
/// result alone (`result / 2`), both `|error|^power`; NaN for an empty set. The result-only mean
/// runs over the positions that have a result (not `RESULT_NONE`), NaN if none has. The sums run over
/// fixed blocks of positions that are added in order, so the figures do not depend on `threads`
/// and the same weights always give the same bits.
#[cfg(test)]
fn val_losses(p: &[f32], val: &[ChessBoard], wdl: f32, power: f32, threads: usize) -> (f64, f64) {
    val_losses_for(InputArch::Plain, p, val, wdl, power, threads)
}

/// [`val_losses`] for input feature set `arch`.
fn val_losses_for(
    arch: InputArch,
    p: &[f32],
    val: &[ChessBoard],
    wdl: f32,
    power: f32,
    threads: usize,
) -> (f64, f64) {
    const BLOCK: usize = 4096;
    if val.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let block_sum = |blk: &[ChessBoard]| {
        let mut acc = [0f32; 2 * H];
        let (mut blend, mut result, mut with_result) = (0f64, 0f64, 0usize);
        for b in blk {
            let s = decode_for(arch, b, wdl);
            let pred = sigmoid(forward(p, &s, &mut acc));
            blend += f64::from(power_loss(pred - s.target, power).0);
            if b.has_result() {
                result += f64::from(power_loss(pred - f32::from(b.result) / 2.0, power).0);
                with_result += 1;
            }
        }
        (blend, result, with_result)
    };
    let blocks: Vec<&[ChessBoard]> = val.chunks(BLOCK).collect();
    let per = blocks.len().div_ceil(threads.max(1));
    let sums: Vec<(f64, f64, usize)> = std::thread::scope(|s| {
        let handles: Vec<_> = blocks
            .chunks(per)
            .map(|group| s.spawn(|| group.iter().map(|b| block_sum(b)).collect::<Vec<_>>()))
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    });
    let (blend, result, with_result) = sums
        .iter()
        .fold((0.0, 0.0, 0), |(a, b, n), (x, y, m)| (a + x, b + y, n + m));
    let result = if with_result == 0 {
        f64::NAN
    } else {
        result / with_result as f64
    };
    (blend / val.len() as f64, result)
}

/// Running mean of weight vectors, summed in f64 so rounding does not depend on the count.
struct WeightAvg {
    sum: Vec<f64>,
    n: usize,
}

impl WeightAvg {
    fn new(len: usize) -> Self {
        WeightAvg {
            sum: vec![0.0; len],
            n: 0,
        }
    }

    fn add(&mut self, p: &[f32]) {
        assert_eq!(p.len(), self.sum.len());
        for (s, &x) in self.sum.iter_mut().zip(p) {
            *s += f64::from(x);
        }
        self.n += 1;
    }

    /// The mean of everything added so far.
    fn mean(&self) -> Vec<f32> {
        let n = self.n.max(1) as f64;
        self.sum.iter().map(|&s| (s / n) as f32).collect()
    }
}

/// The positions of one batch: picked out of the whole training set by index (the in-memory
/// mode, which shuffles an index list) or already contiguous (the streaming mode, which shuffles
/// the positions of its buffer in place).
#[derive(Clone, Copy)]
enum Batch<'a> {
    Indexed(&'a [ChessBoard], &'a [u32]),
    Slice(&'a [ChessBoard]),
}

impl<'a> Batch<'a> {
    fn len(&self) -> usize {
        match self {
            Batch::Indexed(_, idx) => idx.len(),
            Batch::Slice(boards) => boards.len(),
        }
    }

    fn get(&self, k: usize) -> &'a ChessBoard {
        match *self {
            Batch::Indexed(boards, idx) => &boards[idx[k] as usize],
            Batch::Slice(boards) => &boards[k],
        }
    }
}

/// Gradient of the summed loss over `batch` at `params`: worker `k` of `pool` adds the gradients
/// of the `k`-th slice of the batch into `grads[k]` (in batch order) and writes their summed loss
/// to `losses[k]`. Returns how many slices there are; [`update`] then adds `grads[..used]` in
/// order. The slices depend only on the batch length and `grads.len()`, so the result depends on
/// the data, the weights and the thread count and on nothing else.
#[allow(clippy::too_many_arguments)]
fn batch_gradient(
    pool: &Pool,
    arch: InputArch,
    params: &[f32],
    batch: Batch,
    wdl: f32,
    power: f32,
    grads: &mut [Floats],
    losses: &mut [f64],
) -> usize {
    let per = batch.len().div_ceil(grads.len());
    let parts = (0..batch.len())
        .step_by(per)
        .map(|start| start..(start + per).min(batch.len()));
    let tasks: Vec<Task> = grads
        .iter_mut()
        .zip(losses.iter_mut())
        .zip(parts)
        .map(|((g, loss), part)| -> Task {
            Box::new(move || {
                g.fill(0.0);
                *loss = part_gradient(arch, params, batch, part, wdl, power, g);
            })
        })
        .collect();
    let used = tasks.len();
    pool.run(tasks);
    used
}

/// Adds the gradients of `batch[part]` into `g` and returns their summed loss. [`GROUP`] samples
/// at a time go through the forward pass together (see [`outputs`]); the backward passes and the
/// loss sum then run one sample at a time in batch order, so `g` and the loss get exactly the
/// additions of a one-sample-at-a-time loop. A short last group repeats its last sample in the
/// unused slots, whose results are dropped.
#[allow(clippy::too_many_arguments)]
fn part_gradient(
    arch: InputArch,
    params: &[f32],
    batch: Batch,
    part: Range<usize>,
    wdl: f32,
    power: f32,
    g: &mut [f32],
) -> f64 {
    if Layout::of(params.len()).head {
        // The dense head: one sample at a time, the forward activations kept for the backward.
        let (mut acc, mut a, mut l) = ([0f32; 2 * H], Acts::default(), 0f64);
        for k in part {
            let s = decode_for(arch, batch.get(k), wdl);
            accumulate(params, &s, &mut acc);
            let out = head_forward(params, s.bucket, &acc, &mut a);
            l += f64::from(dense_backward_from(params, &s, &acc, &a, out, g, power));
        }
        return l;
    }
    let mut acc = [[0f32; 2 * H]; GROUP];
    let mut l = 0f64;
    let mut k = part.start;
    while k < part.end {
        let n = GROUP.min(part.end - k);
        let smp: [Sample; GROUP] =
            std::array::from_fn(|j| decode_for(arch, batch.get(k + j.min(n - 1)), wdl));
        for (s, a) in smp.iter().zip(acc.iter_mut()) {
            accumulate(params, s, a);
        }
        let out = outputs(params, &smp, &acc);
        for j in 0..n {
            l += f64::from(backward_from(params, &smp[j], &acc[j], out[j], g, power));
        }
        k += n;
    }
    l
}

/// SAM's ascent step: moves `p` by `rho * g / ||g||`, with `||g||` the L2 norm over all
/// parameters (summed in f64, in index order). Returns false and leaves `p` alone when the
/// gradient is zero or not finite (there is no direction to move in).
fn sam_perturb(p: &mut [f32], g: &[f32], rho: f32) -> bool {
    let norm = g
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt();
    if !(norm.is_finite() && norm > 0.0) {
        return false;
    }
    let k = f64::from(rho) / norm;
    for (w, &x) in p.iter_mut().zip(g) {
        *w += (f64::from(x) * k) as f32;
    }
    true
}

struct Adam {
    m: Vec<f32>,
    v: Vec<f32>,
    t: i32,
}

const B1: f32 = 0.9;
const B2: f32 = 0.999;

impl Adam {
    /// The next Adam step of `p` at learning rate `lr`, for [`update`] to apply.
    fn step<'a>(&'a mut self, p: &'a mut [f32], lr: f32) -> AdamStep<'a> {
        self.t += 1;
        AdamStep {
            p,
            m: &mut self.m,
            v: &mut self.v,
            lr,
            c1: 1.0 - B1.powi(self.t),
            c2: 1.0 - B2.powi(self.t),
        }
    }
}

/// One Adam step: the weights and moments it changes and its bias corrections.
struct AdamStep<'a> {
    p: &'a mut [f32],
    m: &'a mut [f32],
    v: &'a mut [f32],
    lr: f32,
    c1: f32,
    c2: f32,
}

impl<'a> AdamStep<'a> {
    /// Splits off the step of the first `n` weights; `self` keeps the rest.
    fn split_off(&mut self, n: usize) -> AdamStep<'a> {
        AdamStep {
            p: split_off(&mut self.p, n),
            m: split_off(&mut self.m, n),
            v: split_off(&mut self.v, n),
            ..*self
        }
    }

    /// Applies the step with gradient `g` (one entry per weight of this step).
    fn apply(self, g: &[f32]) {
        const EPS: f32 = 1e-8;
        let AdamStep {
            p,
            m,
            v,
            lr,
            c1,
            c2,
        } = self;
        assert_eq!(g.len(), p.len());
        for (((w, m), v), &g) in p.iter_mut().zip(m.iter_mut()).zip(v.iter_mut()).zip(g) {
            *m = B1 * *m + (1.0 - B1) * g;
            *v = B2 * *v + (1.0 - B2) * g * g;
            let step = lr * (*m / c1) / ((*v / c2).sqrt() + EPS);
            *w = (*w - step).clamp(-CLIP, CLIP);
        }
    }
}

/// The first `n` entries of `*s`, leaving the rest in `*s`.
fn split_off<'a>(s: &mut &'a mut [f32], n: usize) -> &'a mut [f32] {
    let (head, tail) = std::mem::take(s).split_at_mut(n);
    *s = tail;
    head
}

/// One pass over the weights, split into a contiguous range per worker of `pool`. With `sum =
/// Some((grads, scale))` it first sets `total = scale * (grads[0] + grads[1] + ...)`, adding the
/// vectors in that order for every weight; then, with `step`, it takes that Adam step with
/// gradient `total`. Each weight's arithmetic is the same whatever the ranges, so the result
/// does not depend on the number of workers.
fn update(
    pool: &Pool,
    sum: Option<(&[Floats], f32)>,
    total: &mut [f32],
    mut step: Option<AdamStep>,
) {
    // Ranges of whole cache lines, so no two workers write to the same line.
    let n = total.len();
    let chunk = n.div_ceil(pool.threads()).next_multiple_of(16);
    let mut rest = total;
    let mut tasks: Vec<Task> = Vec::with_capacity(pool.threads());
    let mut start = 0;
    while start < n {
        let len = chunk.min(n - start);
        let t = split_off(&mut rest, len);
        let part = step.as_mut().map(|s| s.split_off(len));
        tasks.push(Box::new(move || {
            if let Some((grads, scale)) = sum {
                t.fill(0.0);
                for g in grads {
                    t.iter_mut()
                        .zip(&g[start..start + len])
                        .for_each(|(t, x)| *t += x);
                }
                t.iter_mut().for_each(|t| *t *= scale);
            }
            if let Some(part) = part {
                part.apply(t);
            }
        }));
        start += len;
    }
    pool.run(tasks);
}

/// 64 floats' worth of bytes: one cache line, the alignment of [`Floats`].
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([f32; 16]);

/// A vector of floats that starts on a cache line (a large `Vec<f32>` is only 16-byte aligned),
/// so the 32-byte loads and stores of the AVX2 kernels never straddle two lines: a row of the
/// weights or of a gradient is whole cache lines.
struct Floats {
    lines: Vec<Line>,
    len: usize,
}

impl Floats {
    fn zeros(len: usize) -> Floats {
        Floats {
            lines: vec![Line([0.0; 16]); len.div_ceil(16)],
            len,
        }
    }

    fn from_slice(x: &[f32]) -> Floats {
        let mut f = Floats::zeros(x.len());
        f.copy_from_slice(x);
        f
    }
}

impl std::ops::Deref for Floats {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        // SAFETY: a `Line` is 16 floats without padding (`repr(C)`, size 64), so the lines are
        // `16 * lines.len() >= len` contiguous, initialised floats.
        unsafe { std::slice::from_raw_parts(self.lines.as_ptr().cast(), self.len) }
    }
}

impl std::ops::DerefMut for Floats {
    fn deref_mut(&mut self) -> &mut [f32] {
        // SAFETY: as in `deref`, borrowed mutably through `self`.
        unsafe { std::slice::from_raw_parts_mut(self.lines.as_mut_ptr().cast(), self.len) }
    }
}

/// A task for [`Pool::run`], borrowing from the caller for `'a`.
type Task<'a> = Box<dyn FnOnce() + Send + 'a>;

/// Worker threads that live for a whole training run. [`Pool::run`] gives each task to its own
/// worker and returns once all have finished, like `std::thread::scope`, so a minibatch wakes
/// the workers instead of spawning new threads.
struct Pool {
    senders: Vec<mpsc::Sender<Task<'static>>>,
    done: mpsc::Receiver<std::thread::Result<()>>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

impl Pool {
    fn new(threads: usize) -> Pool {
        let (done_tx, done) = mpsc::channel();
        let (senders, workers) = (0..threads)
            .map(|k| {
                let (tx, rx) = mpsc::channel::<Task<'static>>();
                let done_tx = done_tx.clone();
                let worker = std::thread::Builder::new()
                    .name(format!("trainer-{k}"))
                    .spawn(move || {
                        for task in rx {
                            // The task (and what it borrows) is dropped before `done` is sent.
                            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(task));
                            if done_tx.send(r).is_err() {
                                break;
                            }
                        }
                    })
                    .expect("start a trainer worker");
                (tx, worker)
            })
            .unzip();
        Pool {
            senders,
            done,
            workers,
        }
    }

    fn threads(&self) -> usize {
        self.senders.len()
    }

    /// Runs each task on its own worker (at most [`Pool::threads`] tasks) and waits for all of
    /// them. A panic in a task is raised here once every task has finished.
    fn run<'a>(&self, tasks: Vec<Task<'a>>) {
        assert!(tasks.len() <= self.threads(), "more tasks than workers");
        let (mut sent, mut lost) = (0, false);
        for (tx, task) in self.senders.iter().zip(tasks) {
            // SAFETY: only the lifetime changes. The task borrows for `'a`, which lasts until
            // `run` returns; `run` does not return (nor unwind: nothing below panics before the
            // wait ends) until every task that was sent has finished and been dropped, which the
            // worker reports on `done` after the call consumed it.
            let task = unsafe { std::mem::transmute::<Task<'a>, Task<'static>>(task) };
            // A failed send hands the task back, and it is dropped here, inside `'a`.
            match tx.send(task) {
                Ok(()) => sent += 1,
                Err(_) => lost = true,
            }
        }
        let mut panic = None;
        for _ in 0..sent {
            match self.done.recv() {
                Ok(Ok(())) => {}
                Ok(Err(payload)) => {
                    panic.get_or_insert(payload);
                }
                // Every worker has exited, so no task is running any more.
                Err(_) => {
                    lost = true;
                    break;
                }
            }
        }
        if let Some(payload) = panic {
            std::panic::resume_unwind(payload);
        }
        assert!(!lost, "a trainer worker has stopped");
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.senders.clear();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

/// Learning rate for `epoch` (0-based) of the `step` schedule: full rate, then x0.3 at 50%, 75%
/// and 90% of the run.
fn lr_at(cfg: &Config, epoch: usize) -> f32 {
    let f = epoch as f32 / cfg.epochs as f32;
    let drops = [0.5, 0.75, 0.9].iter().filter(|&&d| f >= d).count();
    cfg.lr * 0.3f32.powi(drops as i32)
}

/// Learning rate when a share `progress` (0 to 1) of the run's samples has been trained on:
/// `lr_at` of the epoch for `step`, `lr` falling to 0 along a half cosine or a line otherwise.
fn lr_at_progress(cfg: &Config, epoch: usize, progress: f64) -> f32 {
    let p = progress.clamp(0.0, 1.0);
    match cfg.lr_schedule {
        LrSchedule::Step => lr_at(cfg, epoch),
        LrSchedule::Cosine => cfg.lr * (0.5 * (1.0 + (std::f64::consts::PI * p).cos())) as f32,
        LrSchedule::Linear => cfg.lr * (1.0 - p) as f32,
    }
}

/// The engine's v2 file (see `lemonate::nnue::NetHeader`): the 32-byte header, then little-endian
/// i16 feature weights `[INPUTS][H]` x QA, feature bias `[H]` x QA, output weights
/// `[BUCKETS][2H]` x QB, output bias `[BUCKETS]` x QA*QB.
///
/// A weight that does not fit its quantised range is an error naming it, never a silent clamp:
/// the clip during training keeps every weight inside, so one outside means a bad warm start
/// or a diverged run, and a clamped net would play differently from the one trained.
#[cfg(test)]
fn quantise(p: &[f32]) -> Result<Vec<u8>, String> {
    quantise_for(InputArch::Plain, p)
}

/// [`quantise`] for input feature set `arch`: a v2 file for the plain inputs, v3 otherwise, and
/// v4 for the weights of a dense-head net (by their count).
fn quantise_for(arch: InputArch, p: &[f32]) -> Result<Vec<u8>, String> {
    if let InputArch::MirroredFactored { king_buckets } = arch {
        let folded = fold_factoriser(king_buckets, p)?;
        return quantise_for(InputArch::Mirrored { king_buckets }, &folded);
    }
    if p.len() == Layout::dense(arch).params {
        return quantise_dense(arch, p);
    }
    let l = Layout::new(arch);
    if p.len() != l.params {
        return Err(format!("{} weights, expected {}", p.len(), l.params));
    }
    check_finite(p)?;
    let mut out = Vec::with_capacity(lemonate::nnue::HEADER_SIZE + 2 * l.params);
    out.extend_from_slice(&NetHeader::for_arch(arch).to_bytes());
    let mut block = |name: &str, weights: &[f32], scale: i32, max: i16| {
        for (i, &x) in weights.iter().enumerate() {
            let v = (x * scale as f32).round();
            if v.abs() > f32::from(max) {
                return Err(format!(
                    "{name} {i} is {x}: x {scale} = {v} is outside the quantised range +-{max}"
                ));
            }
            out.extend_from_slice(&(v as i16).to_le_bytes());
        }
        Ok(())
    };
    block("feature weight", &p[FW..l.fb], QA, i16::MAX)?;
    block("feature bias", &p[l.fb..l.ow], QA, i16::MAX)?;
    block("output weight", &p[l.ow..l.ob], QB, MAX_OUTPUT_WEIGHT)?;
    block("output bias", &p[l.ob..], QA * QB, i16::MAX)?;
    // What the engine would do with the file: the only check that covers its whole range
    // rules (the accumulator sums, not just each weight).
    lemonate::nnue::Network::from_bytes(&out)
        .map_err(|e| format!("the engine would not load this net: {e}"))?;
    Ok(out)
}

/// The parameters of a factorised net as those of the plain net with `king_buckets` king buckets: each bucket's input
/// weights plus the shared block's, the shared block dropped. A net made of these evaluates exactly like the factorised
/// one (both sum the same rows for any position).
fn fold_factoriser(king_buckets: u8, p: &[f32]) -> Result<Vec<f32>, String> {
    let arch = InputArch::MirroredFactored { king_buckets };
    let (flat, dense) = (Layout::new(arch).params, Layout::dense(arch).params);
    if p.len() != flat && p.len() != dense {
        return Err(format!("{} weights, expected {flat} or {dense}", p.len()));
    }
    let k = usize::from(king_buckets);
    let block = INPUTS * H;
    let shared = FW + k * block;
    let mut out = Vec::with_capacity(p.len() - block);
    out.extend_from_slice(&p[..shared]);
    for b in 0..k {
        for i in 0..block {
            out[FW + b * block + i] += p[shared + i];
        }
    }
    out.extend_from_slice(&p[shared + block..]);
    Ok(out)
}

/// The engine's v4 file (see `lemonate::nnue::NetHeader`): the header, the feature weights and
/// bias as in v3 (i16 x QA), then per bucket the head: weights as i8 x `Q_HEAD` (64), biases as
/// i32 x `Q_ACT * Q_HEAD` (127 x 64; the activations are stored x 127). Out-of-range weights
/// are an error, as in [`quantise_for`].
fn quantise_dense(arch: InputArch, p: &[f32]) -> Result<Vec<u8>, String> {
    let InputArch::Mirrored { king_buckets } = arch else {
        return Err("a dense head (v4) needs the v3 inputs".into());
    };
    let l = Layout::dense(arch);
    if p.len() != l.params {
        return Err(format!("{} weights, expected {}", p.len(), l.params));
    }
    check_finite(p)?;
    let mut out = Vec::with_capacity(lemonate::nnue::HEADER_SIZE + 2 * l.ow + BUCKETS * HEAD * 2);
    out.extend_from_slice(&NetHeader::dense(king_buckets).to_bytes());
    let quantised = |name: &str, i: usize, x: f32, scale: i32, max: f64| {
        let v = (f64::from(x) * f64::from(scale)).round();
        if v.abs() > max {
            return Err(format!(
                "{name} {i} is {x}: x {scale} = {v} is outside the quantised range +-{max}"
            ));
        }
        Ok(v as i64)
    };
    for (i, &x) in p[FW..l.fb].iter().enumerate() {
        let v = quantised("feature weight", i, x, QA, f64::from(i16::MAX))?;
        out.extend_from_slice(&(v as i16).to_le_bytes());
    }
    for (i, &x) in p[l.fb..l.ow].iter().enumerate() {
        let v = quantised("feature bias", i, x, QA, f64::from(i16::MAX))?;
        out.extend_from_slice(&(v as i16).to_le_bytes());
    }
    let bias_scale = Q_ACT * Q_HEAD;
    for b in 0..BUCKETS {
        let hp = &p[l.head_block(b)];
        let blocks: [(&str, std::ops::Range<usize>, bool); 6] = [
            ("L1 weight", HW1..HB1, false),
            ("L1 bias", HB1..HW2, true),
            ("L2 weight", HW2..HB2, false),
            ("L2 bias", HB2..HW3, true),
            ("output weight", HW3..HB3, false),
            ("output bias", HB3..HEAD, true),
        ];
        for (name, range, bias) in blocks {
            for (i, &x) in hp[range].iter().enumerate() {
                let name = format!("bucket {b} {name}");
                if bias {
                    let max = f64::from(lemonate::nnue::MAX_HEAD_BIAS);
                    let v = quantised(&name, i, x, bias_scale, max)?;
                    out.extend_from_slice(&(v as i32).to_le_bytes());
                } else {
                    let v = quantised(&name, i, x, Q_HEAD, 127.0)?;
                    out.push(v as i8 as u8);
                }
            }
        }
    }
    lemonate::nnue::Network::from_bytes(&out)
        .map_err(|e| format!("the engine would not load this net: {e}"))?;
    Ok(out)
}

/// The boards of an EPD (or FEN-per-line) file: the first four fields of each line that is
/// not empty or a `#` comment.
fn read_epd(path: &std::path::Path) -> Result<Vec<lemonate::Board>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut boards = Vec::new();
    for line in text.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line
            .split(';')
            .next()
            .unwrap_or("")
            .split_whitespace()
            .collect();
        if fields.len() < 4 {
            return Err(format!("{}: not a position: {line}", path.display()));
        }
        let fen = format!("{} 0 1", fields[..4].join(" "));
        boards.push(
            lemonate::Board::from_fen(&fen)
                .map_err(|e| format!("{}: {fen}: {e:?}", path.display()))?,
        );
    }
    Ok(boards)
}

/// `--quant-report`: the float net `p` against the engine reading its quantised file, on the
/// positions of `epd`: mean |eval|, mean and largest |difference|, in centipawns.
fn quant_report(arch: InputArch, p: &[f32], epd: &std::path::Path) -> Result<String, String> {
    let boards = read_epd(epd)?;
    if boards.is_empty() {
        return Err(format!("{}: no positions", epd.display()));
    }
    let net = lemonate::nnue::Network::from_bytes(&quantise_for(arch, p)?)
        .map_err(|e| format!("the engine would not load this net: {e}"))?;
    let (mut size, mut sum, mut max) = (0f64, 0f64, 0f32);
    let mut acc = [0f32; 2 * H];
    for board in &boards {
        let s = decode_for(arch, &ChessBoard::from_board(board, 0, 1), 0.25);
        let float = forward(p, &s, &mut acc) * SCALE as f32;
        let d = (float - net.evaluate(board) as f32).abs();
        size += f64::from(float.abs());
        sum += f64::from(d);
        max = max.max(d);
    }
    let n = boards.len() as f64;
    Ok(format!(
        "quant-report {}: {} positions, mean |eval| {:.1} cp, engine vs float mean |diff| {:.2} cp, max {max:.1} cp",
        epd.display(),
        boards.len(),
        size / n,
        sum / n
    ))
}

fn save(cfg: &Config, p: &[f32], suffix: &str) {
    let net = quantise_for(cfg.arch, p).unwrap_or_else(|e| {
        eprintln!("not writing the net: {e}");
        std::process::exit(1);
    });
    let path = if suffix.is_empty() {
        cfg.out.clone()
    } else {
        cfg.out.with_extension(suffix)
    };
    let tmp = path.with_extension("tmp");
    let mut f = std::fs::File::create(&tmp).expect("create net file");
    f.write_all(&net).expect("write net");
    // The float weights too, to continue training later.
    let raw: Vec<u8> = p.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(path.with_extension("f32"), raw).expect("write f32 weights");
    std::fs::rename(&tmp, &path).expect("rename net file");
}

/// Positions per output bucket.
fn bucket_counts(boards: &[ChessBoard]) -> [u64; BUCKETS] {
    let mut n = [0u64; BUCKETS];
    for b in boards {
        n[bucket(b.occ.count_ones())] += 1;
    }
    n
}

fn print_bucket_stats(counts: &[u64; BUCKETS]) {
    let total: u64 = counts.iter().sum();
    eprintln!("positions per output bucket (pieces, kings included):");
    for (b, &n) in counts.iter().enumerate() {
        let lo = 2 + 4 * b;
        let range = if b == BUCKETS - 1 {
            format!("{lo}+")
        } else {
            format!("{lo}-{}", lo + 3)
        };
        eprintln!(
            "  bucket {b} ({range:>5} pieces) {n:>12} {:>6.2}%",
            100.0 * n as f64 / total.max(1) as f64
        );
    }
    if total > 0 && (counts[0] as f64) < 0.003 * total as f64 {
        eprintln!(
            "  warning: bucket 0 holds under 0.3% of the positions; its output row may be noisy"
        );
    }
}

/// The weights a run starts from: the `--init` file or a random net (exits on a bad file).
fn starting_weights(cfg: &Config, rng: &mut Rng) -> Vec<f32> {
    match &cfg.init {
        Some(path) if cfg.grow => {
            // Its own generator: the data order stays that of a plain `--init` run.
            let mut grow_rng =
                Rng((cfg.seed ^ 0x6772_6f77).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
            let (p, h) = load_grow_for(cfg.arch, path, &mut grow_rng).unwrap_or_else(|e| {
                eprintln!("{e}");
                std::process::exit(2);
            });
            eprintln!(
                "grew {} from hidden {h} to {H}: {} neurons cloned from evenly spaced columns, \
                 output weights split (same quantised function)",
                path.display(),
                H - h
            );
            p
        }
        Some(path) => {
            load_init_net(cfg.arch, cfg.head, path, cfg.replicate_output).unwrap_or_else(|e| {
                eprintln!("{e}");
                std::process::exit(2);
            })
        }
        None if cfg.head => {
            let ft = cfg.init_ft.as_ref().map(|path| {
                load_ft(cfg.arch, path).unwrap_or_else(|e| {
                    eprintln!("{e}");
                    std::process::exit(2);
                })
            });
            init_dense(cfg.arch, rng, cfg.init_sparse, ft.as_deref())
        }
        None => init_for(cfg.arch, rng, cfg.init_sparse),
    }
}

/// Says which recipe options are on.
fn log_recipe(cfg: &Config) {
    if let InputArch::Mirrored { king_buckets } | InputArch::MirroredFactored { king_buckets } =
        cfg.arch
    {
        let shared = if cfg.factoriser {
            ", plus a shared block (factoriser, folded into the buckets when the net is written)"
        } else {
            ""
        };
        eprintln!(
            "inputs v3: mirrored to the king's side, {king_buckets} king bucket(s), {} inputs{shared}",
            cfg.arch.inputs()
        );
    }
    if cfg.head {
        eprintln!(
            "dense head (v4): pairwise products -> {L1} -> {L2} -> 1 per output bucket{}",
            match &cfg.init_ft {
                Some(path) => format!(", feature transformer from {}", path.display()),
                None => String::new(),
            }
        );
    }
    if cfg.loss_power != 2.0 {
        eprintln!(
            "loss |error|^{} (train and val columns use it)",
            cfg.loss_power
        );
    }
    if cfg.sam_rho > 0.0 {
        eprintln!(
            "sharpness-aware minimisation, rho {} (two gradient passes per batch)",
            cfg.sam_rho
        );
    }
    if cfg.avg_last > 0 {
        eprintln!(
            "exporting the mean of the weights after each of the last {} epochs",
            cfg.avg_last
        );
    }
}

fn main() {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{e}\n{USAGE}");
            std::process::exit(2);
        }
    };
    if cfg.epochs == 0 {
        // `--init FILE --epochs 0`: write the starting net (grown with `--grow`) and stop.
        let mut rng = Rng(cfg.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let p = starting_weights(&cfg, &mut rng);
        save(&cfg, &p, "");
        eprintln!(
            "wrote the starting net to {} (and its .f32), hidden {H}, no training",
            cfg.out.display()
        );
        if let Some(epd) = &cfg.quant_report {
            match quant_report(cfg.arch, &p, epd) {
                Ok(line) => println!("{line}"),
                Err(e) => {
                    eprintln!("{e}");
                    std::process::exit(2);
                }
            }
        }
        return;
    }
    if cfg.stream {
        return stream_main(&cfg);
    }
    let t0 = Instant::now();
    let mut rng = Rng(cfg.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let mut data = load_dirs(&cfg.data, cfg.limit).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2);
    });
    let val_file = cfg.val_file.as_ref().map(|path| {
        load_val_file(path, &cfg.data).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(2);
        })
    });
    // The val file's boards, and how many training positions repeat one of them.
    let val_keys: HashSet<u64> = val_file
        .iter()
        .flat_map(|v| v.boards.iter().map(board_key))
        .collect();
    if cfg.dedupe {
        let before = data.boards.len();
        let removed = dedupe(&mut data, &val_keys);
        eprintln!(
            "dedupe: removed {removed} of {before} positions ({:.2}%) that repeat an earlier board{}; {} kept",
            100.0 * removed as f64 / before as f64,
            if val_file.is_some() {
                " or a board of the --val file"
            } else {
                ""
            },
            data.boards.len()
        );
        if data.boards.is_empty() {
            eprintln!("the data holds no positions after --dedupe");
            std::process::exit(2);
        }
    } else if val_file.is_some() {
        let overlap = data
            .boards
            .iter()
            .filter(|b| val_keys.contains(&board_key(b)))
            .count();
        eprintln!(
            "{overlap} of {} training positions are also a board of the --val file (--dedupe removes them)",
            data.boards.len()
        );
    }
    print_bucket_stats(&bucket_counts(&data.boards));
    if cfg.stats {
        return;
    }
    let total = data.boards.len();
    let (val, train) = match val_file {
        Some(v) => {
            eprintln!(
                "validation file {}: {} positions, sha256 {}",
                cfg.val_file.as_ref().unwrap().display(),
                v.boards.len(),
                v.sha256
            );
            eprintln!(
                "loaded {total} positions ({total} train, {} validation from the --val file) in {:.1} s; hidden {H}, {BUCKETS} buckets, {} threads",
                v.boards.len(),
                t0.elapsed().as_secs_f64(),
                cfg.threads
            );
            (v.boards, data.boards)
        }
        None => {
            let (val, train, val_games) = split_by_game(data, cfg.validation, &mut rng);
            eprintln!(
                "loaded {total} positions ({} train, {} validation from {val_games} whole game(s)) in {:.1} s; hidden {H}, {BUCKETS} buckets, {} threads",
                train.len(),
                val.len(),
                t0.elapsed().as_secs_f64(),
                cfg.threads
            );
            (val, train)
        }
    };
    let (val, train) = (&val[..], &train[..]);
    if val.is_empty() && cfg.validation > 0.0 && cfg.val_file.is_none() {
        eprintln!(
            "warning: no validation set: the data has too few games (files without game ids count as one game each)"
        );
    }
    if train.is_empty() {
        eprintln!("no training data");
        std::process::exit(1);
    }

    let p = starting_weights(&cfg, &mut rng);
    log_recipe(&cfg);
    run_training(&cfg, train, val, p, &mut rng, |export| {
        save(&cfg, export, "")
    });
    eprintln!(
        "done in {:.0} s, wrote {}",
        t0.elapsed().as_secs_f64(),
        cfg.out.display()
    );
}

/// `--stream`: the same run as `main`, with the data read in chunks (see the `stream` module).
/// Nothing but the positions of the validation set and one shuffle buffer is held in memory.
fn stream_main(cfg: &Config) {
    let t0 = Instant::now();
    let die = |e: String| -> ! {
        eprintln!("{e}");
        std::process::exit(2);
    };
    // The same seeding and draws as the in-memory run, so the split and the start are the same.
    let mut rng = Rng(cfg.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let files = bin_files(&cfg.data).unwrap_or_else(|e| die(e));
    let val_file = cfg
        .val_file
        .as_ref()
        .map(|path| load_val_file(path, &cfg.data).unwrap_or_else(|e| die(e)));
    let val_keys: HashSet<u64> = val_file
        .iter()
        .flat_map(|v| v.boards.iter().map(board_key))
        .collect();
    let scan =
        stream::scan(&files, cfg.limit, cfg.stream_chunk, &val_keys).unwrap_or_else(|e| die(e));
    let total = scan.total;
    if val_file.is_some() {
        eprintln!(
            "{} of {total} training positions are also a board of the --val file (--dedupe is not available with --stream)",
            scan.overlap
        );
    }
    print_bucket_stats(&scan.buckets);
    if cfg.stats {
        return;
    }
    let (val_games, train_len, taken, val_games_n) = match &val_file {
        Some(v) => {
            eprintln!(
                "validation file {}: {} positions, sha256 {}",
                cfg.val_file.as_ref().unwrap().display(),
                v.boards.len(),
                v.sha256
            );
            (HashSet::new(), total, 0, 0)
        }
        None => {
            let (chosen, taken, n_games) =
                choose_val_games(&scan.sizes, total, cfg.validation, &mut rng);
            let games: HashSet<(u32, u32)> = scan
                .keys
                .iter()
                .zip(&chosen)
                .filter(|(_, c)| **c)
                .map(|(k, _)| *k)
                .collect();
            (games, total - taken, taken, n_games)
        }
    };
    let (units, n_files) = (scan.units.len(), files.len());
    let mut stream = scan.into_stream(val_games, train_len, cfg.shuffle_buffer);
    let val = match val_file {
        Some(v) => v.boards,
        None => stream.extract_val().unwrap_or_else(|e| die(e)),
    };
    if cfg.val_file.is_none() && val.len() != taken {
        die(format!(
            "read {} validation positions, the scan counted {taken}: the data changed since the scan",
            val.len()
        ));
    }
    if cfg.val_file.is_some() {
        eprintln!(
            "loaded {total} positions ({total} train, {} validation from the --val file) in {:.1} s; hidden {H}, {BUCKETS} buckets, {} threads",
            val.len(),
            t0.elapsed().as_secs_f64(),
            cfg.threads
        );
    } else {
        eprintln!(
            "loaded {total} positions ({train_len} train, {} validation from {val_games_n} whole game(s)) in {:.1} s; hidden {H}, {BUCKETS} buckets, {} threads",
            val.len(),
            t0.elapsed().as_secs_f64(),
            cfg.threads
        );
    }
    eprintln!(
        "streaming: shuffle buffer {} positions ({:.2} GB), {units} chunks of up to {} positions in {n_files} file(s); every epoch reads the data once, nothing else is held",
        stream.capacity(),
        stream.capacity().min(total) as f64 * RECORD_SIZE as f64 / 1e9,
        cfg.stream_chunk
    );
    if val.is_empty() && cfg.validation > 0.0 && cfg.val_file.is_none() {
        eprintln!(
            "warning: no validation set: the data has too few games (files without game ids count as one game each)"
        );
    }
    if train_len == 0 {
        eprintln!("no training data");
        std::process::exit(1);
    }

    let p = starting_weights(cfg, &mut rng);
    if let Some(export) = &cfg.export {
        export_run(export, cfg.seed, &mut stream, &val, &p).unwrap_or_else(|e| die(e));
        return;
    }
    log_recipe(cfg);
    let trained = run_epochs(
        cfg,
        train_len,
        &val,
        p,
        |export| save(cfg, export, ""),
        |_, step: &mut dyn FnMut(Batch)| {
            // One RNG per epoch, drawn from the run's: the order is a function of the seed.
            let mut epoch_rng = Rng(rng.next() | 1);
            stream.epoch(&mut epoch_rng, cfg.batch, &mut |b| step(Batch::Slice(b)))
        },
    );
    if let Err(e) = trained {
        eprintln!("{e}");
        std::process::exit(1);
    }
    eprintln!(
        "streamed {} buffers per epoch, at most {} of {} positions at once ({} allocated)",
        stream.blocks(),
        stream.peak(),
        stream.capacity(),
        stream.allocated()
    );
    eprintln!(
        "done in {:.0} s, wrote {}",
        t0.elapsed().as_secs_f64(),
        cfg.out.display()
    );
}

/// `--export-shards`: writes the validation set, the starting weights `p` and the shards, and prints
/// each file's records and content hash (`all` is every training position; over a whole export the
/// shards add up to it).
fn export_run(
    export: &export::Export,
    seed: u64,
    stream: &mut stream::Stream,
    val: &[ChessBoard],
    p: &[f32],
) -> Result<(), String> {
    let dir = &export.dir;
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    export::write_records(&dir.join("val.bin"), val)?;
    let raw: Vec<u8> = p.iter().flat_map(|x| x.to_le_bytes()).collect();
    let init = dir.join("init.f32");
    std::fs::write(&init, raw).map_err(|e| format!("{}: {e}", init.display()))?;
    let (all, tallies) = export::write_shards(stream, export, seed)?;
    println!("all {} {:016x}", all.records, all.sum);
    for (i, t) in export.range.clone().zip(tallies) {
        println!("shard-{i:03} {} {:016x}", t.records, t.sum);
    }
    Ok(())
}

/// Trains `p` for `cfg.epochs` epochs and returns the weights to export. `on_epoch` gets the
/// exported weights after every epoch: the current weights, or with `--avg-last N` the mean of
/// the end-of-epoch weights of the last N epochs seen so far (the epochs before that window
/// export the current weights as without the flag). The averaging only reads the weights, so it
/// never changes the training itself.
fn run_training(
    cfg: &Config,
    train: &[ChessBoard],
    val: &[ChessBoard],
    p: Vec<f32>,
    rng: &mut Rng,
    on_epoch: impl FnMut(&[f32]),
) -> Vec<f32> {
    let mut order: Vec<u32> = (0..train.len() as u32).collect();
    run_epochs(
        cfg,
        train.len(),
        val,
        p,
        on_epoch,
        |_, step: &mut dyn FnMut(Batch)| {
            rng.shuffle(&mut order);
            for batch in order.chunks(cfg.batch) {
                step(Batch::Indexed(train, batch));
            }
            Ok(())
        },
    )
    .expect("the in-memory epochs cannot fail")
}

/// The epoch loop behind both modes. `epoch_batches(epoch, step)` must call `step` once for each
/// batch of the epoch, in order, over `n_train` positions in all; a failure ends the run.
fn run_epochs(
    cfg: &Config,
    n_train: usize,
    val: &[ChessBoard],
    p: Vec<f32>,
    mut on_epoch: impl FnMut(&[f32]),
    mut epoch_batches: impl FnMut(usize, &mut dyn FnMut(Batch)) -> Result<(), String>,
) -> Result<Vec<f32>, String> {
    let wdl = cfg.wdl;
    let power = cfg.loss_power;
    let arch = cfg.arch;
    let params = Layout::for_net(arch, cfg.head).params;
    assert_eq!(p.len(), params, "weights for another input feature set");
    let mut p = Floats::from_slice(&p);
    let mut adam = Adam {
        m: vec![0.0; params],
        v: vec![0.0; params],
        t: 0,
    };
    let pool = Pool::new(cfg.threads);
    let mut grads: Vec<Floats> = (0..cfg.threads).map(|_| Floats::zeros(params)).collect();
    let mut losses = vec![0f64; cfg.threads];
    let mut total = vec![0f32; params];
    let mut saved = if cfg.sam_rho > 0.0 {
        vec![0f32; params]
    } else {
        Vec::new()
    };
    let mut avg = WeightAvg::new(params);
    let mut export = p.to_vec();

    // Samples per run, for the smooth schedules (a batch counts as the samples it holds, so the
    // streaming mode's uneven batches still end the run at 0).
    let run_samples = (cfg.epochs * n_train).max(1) as f64;
    let mut seen = 0usize;
    for epoch in 0..cfg.epochs {
        let te = Instant::now();
        let lr = lr_at_progress(cfg, epoch, seen as f64 / run_samples);
        let mut train_loss = 0f64;
        epoch_batches(epoch, &mut |batch: Batch| {
            let lr = lr_at_progress(cfg, epoch, seen as f64 / run_samples);
            seen += batch.len();
            let scale = 1.0 / batch.len() as f32;
            let used = batch_gradient(&pool, arch, &p, batch, wdl, power, &mut grads, &mut losses);
            train_loss += losses[..used].iter().sum::<f64>();
            let mut sum = Some((&grads[..used], scale));
            if cfg.sam_rho > 0.0 {
                // SAM: the step uses the gradient at the perturbed weights, then the weights
                // go back to where they were. The train loss above is the unperturbed one.
                update(&pool, sum, &mut total, None);
                saved.copy_from_slice(&p);
                sum = if sam_perturb(&mut p, &total, cfg.sam_rho) {
                    let used =
                        batch_gradient(&pool, arch, &p, batch, wdl, power, &mut grads, &mut losses);
                    p.copy_from_slice(&saved);
                    Some((&grads[..used], scale))
                } else {
                    None
                };
            }
            update(&pool, sum, &mut total, Some(adam.step(&mut p, lr)));
        })?;
        let (val_now, val_result) = val_losses_for(arch, &p, val, wdl, power, cfg.threads);
        let secs = te.elapsed().as_secs_f64();
        // A smooth schedule moves within the epoch: say where it ended.
        let lr_end = match cfg.lr_schedule {
            LrSchedule::Step => String::new(),
            _ => format!(
                " lr_end {:.6}",
                lr_at_progress(cfg, epoch, seen as f64 / run_samples)
            ),
        };
        eprintln!(
            "epoch {:>3}/{} lr {lr:.6} train {:.6} val {val_now:.6} val_result {val_result:.6} {secs:.1} s ({:.0} pos/s){lr_end}",
            epoch + 1,
            cfg.epochs,
            train_loss / n_train as f64,
            n_train as f64 / secs
        );
        if cfg.avg_last > 0 && epoch + cfg.avg_last >= cfg.epochs {
            avg.add(&p);
            export = avg.mean();
            let (v, vr) = val_losses_for(arch, &export, val, wdl, power, cfg.threads);
            eprintln!(
                "          mean of the last {} epoch(s): val {v:.6} val_result {vr:.6}",
                avg.n
            );
        } else {
            export.copy_from_slice(&p);
        }
        on_epoch(&export);
    }
    Ok(export)
}

#[cfg(test)]
mod tests {
    use super::*;
    use lemonate::Board;

    /// The analytic gradient of the loss `|err|^power` matches a central finite difference in
    /// every parameter block.
    fn check_gradient(power: f32) {
        check_gradient_for(InputArch::Plain, power);
    }

    fn check_gradient_for(arch: InputArch, power: f32) {
        let mut rng = Rng(42);
        let mut p = init_for(arch, &mut rng, false);
        let l = Layout::new(arch);
        // Larger feature weights so many hidden units sit inside SCReLU's (0, 1) range.
        p[l.fb..l.ow]
            .iter_mut()
            .for_each(|b| *b = 0.3 + 0.4 * rng.uniform());
        // Both kings are on the e-file, so a v3 net uses flipped features in both views.
        let board =
            Board::from_fen("r1bqk2r/pp1nbppp/2p2n2/3p4/3P4/2N1PN2/PPP1BPPP/R1BQK2R b KQkq - 0 1")
                .unwrap();
        let s = decode_for(arch, &ChessBoard::from_board(&board, 85, 2), 0.25);
        let mut g = vec![0f32; l.params];
        let mut acc = [0f32; 2 * H];
        let loss = backward(&p, &s, &mut g, &mut acc, power);
        assert_eq!(loss, loss_only(&p, &s, power));
        // A miss far from zero, where the power loss differs most from the squared error.
        let miss = sigmoid(forward(&p, &s, &mut acc)) - s.target;
        assert!(miss.abs() > 0.05, "miss {miss}");

        let checks = [
            FW + s.stm[3] as usize * H + 7,
            FW + s.ntm[5] as usize * H + 100,
            l.fb + 11,
            l.ow + s.bucket * 2 * H + 3,
            l.ow + s.bucket * 2 * H + H + 40,
            l.ob + s.bucket,
        ];
        assert!(
            checks.iter().all(|&i| g[i] != 0.0),
            "a checked gradient is zero, so the test proves nothing"
        );
        for i in checks {
            let eps = 1e-3f32;
            let mut q = p.clone();
            q[i] += eps;
            let up = loss_only(&q, &s, power);
            q[i] -= 2.0 * eps;
            let down = loss_only(&q, &s, power);
            let numeric = (up - down) / (2.0 * eps);
            let tol = 1e-4 + 0.05 * numeric.abs().max(g[i].abs());
            assert!(
                (numeric - g[i]).abs() <= tol,
                "param {i}: analytic {} numeric {numeric}",
                g[i]
            );
        }
    }

    #[test]
    fn gradient_matches_finite_difference() {
        check_gradient(2.0);
    }

    /// The v3 layouts put the bias and output layer after a larger first layer; the gradient
    /// lands on the right weights in each.
    #[test]
    fn v3_gradient_matches_finite_difference() {
        for king_buckets in [1, 4] {
            check_gradient_for(InputArch::Mirrored { king_buckets }, 2.0);
            check_gradient_for(InputArch::MirroredFactored { king_buckets }, 2.0);
        }
    }

    /// Powers on both sides of 2, including 1 (absolute error) and a large one.
    #[test]
    fn power_loss_gradient_matches_finite_difference() {
        for power in [1.0, 1.5, 2.4, 3.0] {
            check_gradient(power);
        }
    }

    /// `power_loss` is `|e|^P` with derivative `P |e|^(P-1) sign(e)`, and at P = 2 exactly the
    /// squared error's `e * e` and `2 e` (the default path must not change a bit).
    #[test]
    fn power_loss_values() {
        for e in [-0.9f32, -0.3, -1e-3, 0.0, 0.02, 0.5, 1.0] {
            assert_eq!(power_loss(e, 2.0), (e * e, 2.0 * e));
        }
        let (l, d) = power_loss(-0.5, 2.4);
        assert!((l - 0.5f32.powf(2.4)).abs() < 1e-7, "{l}");
        assert!((d + 2.4 * 0.5f32.powf(1.4)).abs() < 1e-6, "{d}");
        assert_eq!(power_loss(0.0, 2.4), (0.0, 0.0));
        // A larger power weighs a large miss more and a small one less than the squared error.
        assert!(power_loss(0.9, 2.4).0 / power_loss(0.9, 2.0).0 > 0.9f32.powf(0.4) - 1e-6);
        assert!(power_loss(0.1, 2.4).0 < power_loss(0.1, 2.0).0);
    }

    /// The pool runs tasks that borrow from the caller, again and again on the same workers, and
    /// a task's panic reaches the caller only once the other tasks have finished.
    #[test]
    fn pool_runs_borrowed_tasks_and_reports_panics() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let pool = Pool::new(3);
        let mut out = [0u64; 3];
        for round in 1..=50u64 {
            let tasks: Vec<Task> = out
                .iter_mut()
                .zip(1u64..)
                .map(|(o, k)| -> Task { Box::new(move || *o += round * k) })
                .collect();
            pool.run(tasks);
        }
        assert_eq!(out, [1275, 2550, 3825]);

        let finished = AtomicUsize::new(0);
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let tasks: Vec<Task> = (0..3)
                .map(|k| -> Task {
                    let finished = &finished;
                    Box::new(move || {
                        assert_ne!(k, 1, "task 1 fails");
                        finished.fetch_add(1, Ordering::Relaxed);
                    })
                })
                .collect();
            pool.run(tasks);
        }));
        let message = caught.expect_err("the panic is passed on");
        let message = message
            .downcast_ref::<String>()
            .expect("a formatted message");
        assert!(message.contains("task 1 fails"), "{message}");
        assert_eq!(finished.load(Ordering::Relaxed), 2);

        // The workers are still there after a panic.
        let mut after = 0;
        pool.run(vec![Box::new(|| after = 9)]);
        assert_eq!(after, 9);
    }

    /// The parallel gradient sum and Adam step give the bits of the serial loops they replace,
    /// for any thread count and a length that the workers split unevenly.
    #[test]
    #[allow(clippy::needless_range_loop)] // the old loop, kept as it was
    fn parallel_update_matches_the_serial_loops() {
        let n = 1003;
        let mut rng = Rng(5);
        let grads: Vec<Floats> = (0..5)
            .map(|_| Floats::from_slice(&(0..n).map(|_| rng.uniform() - 0.5).collect::<Vec<_>>()))
            .collect();
        let p0: Vec<f32> = (0..n).map(|_| 4.0 * rng.uniform() - 2.0).collect();
        let (scale, lr) = (1.0 / 7.0, 0.05);
        // The trainer's serial loops before the pool.
        let serial_total = |grads: &[Floats]| {
            let mut total = vec![0f32; n];
            for g in grads {
                total.iter_mut().zip(g.iter()).for_each(|(t, x)| *t += x);
            }
            total.iter_mut().for_each(|t| *t *= scale);
            total
        };
        let total = serial_total(&grads);
        let (mut p, mut m, mut v) = (p0.clone(), vec![0f32; n], vec![0f32; n]);
        for t in 1..=3 {
            let (c1, c2) = (1.0 - B1.powi(t), 1.0 - B2.powi(t));
            for i in 0..n {
                m[i] = B1 * m[i] + (1.0 - B1) * total[i];
                v[i] = B2 * v[i] + (1.0 - B2) * total[i] * total[i];
                let step = lr * (m[i] / c1) / ((v[i] / c2).sqrt() + 1e-8);
                p[i] = (p[i] - step).clamp(-CLIP, CLIP);
            }
        }
        assert!(
            p.iter().any(|&w| w.abs() == CLIP),
            "no weight reaches the clip"
        );
        let bits = |x: &[f32]| x.iter().map(|w| w.to_bits()).collect::<Vec<_>>();
        for threads in [1, 2, 3, 7, 64] {
            let pool = Pool::new(threads);
            let mut got_total = vec![f32::NAN; n];
            update(&pool, Some((&grads, scale)), &mut got_total, None);
            assert_eq!(bits(&got_total), bits(&total), "sum, {threads} threads");
            let mut adam = Adam {
                m: vec![0.0; n],
                v: vec![0.0; n],
                t: 0,
            };
            let mut got = p0.clone();
            for _ in 0..3 {
                update(
                    &pool,
                    Some((&grads, scale)),
                    &mut got_total,
                    Some(adam.step(&mut got, lr)),
                );
            }
            assert_eq!(bits(&got), bits(&p), "weights, {threads} threads");
            assert_eq!(bits(&adam.m), bits(&m), "m, {threads} threads");
            assert_eq!(bits(&adam.v), bits(&v), "v, {threads} threads");
            // A step without a new sum uses `total` as it is.
            let mut again = p.clone();
            update(&pool, None, &mut got_total, Some(adam.step(&mut again, lr)));
            assert_ne!(bits(&again), bits(&p), "{threads} threads");
        }
    }

    #[test]
    fn floats_start_on_a_cache_line_and_keep_their_length() {
        for len in [0, 1, 16, 1003] {
            let x: Vec<f32> = (0..len).map(|i| i as f32).collect();
            let f = Floats::from_slice(&x);
            assert_eq!(f.as_ptr() as usize % 64, 0, "{len}");
            assert_eq!(&f[..], &x[..]);
        }
    }

    /// Running the forward passes in groups leaves the gradient and the loss of a
    /// one-sample-at-a-time loop unchanged to the bit, short last groups included.
    #[test]
    fn grouped_part_gradient_matches_one_sample_at_a_time() {
        let data = tiny_data();
        let mut rng = Rng(9);
        let mut p = init(&mut rng, false);
        // Feature biases inside SCReLU's (0, 1) range, so the first layer gets gradient too.
        p[FB..OW]
            .iter_mut()
            .for_each(|b| *b = 0.3 + 0.4 * rng.uniform());
        for part in [0..1, 3..8, 10..21, 0..data.len()] {
            let mut want = vec![0f32; PARAMS];
            let mut want_loss = 0f64;
            for b in &data[part.clone()] {
                let s = decode(b, 0.25);
                want_loss += f64::from(backward(&p, &s, &mut want, &mut [0f32; 2 * H], 2.0));
            }
            assert!(want[FW..FB].iter().any(|&x| x != 0.0), "{part:?}");
            let mut got = vec![0f32; PARAMS];
            let batch = Batch::Slice(&data);
            let got_loss = part_gradient(
                InputArch::Plain,
                &p,
                batch,
                part.clone(),
                0.25,
                2.0,
                &mut got,
            );
            assert_eq!(got_loss.to_bits(), want_loss.to_bits(), "{part:?}");
            let differ = got
                .iter()
                .zip(&want)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(differ, 0, "{part:?}");
        }
    }

    /// Mean of known weight vectors, in any count.
    #[test]
    fn weight_average_is_the_mean() {
        let mut avg = WeightAvg::new(3);
        avg.add(&[1.0, -2.0, 0.5]);
        assert_eq!(avg.mean(), [1.0, -2.0, 0.5]);
        avg.add(&[3.0, 2.0, 0.25]);
        assert_eq!(avg.mean(), [2.0, 0.0, 0.375]);
        avg.add(&[2.0, 6.0, 0.0]);
        assert_eq!(avg.mean(), [2.0, 2.0, 0.25]);
        // f64 accumulation: many small steps do not drift.
        let mut many = WeightAvg::new(1);
        for _ in 0..1000 {
            many.add(&[0.1]);
        }
        assert_eq!(many.mean(), [0.1]);
    }

    /// Hidden pre-activations (feature bias zero) of boards with 32 pieces: the variance of the
    /// sum of the active weights.
    fn pre_activation_variance(p: &[f32], fens: &[&str]) -> f64 {
        let (mut sum, mut sum2, mut n) = (0f64, 0f64, 0f64);
        for fen in fens {
            let board = Board::from_fen(fen).unwrap();
            let s = decode(&ChessBoard::from_board(&board, 0, 1), 0.25);
            assert_eq!(s.len, MAX_ACTIVE, "{fen}");
            let mut acc = [0f32; 2 * H];
            forward(p, &s, &mut acc);
            for &x in &acc {
                sum += f64::from(x);
                sum2 += f64::from(x) * f64::from(x);
                n += 1.0;
            }
        }
        let mean = sum / n;
        sum2 / n - mean * mean
    }

    const FULL_BOARDS: [&str; 3] = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 2",
        "rnbqkb1r/pp2pppp/3p1n2/2p5/4P3/2N2N2/PPPP1PPP/R1BQKB1R w KQkq - 0 4",
    ];

    /// With 32 of 768 inputs active the sparse init gives the hidden pre-activations the
    /// variance 1/3 that a dense init assumes of its inputs; the dense init gives 1/24 of it.
    #[test]
    fn sparse_init_matches_dense_variance() {
        let sparse = init(&mut Rng(9), true);
        let dense = init(&mut Rng(9), false);
        let v_sparse = pre_activation_variance(&sparse, &FULL_BOARDS);
        let v_dense = pre_activation_variance(&dense, &FULL_BOARDS);
        // 3 boards x 2 perspectives x 256 units, but the two perspectives of a board share
        // weights only through the board, so allow sampling error of about 10%.
        assert!((v_sparse - 1.0 / 3.0).abs() < 0.04, "sparse {v_sparse}");
        assert!(
            (v_dense - 1.0 / 3.0 / 24.0).abs() < 0.04 / 24.0,
            "dense {v_dense}"
        );
        // The weights themselves: uniform in +-1/sqrt(32), the output layer untouched.
        let a = 1.0 / (MAX_ACTIVE as f32).sqrt();
        let max = sparse[FW..FB].iter().fold(0f32, |m, w| m.max(w.abs()));
        assert!(max <= a && max > 0.99 * a, "max {max} of {a}");
        assert_eq!(sparse[OW..], dense[OW..]);
        assert_eq!(sparse[FB..OW], dense[FB..OW]);
        // The same draws, scaled: the sparse weight is the dense one times sqrt(768/32).
        let ratio = sparse[FW + 5] / dense[FW + 5];
        assert!(
            (ratio - (INPUTS as f32 / MAX_ACTIVE as f32).sqrt()).abs() < 1e-4,
            "{ratio}"
        );
    }

    /// Small deterministic data set from a few positions with varied scores and results.
    fn tiny_data() -> Vec<ChessBoard> {
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r1bqk2r/pp1nbppp/2p2n2/3p4/3P4/2N1PN2/PPP1BPPP/R1BQK2R b KQkq - 0 1",
            "r3k2r/pp2p1pp/8/8/8/8/PPP2PP1/RN1QK1NR b - - 0 1",
            "4k3/8/8/8/8/8/PP6/3RK1NR w - - 0 1",
            "rnbqk1nr/pp2p1pp/8/8/8/8/PPP2PPP/RNBQKBNR b - - 0 1",
        ];
        let mut out = Vec::new();
        for k in 0..16 {
            for (i, fen) in fens.iter().enumerate() {
                let board = Board::from_fen(fen).unwrap();
                let score = ((k * 37 + i * 91) % 600) as i16 - 300;
                out.push(ChessBoard::from_board(&board, score, ((k + i) % 3) as u8));
            }
        }
        out
    }

    fn tiny_config(epochs: usize, avg_last: usize) -> Config {
        Config {
            epochs,
            threads: 2,
            batch: 20,
            avg_last,
            ..Config::default()
        }
    }

    /// Weights after every epoch, as exported and as trained.
    fn run_tiny(cfg: &Config) -> (Vec<Vec<f32>>, Vec<f32>) {
        let data = tiny_data();
        let (val, train) = data.split_at(8);
        let mut rng = Rng(77);
        let p = init(&mut rng, false);
        let mut exported = Vec::new();
        let last = run_training(cfg, train, val, p, &mut rng, |w| exported.push(w.to_vec()));
        (exported, last)
    }

    /// `--avg-last N` leaves the training itself alone: the weights up to the window are the
    /// plain ones, and the export is the mean of the last N end-of-epoch weights.
    #[test]
    fn avg_last_exports_the_mean_of_the_last_epochs() {
        let (plain, plain_last) = run_tiny(&tiny_config(4, 0));
        let (avg, avg_last) = run_tiny(&tiny_config(4, 3));
        assert_eq!(plain.len(), 4);
        assert_eq!(avg.len(), 4);
        // Epoch 0 is before the window of epochs 1..=3.
        assert_eq!(avg[0], plain[0]);
        // With one epoch in the window the mean is that epoch's weights.
        assert_eq!(avg[1], plain[1]);
        // The window mean of epochs 1 and 2, then 1, 2 and 3 (the training is the same).
        let mean = |ws: &[&Vec<f32>]| -> Vec<f32> {
            (0..PARAMS)
                .map(|i| (ws.iter().map(|w| f64::from(w[i])).sum::<f64>() / ws.len() as f64) as f32)
                .collect()
        };
        assert_eq!(avg[2], mean(&[&plain[1], &plain[2]]));
        assert_eq!(avg[3], mean(&[&plain[1], &plain[2], &plain[3]]));
        assert_eq!(avg_last, avg[3]);
        assert_eq!(plain_last, plain[3]);
        assert_ne!(
            avg_last, plain_last,
            "the average should differ from the last epoch"
        );
        // Averages stay inside the weight clip.
        assert!(avg_last.iter().all(|w| w.abs() <= CLIP));
    }

    /// `--avg-last 1` and `--avg-last 0` export the same weights.
    #[test]
    fn avg_last_one_is_the_final_weights() {
        assert_eq!(
            run_tiny(&tiny_config(3, 1)).1,
            run_tiny(&tiny_config(3, 0)).1
        );
    }

    fn sam_config(epochs: usize, threads: usize, rho: f32) -> Config {
        Config {
            threads,
            sam_rho: rho,
            ..tiny_config(epochs, 0)
        }
    }

    /// The perturbation has length `rho` along the gradient, and a zero or non-finite gradient
    /// leaves the weights alone.
    #[test]
    fn sam_perturb_moves_rho_along_the_gradient() {
        let mut p = vec![1.0f32, -1.0, 0.5, 0.0];
        let g = [3.0f32, 0.0, -4.0, 0.0];
        assert!(sam_perturb(&mut p, &g, 0.5));
        // ||g|| = 5, so the step is 0.5 * g / 5.
        for (got, want) in p.iter().zip([1.3, -1.0, 0.1, 0.0]) {
            assert!((got - want).abs() < 1e-6, "{p:?}");
        }
        let before = p.clone();
        assert!(!sam_perturb(&mut p, &[0.0; 4], 0.5));
        assert!(!sam_perturb(&mut p, &[f32::NAN, 0.0, 0.0, 0.0], 0.5));
        assert!(!sam_perturb(&mut p, &[f32::INFINITY, 0.0, 0.0, 0.0], 0.5));
        assert_eq!(p, before);
    }

    /// `--sam-rho 0` is the plain trainer, bit for bit.
    #[test]
    fn sam_rho_zero_is_the_plain_run() {
        assert_eq!(
            run_tiny(&sam_config(3, 2, 0.0)),
            run_tiny(&tiny_config(3, 0))
        );
    }

    /// With rho above 0 the weights differ from the plain run, a run repeats bit for bit, the
    /// weights stay finite and inside the clip, and the loss does not blow up.
    #[test]
    fn sam_changes_the_weights_and_is_deterministic() {
        let plain = run_tiny(&tiny_config(4, 0));
        let sam = run_tiny(&sam_config(4, 2, 0.05));
        assert_ne!(sam.1, plain.1);
        assert_eq!(sam, run_tiny(&sam_config(4, 2, 0.05)));
        assert!(sam.1.iter().all(|w| w.is_finite() && w.abs() <= CLIP));
        // The loss on the training positions went down (the 8 held-out ones are too few to
        // tell), and about as far as without SAM.
        let data = tiny_data();
        let (_, train) = data.split_at(8);
        let loss = |w: &[f32]| val_losses(w, train, 0.25, 2.0, 1).0;
        let before = loss(&init(&mut Rng(77), false));
        let (after, plain_after) = (loss(&sam.1), loss(&plain.1));
        assert!(after < before, "train loss {before} -> {after}");
        assert!(
            after < plain_after * 1.1,
            "sam {after}, plain {plain_after}"
        );
    }

    /// The thread count only changes how the batch sum is rounded (as without SAM), so runs
    /// with 1, 2 and 3 threads end at the same weights up to that rounding.
    #[test]
    fn sam_does_not_depend_on_the_thread_count() {
        let one = run_tiny(&sam_config(2, 1, 0.05)).1;
        for threads in [2, 3] {
            let other = run_tiny(&sam_config(2, threads, 0.05)).1;
            let worst = one
                .iter()
                .zip(&other)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(worst < 1e-3, "{threads} threads: max difference {worst}");
        }
    }

    /// `--sam-rho` is off by default and takes a finite number of at least 0.
    #[test]
    fn sam_rho_is_validated() {
        assert_eq!(parse(&[]).unwrap().sam_rho, 0.0);
        assert_eq!(parse(&["--sam-rho", "0.05"]).unwrap().sam_rho, 0.05);
        for bad in ["-0.1", "NaN", "inf"] {
            let e = parse(&["--sam-rho", bad]).unwrap_err();
            assert!(
                e.contains(&format!(
                    "--sam-rho {bad} must be a finite number of at least 0"
                )),
                "{bad}: {e}"
            );
        }
        assert_eq!(
            parse(&["--sam-rho", "x"]).unwrap_err(),
            "--sam-rho: bad value x"
        );
    }

    /// The new options are validated at the command line.
    #[test]
    fn new_flags_default_off_and_are_validated() {
        let parse = |extra: &[&str]| {
            let mut args = vec!["--data", "d", "--out", "o", "--epochs", "5"];
            args.extend_from_slice(extra);
            parse_from(&args.iter().map(|s| s.to_string()).collect::<Vec<_>>())
        };
        let off = parse(&[]).unwrap();
        assert_eq!(
            (off.avg_last, off.init_sparse, off.loss_power),
            (0, false, 2.0)
        );
        let on = parse(&["--avg-last", "3", "--init-sparse", "--loss-power", "2.4"]).unwrap();
        assert_eq!((on.avg_last, on.init_sparse, on.loss_power), (3, true, 2.4));
        assert!(
            parse(&["--avg-last", "6"])
                .unwrap_err()
                .contains("more than --epochs 5")
        );
        assert!(
            parse(&["--avg-last", "x"])
                .unwrap_err()
                .contains("bad value")
        );
        assert!(
            parse(&["--loss-power", "0.5"])
                .unwrap_err()
                .contains("at least 1")
        );
        assert!(
            parse(&["--loss-power", "NaN"])
                .unwrap_err()
                .contains("at least 1")
        );
        assert!(
            parse(&["--loss-power", "inf"])
                .unwrap_err()
                .contains("at least 1")
        );
        assert!(
            parse(&["--init", "w.f32", "--init-sparse"])
                .unwrap_err()
                .contains("no effect with --init")
        );
    }

    /// The quantised file has the size and layout the engine expects.
    /// Only the position's own bucket receives output-layer gradient.
    #[test]
    fn other_buckets_get_no_gradient() {
        let mut rng = Rng(5);
        let mut p = init(&mut rng, false);
        p[FB..OW]
            .iter_mut()
            .for_each(|b| *b = 0.3 + 0.4 * rng.uniform());
        let board = Board::from_fen("r3k2r/pp2p1pp/8/8/8/8/PPP2PP1/RN1QK1NR b - - 0 1").unwrap();
        let s = decode(&ChessBoard::from_board(&board, 85, 2), 0.25);
        assert_eq!(s.bucket, bucket(board.all_pieces().count_pieces()));
        assert_eq!(s.bucket, 4);
        let mut g = vec![0f32; PARAMS];
        backward(&p, &s, &mut g, &mut [0f32; 2 * H], 2.0);
        for b in 0..BUCKETS {
            let row = &g[OW + b * 2 * H..][..2 * H];
            let active = row.iter().any(|&x| x != 0.0) && g[OB + b] != 0.0;
            let silent = row.iter().all(|&x| x == 0.0) && g[OB + b] == 0.0;
            assert!(if b == s.bucket { active } else { silent }, "bucket {b}");
        }
    }

    #[test]
    fn stats_count_each_bucket() {
        let fens = [
            "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
            "4k3/8/8/8/8/8/PP6/3RK1NR w - - 0 1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1",
        ];
        let boards: Vec<ChessBoard> = fens
            .iter()
            .map(|f| ChessBoard::from_board(&Board::from_fen(f).unwrap(), 0, 1))
            .collect();
        assert_eq!(bucket_counts(&boards), [1, 1, 0, 0, 0, 0, 0, 2]);
    }

    /// The quantised file has the header, size and layout the engine expects, and the
    /// engine's bucket rows are the trainer's.
    #[test]
    fn quantised_net_loads() {
        let mut p = init(&mut Rng(7), false);
        // Distinct rows per bucket.
        for b in 0..BUCKETS {
            p[OB + b] = 0.01 * b as f32;
            p[OW + b * 2 * H] = 0.1 * b as f32;
            p[OW + b * 2 * H + 1] = 1.9 * (b as f32 - 3.5) / 3.5; // within CLIP
        }
        let bytes = quantise(&p).unwrap();
        assert_eq!(bytes.len(), lemonate::nnue::HEADER_SIZE + 2 * PARAMS);
        let (header, _) = NetHeader::parse(&bytes).unwrap();
        assert_eq!(header, NetHeader::current());
        assert_eq!(
            (header.hidden as usize, header.buckets as usize),
            (H, BUCKETS)
        );
        lemonate::nnue::Network::from_bytes(&bytes).unwrap();
        // Bucket rows are in order: the last output bias word is bucket BUCKETS - 1's.
        let tail = &bytes[bytes.len() - 2..];
        let expect = (0.01 * (BUCKETS - 1) as f32 * (QA * QB) as f32).round() as i16;
        assert_eq!(i16::from_le_bytes([tail[0], tail[1]]), expect);
    }

    fn write_f32(name: &str, w: &[f32]) -> PathBuf {
        let path =
            std::env::temp_dir().join(format!("nnue-trainer-test-{}-{name}", std::process::id()));
        std::fs::write(
            &path,
            w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(),
        )
        .unwrap();
        path
    }

    /// A one-bucket `.f32` (nets 1-8) warm-starts every bucket with the same output layer.
    #[test]
    fn init_replicates_one_bucket_weights() {
        let old: Vec<f32> = (0..V1_PARAMS).map(|i| (i % 97) as f32 * 0.01).collect();
        let path = write_f32("v1.f32", &old);
        assert!(
            load_init(&path, false)
                .unwrap_err()
                .contains("--replicate-output")
        );
        let p = load_init(&path, true).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(p.len(), PARAMS);
        assert_eq!(p[..OW + 2 * H], old[..OW + 2 * H]);
        for b in 0..BUCKETS {
            assert_eq!(p[OW + b * 2 * H..][..2 * H], old[OW..OW + 2 * H]);
            assert_eq!(p[OB + b], old[V1_PARAMS - 1]);
        }
    }

    /// A random net of hidden width `h` with inputs `arch`, sized like a trained one: output
    /// weights up to about 80 quantisation steps, feature biases and output biases not zero.
    fn random_narrow(arch: InputArch, h: usize, seed: u64) -> Vec<f32> {
        let mut rng = Rng(seed);
        let full = init_for(arch, &mut rng, true);
        let l = Layout::new(arch);
        let inputs = arch.inputs();
        let mut w = Vec::new();
        for f in 0..inputs {
            w.extend_from_slice(&full[f * H..][..h]);
        }
        w.extend((0..h).map(|_| (rng.uniform() - 0.3) * 0.3));
        for _ in 0..2 * BUCKETS {
            w.extend((0..h).map(|_| (rng.uniform() * 2.0 - 1.0) * 1.25));
        }
        w.extend((0..BUCKETS).map(|b| 0.05 * b as f32 - 0.2));
        assert_eq!(w.len(), inputs * h + h + BUCKETS * 2 * h + BUCKETS);
        assert_eq!(full.len(), l.params);
        w
    }

    /// Boards for comparing nets: a few FENs and the positions along random legal walks from them.
    fn walk_boards() -> Vec<Board> {
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r1bqk2r/pp1nbppp/2p2n2/3p4/3P4/2N1PN2/PPP1BPPP/R1BQK2R b KQkq - 0 1",
            "r3k2r/pp2p1pp/8/8/8/8/PPP2PP1/RN1QK1NR b - - 0 1",
            "4k3/8/8/8/8/8/PP6/3RK1NR w - - 0 1",
            "8/2k5/8/3P4/8/8/5K2/8 w - - 0 1",
        ];
        let mut rng = Rng(99);
        let mut out = Vec::new();
        for fen in fens {
            for _ in 0..8 {
                let mut board = Board::from_fen(fen).unwrap();
                for _ in 0..24 {
                    out.push(board.clone());
                    let mut moves = Vec::new();
                    board.generate_legal_moves_into(&mut moves);
                    if moves.is_empty() {
                        break;
                    }
                    let mv = moves[(rng.next() % moves.len() as u64) as usize];
                    board.do_move(mv);
                }
            }
        }
        out
    }

    /// `--grow`: the quantised grown net evaluates every board exactly as the narrow one (read
    /// by the engine zero-padded), for both input sets, while its floats differ (the clones can
    /// learn apart). This build grows from `H - 128` (384 to 512, or 512 to 640 with
    /// `hidden-640`).
    #[test]
    fn grow_keeps_the_quantised_function() {
        let h = H - 128;
        let boards = walk_boards();
        assert!(boards.len() > 500, "{}", boards.len());
        for arch in [InputArch::Plain, InputArch::Mirrored { king_buckets: 1 }] {
            let src = random_narrow(arch, h, 5);
            let padded = pad(arch, &src, h);
            let grown = grow(arch, &src, h, &mut Rng(11));
            let (a, b) = (
                quantise_for(arch, &padded).unwrap(),
                quantise_for(arch, &grown).unwrap(),
            );
            assert_ne!(a, b, "the clones should hold weights");
            let (na, nb) = (
                lemonate::nnue::Network::from_bytes(&a).unwrap(),
                lemonate::nnue::Network::from_bytes(&b).unwrap(),
            );
            let evals: Vec<i32> = boards.iter().map(|x| na.evaluate(x)).collect();
            assert!(evals.iter().filter(|&&e| e != 0).count() > boards.len() / 2);
            for (board, &e) in boards.iter().zip(&evals) {
                assert_eq!(nb.evaluate(board), e, "{arch:?}");
            }
            // Each new neuron holds a share of its column's output weights, the two shares
            // sum to the column's old quantised weight, and its input weights differ from the
            // column's in float but not quantised.
            let l = Layout::new(arch);
            let q = |x: f32| (x * QB as f32).round();
            let src_ow = arch.inputs() * h + h;
            let g = &grown;
            for k in h..H {
                let j = (k - h) * h / (H - h);
                let ws = |n: usize| (0..2 * BUCKETS).map(move |r| g[l.ow + r * H + n]);
                assert!(ws(k).any(|w| w != 0.0), "neuron {k}");
                for (r, (wj, wk)) in ws(j).zip(ws(k)).enumerate() {
                    assert_eq!(
                        q(wj) + q(wk),
                        q(src[src_ow + r * h + j]),
                        "neuron {k} row {r}"
                    );
                }
                let col = |n: usize| (0..=arch.inputs()).map(move |f| g[f * H + n]);
                assert!(col(j).zip(col(k)).any(|(x, y)| x != y), "neuron {k}");
                assert!(
                    col(j)
                        .zip(col(k))
                        .all(|(x, y)| (x * QA as f32).round() == (y * QA as f32).round())
                );
            }
        }
    }

    /// `--grow` reads the width from the file and refuses a net that is not narrower.
    #[test]
    fn grow_reads_the_width_from_the_file() {
        let arch = InputArch::Mirrored { king_buckets: 1 };
        let src = random_narrow(arch, 256, 3);
        let path = write_f32("grow-256.f32", &src);
        let (p, h) = load_grow_for(arch, &path, &mut Rng(1)).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!((h, p.len()), (256, Layout::new(arch).params));
        let same = write_f32("grow-same.f32", &pad(arch, &src, 256));
        let e = load_grow_for(arch, &same, &mut Rng(1)).unwrap_err();
        std::fs::remove_file(&same).unwrap();
        assert!(
            e.contains(&format!("hidden {H}; --grow needs a net narrower")),
            "{e}"
        );
        let odd = write_f32("grow-odd.f32", &src[1..]);
        let e = load_grow_for(arch, &odd, &mut Rng(1)).unwrap_err();
        std::fs::remove_file(&odd).unwrap();
        assert!(e.contains("is no 8-bucket net"), "{e}");
    }

    /// Training from a grown net moves a clone and its column apart: they are two neurons, not
    /// one split in two. The control, a plain copy with the output weights halved, trains in
    /// lockstep (Adam gives both the same steps), which is what the random shares and the jitter
    /// in [`grow`] prevent.
    #[test]
    fn grown_clones_train_apart() {
        let h = H - 128;
        let src = random_narrow(InputArch::Plain, h, 8);
        let grown = grow(InputArch::Plain, &src, h, &mut Rng(4));
        let mut halved = pad(InputArch::Plain, &src, h);
        for k in h..H {
            let j = (k - h) * h / (H - h);
            for f in 0..=INPUTS {
                halved[f * H + k] = halved[f * H + j];
            }
            for r in 0..2 * BUCKETS {
                halved[OW + r * H + j] *= 0.5;
                halved[OW + r * H + k] = halved[OW + r * H + j];
            }
        }
        let data = tiny_data();
        let (val, train) = data.split_at(8);
        // How far apart the input weights of each clone `k` and its column `j` moved, against
        // how far any input weight of the old neurons moved, after training from `start`.
        let apart = |start: &[f32]| {
            let last = run_training(
                &tiny_config(3, 0),
                train,
                val,
                start.to_vec(),
                &mut Rng(77),
                |_| {},
            );
            let moved = |f: usize, n: usize| last[f * H + n] - start[f * H + n];
            let mut diff = 0f32;
            for k in h..H {
                let j = (k - h) * h / (H - h);
                for f in 0..INPUTS {
                    diff = diff.max((moved(f, j) - moved(f, k)).abs());
                }
            }
            let size = (0..INPUTS)
                .flat_map(|f| (0..h).map(move |j| (f, j)))
                .map(|(f, j)| moved(f, j).abs())
                .fold(0f32, f32::max);
            (diff, size)
        };
        let (diff, size) = apart(&halved);
        assert!(
            size > 0.0 && diff == 0.0,
            "control: diff {diff}, size {size}"
        );
        let (diff, size) = apart(&grown);
        assert!(
            size > 0.0 && diff > 0.01 * size,
            "grown: diff {diff}, size {size}"
        );
    }

    #[test]
    fn grow_and_export_flags() {
        let cfg = parse(&["--init", "a.f32", "--grow"]).unwrap();
        assert!(cfg.grow);
        let mut args = vec!["--out", "o", "--init", "a.f32", "--epochs", "0"];
        let cfg = parse_from(&args.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap();
        assert_eq!((cfg.epochs, cfg.data.len()), (0, 0));
        args.push("--stream");
        assert!(
            parse_from(&args.iter().map(|s| s.to_string()).collect::<Vec<_>>())
                .unwrap_err()
                .contains("drop --stream")
        );
        assert!(
            parse(&["--grow"])
                .unwrap_err()
                .contains("--grow needs --init")
        );
        assert!(
            parse(&["--init", "a.f32", "--grow", "--replicate-output"])
                .unwrap_err()
                .contains("cannot be combined")
        );
    }

    #[test]
    fn init_loads_bucketed_weights_as_they_are() {
        let w: Vec<f32> = (0..PARAMS).map(|i| (i % 89) as f32 * 0.01).collect();
        let path = write_f32("v2.f32", &w);
        assert_eq!(load_init(&path, false).unwrap(), w);
        assert!(
            load_init(&path, true)
                .unwrap_err()
                .contains("drop --replicate-output")
        );
        std::fs::remove_file(&path).unwrap();
        let bad = write_f32("bad.f32", &w[..100]);
        assert!(load_init(&bad, false).unwrap_err().contains("100 weights"));
        std::fs::remove_file(&bad).unwrap();
    }

    /// The engine reading the quantised file agrees with the trainer's float forward pass in
    /// every bucket (within quantisation error, which the coarse output weights make a few %;
    /// adjacent buckets differ by 200 cp here), so both pick the same output layer.
    #[test]
    fn engine_matches_trainer_in_every_bucket() {
        let mut rng = Rng(11);
        let mut p = init(&mut rng, false);
        p[FB..OW]
            .iter_mut()
            .for_each(|b| *b = 0.3 + 0.4 * rng.uniform());
        // A clearly different output layer per bucket.
        for b in 0..BUCKETS {
            for w in &mut p[OW + b * 2 * H..][..2 * H] {
                *w = (rng.uniform() * 2.0 - 1.0) * 0.15;
            }
            p[OB + b] = 0.5 * (b as f32 - 3.5);
        }
        let net = lemonate::nnue::Network::from_bytes(&quantise(&p).unwrap()).unwrap();
        let fens = [
            "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
            "4k3/8/8/8/8/8/PP6/3RK1NR w - - 0 1",
            "4k3/pp6/8/8/8/8/PPP5/RN2K1NR b - - 0 1",
            "r3k3/pp2p3/8/8/8/8/PPP2P2/RN2K1NR w - - 0 1",
            "r3k2r/pp2p1pp/8/8/8/8/PPP2PP1/RN1QK1NR b - - 0 1",
            "rn2k2r/pp2p1pp/8/8/8/8/PPP2PPP/RNBQK1NR w - - 0 1",
            "rnbqk1nr/pp2p1pp/8/8/8/8/PPP2PPP/RNBQKBNR b - - 0 1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        ];
        for (b, fen) in fens.iter().enumerate() {
            let board = Board::from_fen(fen).unwrap();
            let s = decode(&ChessBoard::from_board(&board, 0, 1), 0.25);
            assert_eq!(s.bucket, b, "{fen}");
            let float = forward(&p, &s, &mut [0f32; 2 * H]) * SCALE as f32;
            let int = net.evaluate(&board) as f32;
            // The quantisation error of a random net grows with the number of hidden neurons:
            // 10 cp was enough at 256 and 384; at 512 the worst bucket is 25 cp off (-25.5 against
            // 0). 15 cp per 256 neurons covers that and is far below the 200 cp between buckets.
            let slack = if H <= 384 {
                10.0
            } else {
                15.0 * (H as f32 / 256.0)
            };
            assert!(
                (float - int).abs() < slack + 0.1 * float.abs(),
                "{fen}: trainer {float} engine {int}"
            );
        }
    }

    /// A v3 net: the engine reading the quantised file agrees with the trainer's float forward
    /// pass, with kings on both sides of the d/e line and in every king bucket, for 1, 2 and 4
    /// king buckets; the file is a v3 file of the right size.
    #[test]
    fn engine_matches_trainer_with_v3_inputs() {
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r1bq1rk1/pp1nbppp/2p2n2/3p4/3P4/2N1PN2/PPP1BPPP/2KR3R b - - 0 1",
            "8/5k2/8/3Pp3/8/8/2K5/8 w - - 0 1",
            "8/8/2k5/8/4P3/6K1/8/8 b - - 0 1",
            "4r3/8/3k4/8/2P5/1K6/8/4R3 w - - 0 1",
            "8/1k6/8/8/5Q2/8/8/6K1 b - - 0 1",
        ];
        for king_buckets in [1u8, 2, 4] {
            let arch = InputArch::Mirrored { king_buckets };
            let l = Layout::new(arch);
            let mut rng = Rng(11);
            let mut p = init_for(arch, &mut rng, false);
            assert_eq!(p.len(), l.params);
            p[l.fb..l.ow]
                .iter_mut()
                .for_each(|b| *b = 0.3 + 0.4 * rng.uniform());
            for b in 0..BUCKETS {
                for w in &mut p[l.ow + b * 2 * H..][..2 * H] {
                    // A sum of `2 * H` such terms grows with sqrt(H): scaled so the test's evaluations
                    // stay at the size tuned at H = 512 (a wider net would clip its accumulators).
                    *w = (rng.uniform() * 2.0 - 1.0) * 0.15 * (512.0 / H as f32).sqrt();
                }
                p[l.ob + b] = 0.5 * (b as f32 - 3.5);
            }
            let bytes = quantise_for(arch, &p).unwrap();
            assert_eq!(bytes.len(), lemonate::nnue::HEADER_SIZE + 2 * l.params);
            let (header, _) = NetHeader::parse(&bytes).unwrap();
            assert_eq!(
                (header.version, header.king_buckets, header.arch()),
                (3, king_buckets, arch)
            );
            let net = lemonate::nnue::Network::from_bytes(&bytes).unwrap();
            assert_eq!(net.arch(), arch);
            for fen in fens {
                let board = Board::from_fen(fen).unwrap();
                let s = decode_for(arch, &ChessBoard::from_board(&board, 0, 1), 0.25);
                let float = forward(&p, &s, &mut [0f32; 2 * H]) * SCALE as f32;
                let int = net.evaluate(&board) as f32;
                // The rounding of random weights adds up over the width: 10 cp at H = 512, more above.
                let slack = 10.0 * (H as f32 / 512.0).max(1.0).powi(2);
                assert!(
                    (float - int).abs() < slack + 0.1 * float.abs(),
                    "{king_buckets} buckets, {fen}: trainer {float} engine {int}"
                );
            }
        }
    }

    /// The v3 features of a position and of its file mirror image are the same; the v2 ones
    /// are not. Both views' features stay inside the input count.
    #[test]
    fn v3_features_are_mirror_invariant() {
        let pairs = [
            (
                "r1bq1rk1/pp1nbppp/2p2n2/3p4/3P4/2N1PN2/PPP1BPPP/2KR3R b - - 0 1",
                "1kr1qb1r/pppbn1pp/2n2p2/4p3/4P3/2NP1N2/PPPB1PPP/R3RK2 b - - 0 1",
            ),
            (
                "8/5k2/8/3Pp3/8/8/2K5/8 w - - 0 1",
                "8/2k5/8/3pP3/8/8/5K2/8 w - - 0 1",
            ),
        ];
        let sorted = |arch, fen: &str| {
            let cb = ChessBoard::from_board(&Board::from_fen(fen).unwrap(), 0, 1);
            let s = decode_for(arch, &cb, 0.25);
            let (mut a, mut b) = (s.stm[..s.len].to_vec(), s.ntm[..s.len].to_vec());
            a.sort_unstable();
            b.sort_unstable();
            assert!(a.iter().chain(&b).all(|&f| usize::from(f) < arch.inputs()));
            (a, b)
        };
        for (fen, mirrored) in pairs {
            for king_buckets in [1, 2, 4] {
                let arch = InputArch::Mirrored { king_buckets };
                assert_eq!(sorted(arch, fen), sorted(arch, mirrored), "{fen}");
            }
            assert_ne!(
                sorted(InputArch::Plain, fen),
                sorted(InputArch::Plain, mirrored)
            );
        }
    }

    /// `--arch` and `--king-buckets`: the default is the plain v2 inputs; v3 takes 1, 2 or 4
    /// king buckets (1 without the flag); other values and combinations are refused by name.
    #[test]
    fn arch_flags_are_parsed_and_checked() {
        assert_eq!(parse(&[]).unwrap().arch, InputArch::Plain);
        assert_eq!(parse(&["--arch", "v2"]).unwrap().arch, InputArch::Plain);
        assert_eq!(
            parse(&["--arch", "v3"]).unwrap().arch,
            InputArch::Mirrored { king_buckets: 1 }
        );
        for n in [1u8, 2, 4] {
            let cfg = parse(&["--arch", "v3", "--king-buckets", &n.to_string()]).unwrap();
            assert_eq!(cfg.arch, InputArch::Mirrored { king_buckets: n });
        }
        for (flags, want) in [
            (&["--arch", "v5"][..], "--arch v5 must be v2, v3 or v4"),
            (
                &["--king-buckets", "2"],
                "--king-buckets needs --arch v3 or v4",
            ),
            (
                &["--arch", "v3", "--king-buckets", "3"],
                "--king-buckets 3 must be 1, 2 or 4",
            ),
            (
                &["--arch", "v3", "--king-buckets", "0"],
                "--king-buckets 0 must be 1, 2 or 4",
            ),
            (
                &["--arch", "v3", "--king-buckets", "x"],
                "--king-buckets: bad value x",
            ),
            (
                &["--arch", "v3", "--init", "a.f32", "--replicate-output"],
                "--replicate-output widens a one-bucket v1 net, so it needs --arch v2",
            ),
        ] {
            assert_eq!(parse(flags).unwrap_err(), want, "{flags:?}");
        }
    }

    /// Warm starts check the weight count of the feature set: a v2 file does not load into a
    /// 4-bucket v3 run, and a v3 file loads into its own.
    #[test]
    fn v3_init_files_must_match_the_layout() {
        let arch = InputArch::Mirrored { king_buckets: 4 };
        let params = Layout::new(arch).params;
        let v2: Vec<f32> = (0..PARAMS).map(|i| (i % 89) as f32 * 0.01).collect();
        let path = write_f32("v2-into-v3.f32", &v2);
        let e = load_init_for(arch, &path, false).unwrap_err();
        std::fs::remove_file(&path).unwrap();
        assert!(e.contains(&format!("expected {params}")), "{e}");
        let v3: Vec<f32> = (0..params).map(|i| (i % 83) as f32 * 0.01).collect();
        let path = write_f32("v3.f32", &v3);
        assert_eq!(load_init_for(arch, &path, false).unwrap(), v3);
        std::fs::remove_file(&path).unwrap();
        assert_eq!(Layout::of(params), Layout::new(arch));
        assert_eq!(
            Layout::of(PARAMS),
            Layout {
                fb: FB,
                ow: OW,
                ob: OB,
                params: PARAMS,
                head: false,
            }
        );
    }

    /// NaN or infinite weights are rejected with their index, on load and before saving.
    #[test]
    fn non_finite_weights_are_rejected() {
        let mut w: Vec<f32> = (0..PARAMS).map(|i| (i % 89) as f32 * 0.01).collect();
        assert_eq!(check_finite(&w), Ok(()));
        let idx = OB + BUCKETS - 1;
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            w[idx] = bad;
            let e = check_finite(&w).unwrap_err();
            assert!(e.starts_with(&format!("weight {idx} is ")), "{e}");
            let path = write_f32("nan.f32", &w);
            let e = load_init(&path, false).unwrap_err();
            std::fs::remove_file(&path).unwrap();
            assert!(e.contains(&format!("weight {idx} is ")), "{e}");
        }
        // The one-bucket layout too, with the bias NaN.
        let mut old: Vec<f32> = vec![0.1; V1_PARAMS];
        old[V1_PARAMS - 1] = f32::NAN;
        let path = write_f32("nan-v1.f32", &old);
        let e = load_init(&path, true).unwrap_err();
        std::fs::remove_file(&path).unwrap();
        assert!(
            e.contains(&format!("weight {} is NaN", V1_PARAMS - 1)),
            "{e}"
        );
    }

    /// A weight outside the quantised range is an error naming it, not a silent clamp (the old
    /// trainer clamped it and wrote a net that differed from the one it trained).
    #[test]
    fn quantise_rejects_weights_outside_the_range() {
        let ok = init(&mut Rng(3), false);
        quantise(&ok).unwrap();
        let cases = [
            (FW + 5, 200.0, "feature weight 5 is 200"),
            (FB + 2, -200.0, "feature bias 2 is -200"),
            (OW + 9, 2.0, "output weight 9 is 2"),
            (OB + 3, 2.5, "output bias 3 is 2.5"),
        ];
        for (i, x, want) in cases {
            let mut p = ok.clone();
            p[i] = x;
            let e = quantise(&p).unwrap_err();
            assert!(e.contains(want), "{e}");
            assert!(e.contains("quantised range"), "{e}");
        }
        // The exact limit of an output weight: 127 / 64 quantises, 128 / 64 does not.
        let mut p = ok.clone();
        p[OW + 9] = 127.0 / 64.0;
        quantise(&p).unwrap();
        p[OW + 9] = 128.0 / 64.0;
        let e = quantise(&p).unwrap_err();
        assert!(e.contains("output weight 9 is 2"), "{e}");
        // NaN is refused by name too.
        let mut p = ok;
        p[FB] = f32::NAN;
        assert!(quantise(&p).unwrap_err().contains("not finite"));
    }

    /// Positions with game ids `0..games`, `per` each, in file `file_of(game)`.
    fn games_data(games: u32, per: usize, file_of: impl Fn(u32) -> u32) -> Loaded {
        let board =
            Board::from_fen("r1bqk2r/pp1nbppp/2p2n2/3p4/3P4/2N1PN2/PPP1BPPP/R1BQK2R b KQkq - 0 1")
                .unwrap();
        let mut data = Loaded {
            boards: Vec::new(),
            files: Vec::new(),
        };
        for g in 0..games {
            for ply in 0..per {
                let mut cb = ChessBoard::from_board(&board, ply as i16, 1);
                cb.set_game_id(u64::from(g));
                data.boards.push(cb);
                data.files.push(file_of(g));
            }
        }
        data
    }

    /// The validation set is whole games: no game id has positions in both sets, and nothing
    /// is lost or duplicated.
    #[test]
    fn validation_split_never_splits_a_game() {
        let data = games_data(300, 40, |g| g / 100);
        let total = data.boards.len();
        let (val, train, val_games) = split_by_game(data, 0.1, &mut Rng(5));
        assert_eq!(val.len() + train.len(), total);
        assert!(
            val_games > 0 && val.len() == val_games * 40,
            "{val_games} games"
        );
        // About 10% of 12,000 positions; whole games of 40 overshoot by less than one game.
        assert!((1200..1240).contains(&val.len()), "{}", val.len());
        let ids = |v: &[ChessBoard]| -> std::collections::HashSet<u32> {
            v.iter().map(ChessBoard::game_id).collect()
        };
        assert!(
            ids(&val).is_disjoint(&ids(&train)),
            "a game is in both sets"
        );
        // Each game that is in a set is in it whole.
        for set in [&val, &train] {
            for id in ids(set) {
                assert_eq!(set.iter().filter(|b| b.game_id() == id).count(), 40);
            }
        }
        // Deterministic for a seed, different for another.
        let again = split_by_game(games_data(300, 40, |g| g / 100), 0.1, &mut Rng(5));
        assert_eq!(again.0, val);
        let other = split_by_game(games_data(300, 40, |g| g / 100), 0.1, &mut Rng(6));
        assert_ne!(other.0, val);
    }

    /// The same game id in two files is two games; a game's id repeating after a gap in one file
    /// (a merged, shuffled file) is still one game.
    #[test]
    fn games_are_keyed_by_file_and_id_and_not_by_adjacency() {
        // Ids 0..20 in files 0 and 1: 40 games of 10.
        let data = games_data(40, 10, |g| g / 20);
        let mut data = Loaded {
            boards: data
                .boards
                .iter()
                .map(|b| {
                    let mut b = *b;
                    b.set_game_id(u64::from(b.game_id() % 20));
                    b
                })
                .collect(),
            files: data.files,
        };
        // Interleave the positions of a file so games are no longer adjacent.
        let n = data.boards.len();
        let order: Vec<usize> = (0..n).map(|i| (i * 7) % n).collect();
        data.boards = order.iter().map(|&i| data.boards[i]).collect();
        data.files = order.iter().map(|&i| data.files[i]).collect();
        let (val, train, games) = split_by_game(data, 0.2, &mut Rng(2));
        assert_eq!(games * 10, val.len());
        // Per (file, id) pair, positions are all in val or all in train: count them per set.
        let key = |b: &ChessBoard| b.game_id();
        let mut in_val = std::collections::HashMap::new();
        for b in &val {
            *in_val.entry(key(b)).or_insert(0) += 1;
        }
        // An id that is in val may also be in train only through the other file's game of that
        // id, so its val count is a multiple of 10 and at most 20.
        assert!(in_val.values().all(|&c| c == 10 || c == 20), "{in_val:?}");
        assert_eq!(val.len() + train.len(), 400);
    }

    /// Data with no game ids (old files) is split by file; a lone file cannot be split.
    #[test]
    fn legacy_files_split_by_file_and_a_lone_file_gets_no_validation() {
        let legacy = |files: u32| {
            let mut d = games_data(files, 100, |g| g);
            d.boards.iter_mut().for_each(|b| b.extra = [0; 3]);
            d
        };
        let (val, train, games) = split_by_game(legacy(10), 0.2, &mut Rng(1));
        assert_eq!((val.len(), train.len(), games), (200, 800, 2));
        let (val, train, games) = split_by_game(legacy(1), 0.2, &mut Rng(1));
        assert_eq!((val.len(), train.len(), games), (0, 100, 0));
        // A game bigger than twice the target is not taken either.
        let (val, _, games) = split_by_game(legacy(10), 0.02, &mut Rng(1));
        assert_eq!((val.len(), games), (0, 0));
        // Validation 0: no set.
        assert_eq!(split_by_game(legacy(10), 0.0, &mut Rng(1)).0.len(), 0);
    }

    #[test]
    fn lr_schedule_flag_is_validated_and_defaults_to_step() {
        assert_eq!(parse(&[]).unwrap().lr_schedule, LrSchedule::Step);
        for (name, want) in [
            ("step", LrSchedule::Step),
            ("cosine", LrSchedule::Cosine),
            ("linear", LrSchedule::Linear),
        ] {
            assert_eq!(parse(&["--lr-schedule", name]).unwrap().lr_schedule, want);
        }
        assert_eq!(
            parse(&["--lr-schedule", "exp"]).unwrap_err(),
            "--lr-schedule exp must be step, cosine or linear"
        );
        assert_eq!(
            parse(&["--lr-schedule"]).unwrap_err(),
            "--lr-schedule needs a value"
        );
    }

    #[test]
    fn lr_schedules_fall_from_the_base_rate_to_zero() {
        let cfg = |s| Config {
            lr: 0.001,
            epochs: 10,
            lr_schedule: s,
            ..Config::default()
        };
        // step: the epoch's rate whatever the progress inside it (the old behaviour)
        let step = cfg(LrSchedule::Step);
        for epoch in 0..10 {
            assert_eq!(lr_at_progress(&step, epoch, 0.37), lr_at(&step, epoch));
        }
        assert_eq!(lr_at(&step, 0), 0.001);
        assert_eq!(lr_at(&step, 5), 0.001 * 0.3);
        let linear = cfg(LrSchedule::Linear);
        let cosine = cfg(LrSchedule::Cosine);
        for (p, lin, cos) in [
            (0.0, 0.001, 0.001),
            (0.25, 0.00075, 0.000_853_553),
            (0.5, 0.0005, 0.0005),
            (1.0, 0.0, 0.0),
        ] {
            let (l, c) = (lr_at_progress(&linear, 0, p), lr_at_progress(&cosine, 0, p));
            assert!((l - lin).abs() < 1e-8, "linear at {p}: {l}");
            assert!((c - cos).abs() < 1e-8, "cosine at {p}: {c}");
        }
        // never below 0 or above the base rate, even past the end of the run
        for s in [&linear, &cosine] {
            assert_eq!(lr_at_progress(s, 9, 1.5), 0.0);
            assert_eq!(lr_at_progress(s, 0, -0.5), 0.001);
        }
        // and falling all the way
        let mut last = f32::MAX;
        for k in 0..=100 {
            let l = lr_at_progress(&cosine, 0, f64::from(k) / 100.0);
            assert!(l <= last, "cosine rose at {k}: {l} > {last}");
            last = l;
        }
    }

    fn parse(extra: &[&str]) -> Result<Config, String> {
        let mut args = vec!["--data", "d", "--out", "o"];
        args.extend_from_slice(extra);
        parse_from(&args.iter().map(|s| s.to_string()).collect::<Vec<_>>())
    }

    #[test]
    fn numeric_flags_are_range_checked() {
        for (flags, want) in [
            (
                &["--epochs", "0"][..],
                "--epochs must be at least 1 (0 only with --init or --init-ft)",
            ),
            (&["--threads", "0"], "--threads must be 1 to"),
            (&["--threads", "100000"], "--threads must be 1 to"),
            (&["--batch", "0"], "--batch must be at least 1"),
            (&["--limit", "0"], "--limit must be at least 1"),
            (&["--lr", "0"], "--lr 0 must be a finite number above 0"),
            (&["--lr", "-1"], "--lr -1"),
            (&["--lr", "NaN"], "--lr NaN"),
            (&["--lr", "inf"], "--lr inf"),
            (&["--wdl", "1.5"], "--wdl 1.5 must be between 0 and 1"),
            (&["--wdl", "NaN"], "--wdl NaN"),
            (&["--validation", "1"], "--validation 1 must be"),
            (&["--validation", "-0.1"], "--validation -0.1"),
            (
                &["--out", "--epochs"],
                "--out needs a value, got the flag --epochs",
            ),
            (&["--epochs"], "--epochs needs a value"),
        ] {
            let e = parse(flags).unwrap_err();
            assert!(e.contains(want), "{flags:?}: {e}");
        }
        // The edges that are fine, and --stats needing none of the training numbers.
        parse(&["--wdl", "0", "--validation", "0", "--lr", "1e-9"]).unwrap();
        parse(&["--wdl", "1"]).unwrap();
        let stats = ["--data", "d", "--stats", "--epochs", "0"].map(String::from);
        parse_from(&stats).unwrap();
        // No --data.
        let none = ["--out", "o"].map(String::from);
        assert_eq!(parse_from(&none).unwrap_err(), "--data is required");
    }

    fn scratch_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("nnue-trainer-load-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_records(path: &std::path::Path, records: &[ChessBoard]) {
        let bytes: Vec<u8> = records.iter().flat_map(|r| r.to_bytes()).collect();
        std::fs::write(path, bytes).unwrap();
    }

    /// Missing, empty, truncated and corrupt data are errors that name the file, not panics.
    #[test]
    fn bad_data_is_an_error_not_a_panic() {
        let board = Board::from_fen("4k3/8/8/8/8/8/PP6/3RK1NR w - - 0 1").unwrap();
        let good = ChessBoard::from_board(&board, 10, 1);
        let dir = scratch_dir("bad");
        let load =
            |d: &std::path::Path| load_dirs(&[d.to_path_buf()], usize::MAX).map(|l| l.boards.len());

        let missing = dir.join("nope");
        assert!(load(&missing).unwrap_err().contains("data directory"));
        assert!(load(&dir).unwrap_err().contains("no .bin files"));
        std::fs::write(dir.join("notes.txt"), "x").unwrap();
        assert!(load(&dir).unwrap_err().contains("no .bin files"));

        write_records(&dir.join("a.bin"), &[good, good]);
        assert_eq!(load(&dir), Ok(2));
        // Truncated by one byte: names the file and the size.
        let mut bytes = std::fs::read(dir.join("a.bin")).unwrap();
        bytes.pop();
        std::fs::write(dir.join("a.bin"), &bytes).unwrap();
        let e = load(&dir).unwrap_err();
        assert!(
            e.contains("a.bin") && e.contains("63 bytes") && e.contains("truncated"),
            "{e}"
        );
        // An empty file is no data.
        std::fs::write(dir.join("a.bin"), []).unwrap();
        assert!(load(&dir).unwrap_err().contains("no positions"));

        // Corrupt records: each field a trainer indexes with.
        let mut bad = good;
        bad.pcs[0] = 0x0F; // piece code 15: colour 1, piece 7
        write_records(&dir.join("a.bin"), &[good, bad]);
        let e = load(&dir).unwrap_err();
        assert!(
            e.contains("a.bin: record 1:") && e.contains("not a piece"),
            "{e}"
        );
        let mut bad = good;
        bad.result = 7;
        write_records(&dir.join("a.bin"), &[bad]);
        assert!(load(&dir).unwrap_err().contains("result 7"));
        let mut bad = good;
        bad.occ = !0; // 64 pieces would overflow the 32-slot sample
        write_records(&dir.join("a.bin"), &[bad]);
        assert!(load(&dir).unwrap_err().contains("64 pieces"));
        // Random bytes.
        let noise: Vec<u8> = (0..320u32)
            .map(|i| (i.wrapping_mul(2654435761) >> 13) as u8)
            .collect();
        std::fs::write(dir.join("a.bin"), noise).unwrap();
        let e = load(&dir).unwrap_err();
        assert!(e.contains("a.bin: record 0:"), "{e}");

        // --limit keeps the first positions and still validates what it reads.
        write_records(&dir.join("a.bin"), &[good, good, good]);
        write_records(&dir.join("b.bin"), &[good]);
        let l = load_dirs(std::slice::from_ref(&dir), 2).unwrap();
        assert_eq!((l.boards.len(), l.files.clone()), (2, vec![0, 0]));
        let l = load_dirs(std::slice::from_ref(&dir), usize::MAX).unwrap();
        assert_eq!(l.files, vec![0, 0, 0, 1]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn sha256_matches_the_standard_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        // 56 bytes: the padding spills into a second block.
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        // Exactly one block of data, then a block of padding alone.
        assert_eq!(
            sha256_hex(&[b'a'; 64]),
            "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb"
        );
        assert_eq!(
            sha256_hex(&vec![b'a'; 1_000_000]),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    fn loaded(boards: Vec<ChessBoard>) -> Loaded {
        let files = (0..boards.len() as u32).map(|i| i / 7).collect();
        Loaded { boards, files }
    }

    /// `--dedupe` keeps the first copy of each board (with its own score and file), in order,
    /// and counts what went; the score, result and game id do not make a board different.
    #[test]
    fn dedupe_keeps_the_first_copy_of_each_board() {
        let base = tiny_data(); // 80 positions of 5 boards, each 16 times
        let mut data = loaded(base.clone());
        let removed = dedupe(&mut data, &HashSet::new());
        assert_eq!(removed, 75);
        assert_eq!(data.boards, base[..5].to_vec());
        assert_eq!(data.files, vec![0; 5]);
        // A second pass finds nothing.
        assert_eq!(dedupe(&mut data, &HashSet::new()), 0);
        // Differences in score, result and game id are not differences in the board.
        let mut twin = base[0];
        twin.score += 1;
        twin.result = (twin.result + 1) % 3;
        twin.set_game_id(99);
        assert_eq!(board_key(&twin), board_key(&base[0]));
        let mut one = loaded(vec![base[0], twin]);
        assert_eq!(dedupe(&mut one, &HashSet::new()), 1);
        assert_eq!(one.boards, vec![base[0]]);
        // A different board is kept.
        let mut two = loaded(vec![base[0], base[1]]);
        assert_eq!(dedupe(&mut two, &HashSet::new()), 0);
        // The val file's boards go too, even a first copy.
        let exclude: HashSet<u64> = [board_key(&base[1])].into();
        let mut three = loaded(base[..5].to_vec());
        assert_eq!(dedupe(&mut three, &exclude), 1);
        assert_eq!(three.boards.len(), 4);
        assert!(!three.boards.contains(&base[1]));
    }

    /// The same weights give the same two validation losses, whatever the thread count; the
    /// result-only loss is the blended one when the target is the result alone.
    #[test]
    fn validation_losses_are_reproducible() {
        let mut rng = Rng(5);
        let p = init(&mut rng, false);
        let mut val = Vec::new();
        for _ in 0..30 {
            val.extend(tiny_data()); // 2400 positions, so several threads each get blocks
        }
        let first = val_losses(&p, &val, 0.25, 2.0, 1);
        assert_eq!(first, val_losses(&p, &val, 0.25, 2.0, 1));
        for threads in [2, 3, 7, 64] {
            assert_eq!(first, val_losses(&p, &val, 0.25, 2.0, threads), "{threads}");
        }
        assert!(
            first.0 > 0.0 && first.1 > 0.0 && first.0 != first.1,
            "{first:?}"
        );
        let pure = val_losses(&p, &val, 1.0, 2.0, 2);
        assert_eq!(pure.0, pure.1, "wdl 1 blends nothing but the result");
        // The blended figure is the mean of the per-position loss the trainer minimises.
        let by_hand = val
            .iter()
            .map(|b| f64::from(loss_only(&p, &decode(b, 0.25), 2.0)))
            .sum::<f64>()
            / val.len() as f64;
        assert!((first.0 - by_hand).abs() < 1e-9, "{} vs {by_hand}", first.0);
        let none = val_losses(&p, &[], 0.25, 2.0, 2);
        assert!(none.0.is_nan() && none.1.is_nan());
    }

    /// A record without a game result (`RESULT_NONE`, an imported evaluation) is fitted on its
    /// score alone whatever `--wdl` is, and stays out of the result-only validation loss.
    #[test]
    fn records_without_a_result_use_the_score_alone() {
        use lemonate::nnue::data::RESULT_NONE;
        let mut rng = Rng(5);
        let p = init(&mut rng, false);
        let with: Vec<ChessBoard> = tiny_data();
        let mut none = with.clone();
        for b in &mut none {
            b.result = RESULT_NONE;
        }
        for (w, n) in with.iter().zip(&none) {
            let score = sigmoid(f32::from(w.score) / SCALE as f32);
            assert_eq!(decode(n, 0.25).target, score);
            assert_eq!(decode(n, 1.0).target, score);
            assert_eq!(decode(w, 0.0).target, score);
        }
        // Mixed: the result-only loss is the one of the records with a result.
        let mixed: Vec<ChessBoard> = with.iter().chain(&none).copied().collect();
        let (blend_mixed, result_mixed) = val_losses(&p, &mixed, 0.25, 2.0, 3);
        let (_, result_with) = val_losses(&p, &with, 0.25, 2.0, 3);
        assert_eq!(result_mixed, result_with);
        let by_hand = mixed
            .iter()
            .map(|b| f64::from(loss_only(&p, &decode(b, 0.25), 2.0)))
            .sum::<f64>()
            / mixed.len() as f64;
        assert!(
            (blend_mixed - by_hand).abs() < 1e-9,
            "{blend_mixed} vs {by_hand}"
        );
        // Only records without a result: no result-only loss.
        let (blend_none, result_none) = val_losses(&p, &none, 0.25, 2.0, 3);
        assert!(
            blend_none > 0.0 && result_none.is_nan(),
            "{blend_none} {result_none}"
        );
    }

    #[test]
    fn val_and_dedupe_flags_are_parsed_and_checked() {
        let cfg = parse(&["--val", "v.bin", "--dedupe"]).unwrap();
        assert_eq!(cfg.val_file, Some(PathBuf::from("v.bin")));
        assert!(cfg.dedupe);
        let cfg = parse(&[]).unwrap();
        assert_eq!((cfg.val_file, cfg.dedupe), (None, false));
        assert_eq!(
            parse(&["--val", "v.bin", "--validation", "0.02"]).unwrap_err(),
            "--val replaces the validation split, so it cannot be combined with --validation"
        );
        assert_eq!(parse(&["--val"]).unwrap_err(), "--val needs a value");
    }

    /// `--stream` is off by default; its two sizes need it and are checked against each other;
    /// `--dedupe` (which needs every board in memory) is refused with it.
    #[test]
    fn stream_flags_are_parsed_and_checked() {
        let off = parse(&[]).unwrap();
        assert_eq!(
            (off.stream, off.shuffle_buffer, off.stream_chunk),
            (false, 50_000_000, 65_536)
        );
        let on = parse(&["--stream"]).unwrap();
        assert_eq!(
            (on.stream, on.shuffle_buffer, on.stream_chunk),
            (true, 50_000_000, 65_536)
        );
        let sized = parse(&[
            "--stream",
            "--shuffle-buffer",
            "1000000",
            "--stream-chunk",
            "4096",
        ])
        .unwrap();
        assert_eq!(
            (sized.shuffle_buffer, sized.stream_chunk),
            (1_000_000, 4096)
        );
        // The buffer may be exactly one chunk.
        parse(&["--stream", "--shuffle-buffer", "10", "--stream-chunk", "10"]).unwrap();
        // The options that go with it: --val and --limit are fine; --val still replaces
        // --validation.
        let with_val = parse(&["--stream", "--val", "v.bin", "--limit", "5"]).unwrap();
        assert_eq!(
            (with_val.stream, with_val.val_file, with_val.limit),
            (true, Some(PathBuf::from("v.bin")), 5)
        );
        assert_eq!(
            parse(&["--stream", "--val", "v.bin", "--validation", "0"]).unwrap_err(),
            "--val replaces the validation split, so it cannot be combined with --validation"
        );

        for (flags, want) in [
            (
                &["--shuffle-buffer", "100"][..],
                "--shuffle-buffer only applies with --stream",
            ),
            (
                &["--stream-chunk", "100"],
                "--stream-chunk only applies with --stream",
            ),
            // The first of the two on the line is the one named.
            (
                &["--stream-chunk", "100", "--shuffle-buffer", "100"],
                "--stream-chunk only applies with --stream",
            ),
            (
                &["--stream", "--dedupe"],
                "--dedupe cannot be combined with --stream: finding repeated boards needs every board in memory (--val still counts the training boards that are in its file)",
            ),
            (
                &["--stream", "--stream-chunk", "0"],
                "--stream-chunk must be at least 1",
            ),
            (
                &["--stream", "--shuffle-buffer", "1000"],
                "--shuffle-buffer 1000 must be at least --stream-chunk 65536: a whole chunk has to fit in the buffer",
            ),
            (
                &[
                    "--stream",
                    "--shuffle-buffer",
                    "99",
                    "--stream-chunk",
                    "100",
                ],
                "--shuffle-buffer 99 must be at least --stream-chunk 100: a whole chunk has to fit in the buffer",
            ),
            (
                &["--stream", "--shuffle-buffer", "x"],
                "--shuffle-buffer: bad value x",
            ),
            (
                &["--stream", "--stream-chunk", "-4"],
                "--stream-chunk: bad value -4",
            ),
            (
                &["--stream", "--shuffle-buffer"],
                "--shuffle-buffer needs a value",
            ),
        ] {
            assert_eq!(parse(flags).unwrap_err(), want, "{flags:?}");
        }
    }

    /// The in-memory validation split is `choose_val_games` plus marking the runs: for a seed
    /// it still holds out exactly the games the shared function picks.
    #[test]
    fn choose_val_games_picks_whole_games_in_a_seeded_order() {
        let sizes = [10usize, 40, 25, 5, 60, 30, 20, 10];
        let total: usize = sizes.iter().sum();
        let pick = |fraction: f64, seed: u64| {
            let (chosen, taken, n) = choose_val_games(&sizes, total, fraction, &mut Rng(seed));
            let by_hand: usize = sizes
                .iter()
                .zip(&chosen)
                .filter(|(_, c)| **c)
                .map(|(s, _)| s)
                .sum();
            assert_eq!(taken, by_hand);
            assert_eq!(n, chosen.iter().filter(|c| **c).count());
            (chosen, taken, n)
        };
        let (_, taken, n) = pick(0.25, 1);
        assert!(
            (total / 4..=total / 2).contains(&taken),
            "{taken} of {total}"
        );
        assert!(n >= 1);
        assert_eq!(pick(0.25, 1), pick(0.25, 1));
        assert_ne!(pick(0.25, 1).0, pick(0.25, 2).0);
        // Nothing wanted, nothing taken; never the whole data.
        assert_eq!(pick(0.0, 1).1, 0);
        assert!(pick(0.999, 1).1 < total);
    }

    /// A dense-head (v4) net whose clipped ReLUs sit inside their range for real positions:
    /// feature bias 0.3-0.7 (accumulators mostly in (0, 1)), L1 and L2 biases 0.3-0.7 and
    /// weights a few times the init's, output weights `+-out`, a different output bias per
    /// bucket. A stand-in for a trained net.
    fn active_dense(arch: InputArch, seed: u64, out: f32) -> Vec<f32> {
        let mut rng = Rng(seed);
        let l = Layout::dense(arch);
        let mut p = init_dense(arch, &mut rng, false, None);
        for b in &mut p[l.fb..l.ow] {
            *b = 0.3 + 0.4 * rng.uniform();
        }
        for b in 0..BUCKETS {
            let hp = &mut p[l.head_block(b)];
            let spans = [
                (HW1..HB1, 0.15, 0.0),
                (HB1..HW2, 0.2, 0.5),
                (HW2..HB2, 0.5, 0.0),
                (HB2..HW3, 0.2, 0.5),
                (HW3..HB3, out, 0.0),
            ];
            for (range, half_width, centre) in spans {
                for w in &mut hp[range] {
                    *w = centre + (rng.uniform() * 2.0 - 1.0) * half_width;
                }
            }
            hp[HB3] = 0.25 * (b as f32 - 3.5);
        }
        p
    }

    /// The analytic gradient of a dense-head net matches a central finite difference in every
    /// block: feature weights and bias, and each head layer's weights and bias (at the entry of
    /// largest gradient in the block, so none is a trivial zero).
    #[test]
    fn dense_gradient_matches_finite_difference() {
        let board =
            Board::from_fen("r1bqk2r/pp1nbppp/2p2n2/3p4/3P4/2N1PN2/PPP1BPPP/R1BQK2R b KQkq - 0 1")
                .unwrap();
        for king_buckets in [1u8, 4] {
            let arch = InputArch::Mirrored { king_buckets };
            let l = Layout::dense(arch);
            let p = active_dense(arch, 42, 0.3);
            let s = decode_for(arch, &ChessBoard::from_board(&board, 85, 2), 0.25);
            let mut g = vec![0f32; l.params];
            let mut acc = [0f32; 2 * H];
            let loss = backward(&p, &s, &mut g, &mut acc, 2.0);
            assert_eq!(loss, loss_only(&p, &s, 2.0));
            let miss = sigmoid(forward(&p, &s, &mut acc)) - s.target;
            assert!(miss.abs() > 0.05, "miss {miss}");
            let hb = l.head_block(s.bucket).start;
            // Other buckets' heads get nothing.
            for b in (0..BUCKETS).filter(|&b| b != s.bucket) {
                assert!(g[l.head_block(b)].iter().all(|&x| x == 0.0), "bucket {b}");
            }
            let blocks = [
                FW..l.fb,
                l.fb..l.ow,
                hb + HW1..hb + HB1,
                hb + HB1..hb + HW2,
                hb + HW2..hb + HB2,
                hb + HB2..hb + HW3,
                hb + HW3..hb + HB3,
                hb + HB3..hb + HEAD,
            ];
            for block in blocks {
                let i = block
                    .clone()
                    .max_by(|&a, &b| g[a].abs().total_cmp(&g[b].abs()))
                    .unwrap();
                assert!(g[i] != 0.0, "block {block:?} has no gradient");
                let eps = 1e-3f32;
                let mut q = p.clone();
                q[i] += eps;
                let up = loss_only(&q, &s, 2.0);
                q[i] -= 2.0 * eps;
                let down = loss_only(&q, &s, 2.0);
                let numeric = (up - down) / (2.0 * eps);
                let tol = 1e-4 + 0.05 * numeric.abs().max(g[i].abs());
                assert!(
                    (numeric - g[i]).abs() <= tol,
                    "{king_buckets} kb, param {i} of {block:?}: analytic {} numeric {numeric}",
                    g[i]
                );
            }
        }
    }

    /// The positions of `bench/sts/sts.epd` (1,500, all phases) and `bench/suite.epd`.
    fn epd_boards() -> Vec<Board> {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        ["bench/sts/sts.epd", "bench/suite.epd"]
            .iter()
            .flat_map(|f| read_epd(&root.join(f)).unwrap())
            .collect()
    }

    /// `p` (a dense-head net) with every weight moved to its quantisation grid: the float
    /// function of the integers the engine reads.
    fn snap_dense(arch: InputArch, p: &[f32]) -> Vec<f32> {
        let l = Layout::dense(arch);
        let snap = |x: f32, scale: i32| (x * scale as f32).round() / scale as f32;
        let mut q: Vec<f32> = p[..l.ow].iter().map(|&x| snap(x, QA)).collect();
        for b in 0..BUCKETS {
            let hp = &p[l.head_block(b)];
            for (i, &x) in hp.iter().enumerate() {
                let bias = matches!(i, HB1..HW2 | HB2..HW3 | HB3);
                q.push(snap(x, if bias { Q_ACT * Q_HEAD } else { Q_HEAD }));
            }
        }
        q
    }

    /// The factoriser: a factorised net evaluates exactly like the plain net with each bucket's weights plus the shared
    /// block's, and the file it writes is that plain net: the engine reads it and agrees (flat and dense heads).
    #[test]
    fn a_factorised_net_is_the_plain_net_with_the_shared_block_folded_in() {
        let boards = epd_boards();
        for king_buckets in [2u8, 4] {
            let fact = InputArch::MirroredFactored { king_buckets };
            let plain = InputArch::Mirrored { king_buckets };
            assert_eq!(fact.inputs(), plain.inputs() + INPUTS);
            // Dense: bucket rows start at zero, so give them (and the shared block) random weights.
            let mut p = active_dense(fact, 13, 1.0);
            let mut rng = Rng(5);
            for w in &mut p[FW..FW + fact.inputs() * H] {
                *w = (rng.uniform() * 2.0 - 1.0) * 0.05;
            }
            let folded = fold_factoriser(king_buckets, &p).unwrap();
            assert_eq!(folded.len(), Layout::dense(plain).params);
            let mut acc = [0f32; 2 * H];
            for board in boards.iter().take(400) {
                let cb = ChessBoard::from_board(board, 0, 1);
                let (sf, sp) = (decode_for(fact, &cb, 0.25), decode_for(plain, &cb, 0.25));
                assert_eq!(sf.len, 2 * sp.len, "every piece also has its shared input");
                let a = forward(&p, &sf, &mut acc);
                let b = forward(&folded, &sp, &mut acc);
                assert!(
                    (a - b).abs() < 1e-3 * (1.0 + a.abs()),
                    "{a} against folded {b}"
                );
            }
            // The written file is the folded net, and the engine loads it.
            let bytes = quantise_for(fact, &p).unwrap();
            assert_eq!(bytes, quantise_for(plain, &folded).unwrap());
            let (header, _) = NetHeader::parse(&bytes).unwrap();
            assert_eq!(header, NetHeader::dense(king_buckets));
            lemonate::nnue::Network::from_bytes(&bytes).unwrap();
        }
    }

    /// A factorised net starts with every king bucket at the shared block (the bucket inputs are zero), and the shared
    /// block has the usual random start.
    #[test]
    fn a_factorised_net_starts_with_zero_bucket_inputs() {
        let arch = InputArch::MirroredFactored { king_buckets: 4 };
        let p = init_dense(arch, &mut Rng(3), false, None);
        let block = INPUTS * H;
        assert!(p[FW..FW + 4 * block].iter().all(|&w| w == 0.0));
        assert!(p[FW + 4 * block..FW + 5 * block].iter().any(|&w| w != 0.0));
    }

    #[test]
    fn the_factoriser_flag_needs_king_buckets() {
        assert_eq!(
            parse(&["--arch", "v4", "--king-buckets", "4", "--factoriser"])
                .unwrap()
                .arch,
            InputArch::MirroredFactored { king_buckets: 4 }
        );
        for (flags, want) in [
            (&["--factoriser"][..], "--factoriser needs --arch v3 or v4"),
            (
                &["--arch", "v4", "--factoriser"],
                "--factoriser shares weights between king buckets, so it needs --king-buckets 2 or 4",
            ),
            (
                &["--arch", "v4", "--king-buckets", "1", "--factoriser"],
                "--factoriser shares weights between king buckets, so it needs --king-buckets 2 or 4",
            ),
        ] {
            assert_eq!(parse(flags).unwrap_err(), want, "{flags:?}");
        }
    }

    /// The engine reading the quantised v4 file agrees with the trainer's float forward pass on
    /// 1,515 positions, within the quantisation error, for 1 and 4 king buckets: the head's int8
    /// weights (steps of 1/64) and the floors of the pairwise products and of the activations
    /// (steps of 1/127) cost a few centipawns on evaluations of several hundred. Run with
    /// `--nocapture` to see the figures.
    #[test]
    fn engine_matches_trainer_with_a_dense_head() {
        let boards = epd_boards();
        assert!(boards.len() > 1500);
        for king_buckets in [1u8, 4] {
            let arch = InputArch::Mirrored { king_buckets };
            let p = active_dense(arch, 11, 1.0);
            let bytes = quantise_for(arch, &p).unwrap();
            let (header, _) = NetHeader::parse(&bytes).unwrap();
            assert_eq!(header, NetHeader::dense(king_buckets));
            assert_eq!(
                bytes.len() as u64,
                lemonate::nnue::HEADER_SIZE as u64 + header.payload_bytes()
            );
            let net = lemonate::nnue::Network::from_bytes(&bytes).unwrap();
            assert!(net.has_head());
            // The float net on the quantisation grid: what is left is the activations' rounding.
            let snapped = snap_dense(arch, &p);
            let (mut max, mut sum, mut size, mut max_s, mut sum_s) = (0f32, 0f64, 0f64, 0f32, 0f64);
            let mut acc = [0f32; 2 * H];
            for board in &boards {
                let s = decode_for(arch, &ChessBoard::from_board(board, 0, 1), 0.25);
                let float = forward(&p, &s, &mut acc) * SCALE as f32;
                let grid = forward(&snapped, &s, &mut acc) * SCALE as f32;
                let int = net.evaluate(board) as f32;
                let (d, ds) = ((float - int).abs(), (grid - int).abs());
                (max, max_s) = (max.max(d), max_s.max(ds));
                sum += f64::from(d);
                sum_s += f64::from(ds);
                size += f64::from(float.abs());
            }
            let n = boards.len() as f64;
            println!(
                "dense head, {king_buckets} king bucket(s), {} positions, mean |eval| {:.1} cp: \
                 engine vs trainer float mean |diff| {:.2} cp, max {max:.1}; vs float on the \
                 quantised weights mean {:.2}, max {max_s:.1}",
                boards.len(),
                size / n,
                sum / n,
                sum_s / n
            );
            // Measured: against the float net mean 17.6 cp, max 84.5 (1 king bucket, mean |eval|
            // 593) and mean 32.5, max 80.3 (4, mean |eval| 418): the int8 weights' steps of 1/64
            // against L1 weights of +-0.15 move each L1 sum by a fixed amount, so most of it is
            // one offset per net. On the grid mean 3.2 and 3.5, max 18.3: the activations'
            // steps of 1/127.
            // The quantisation errors of random weights grow with the width (tuned at H = 512).
            let width = (H as f64 / 512.0).sqrt().max(1.0);
            let width32 = width as f32;
            assert!(
                size / n > 100.0,
                "evaluations too small to test: {}",
                size / n
            );
            assert!(
                sum / n < 45.0 * width && max < 120.0 * width32,
                "mean |diff| {} max {max}",
                sum / n
            );
            assert!(
                sum_s / n < 5.0 * width && max_s < 30.0 * width32,
                "on the grid: mean {} max {max_s}",
                sum_s / n
            );
        }
    }

    /// `--arch v4` is the v3 inputs with a dense head; `--init-ft` needs it and excludes
    /// `--init`; `--grow` cannot make one.
    #[test]
    fn dense_head_flags_are_parsed_and_checked() {
        let cfg = parse(&["--arch", "v4"]).unwrap();
        assert_eq!(
            (cfg.head, cfg.arch),
            (true, InputArch::Mirrored { king_buckets: 1 })
        );
        let cfg = parse(&["--arch", "v4", "--king-buckets", "4", "--init-ft", "a.f32"]).unwrap();
        assert_eq!(
            (cfg.head, cfg.arch, cfg.init_ft),
            (
                true,
                InputArch::Mirrored { king_buckets: 4 },
                Some(PathBuf::from("a.f32"))
            )
        );
        assert!(!parse(&["--arch", "v3"]).unwrap().head);
        assert!(!parse(&[]).unwrap().head);
        let e = parse(&["--init-ft", "a.f32"]).unwrap_err();
        assert!(e.contains("needs --arch v4"), "{e}");
        let e = parse(&["--arch", "v4", "--init-ft", "a.f32", "--init", "b.f32"]).unwrap_err();
        assert!(e.contains("cannot be combined"), "{e}");
        let e = parse(&["--arch", "v4", "--init", "b.f32", "--grow"]).unwrap_err();
        assert!(e.contains("--grow"), "{e}");
        let e = parse(&["--arch", "v5"]).unwrap_err();
        assert!(e.contains("v2, v3 or v4"), "{e}");
        let e = parse(&["--quant-report", "x.epd"]).unwrap_err();
        assert!(e.contains("--epochs 0"), "{e}");
        let ok = [
            "--out",
            "o",
            "--init",
            "a.f32",
            "--epochs",
            "0",
            "--quant-report",
            "x.epd",
        ];
        let cfg = parse_from(&ok.map(String::from)).unwrap();
        assert_eq!(cfg.quant_report, Some(PathBuf::from("x.epd")));
    }

    /// `--init-ft` copies a v3 net's feature weights and bias and draws one head for all
    /// buckets; a file of another size is refused; a v4 `.f32` loads back with `--init`.
    #[test]
    fn init_ft_takes_the_feature_transformer_of_a_v3_net() {
        let arch = InputArch::Mirrored { king_buckets: 2 };
        let flat = Layout::new(arch);
        let v3: Vec<f32> = (0..flat.params).map(|i| (i % 97) as f32 * 0.01).collect();
        let path = write_f32("ft-v3.f32", &v3);
        let ft = load_ft(arch, &path).unwrap();
        let p = init_dense(arch, &mut Rng(3), false, Some(&ft));
        std::fs::remove_file(&path).unwrap();
        let l = Layout::dense(arch);
        assert_eq!(p.len(), l.params);
        assert_eq!(&p[..l.ow], &v3[..flat.ow]);
        let head0 = &p[l.head_block(0)];
        assert!(head0[HW1..HB1].iter().any(|&w| w != 0.0));
        assert!(head0[HB1..HW2].iter().all(|&b| b == 0.0));
        for b in 1..BUCKETS {
            assert_eq!(&p[l.head_block(b)], head0);
        }
        let short = write_f32("ft-short.f32", &v3[..v3.len() - 1]);
        let e = load_ft(arch, &short).unwrap_err();
        std::fs::remove_file(&short).unwrap();
        assert!(e.contains("expected"), "{e}");
        assert_eq!(Layout::of(l.params), l);
        let v4 = write_f32("v4.f32", &p);
        assert_eq!(load_init_net(arch, true, &v4, false).unwrap(), p);
        let v3_path = write_f32("v3-as-v4.f32", &v3);
        let e = load_init_net(arch, true, &v3_path, false).unwrap_err();
        assert!(e.contains("--init-ft"), "{e}");
        std::fs::remove_file(&v4).unwrap();
        std::fs::remove_file(&v3_path).unwrap();
    }

    /// A short dense-head run trains (the loss on its data falls), is deterministic, and its
    /// export is a v4 net the engine loads.
    #[test]
    fn dense_head_trains_and_exports() {
        let arch = InputArch::Mirrored { king_buckets: 1 };
        let cfg = Config {
            epochs: 20,
            threads: 2,
            batch: 20,
            lr: 0.01,
            arch,
            head: true,
            ..Config::default()
        };
        // One label per position (tiny_data gives each 16 different ones): something to learn.
        let data: Vec<ChessBoard> = tiny_data()
            .iter()
            .enumerate()
            .map(|(i, cb)| {
                let mut cb = *cb;
                cb.score = [-500, -150, 0, 200, 600][i % 5];
                cb
            })
            .collect();
        let (val, train) = data.split_at(8);
        let run = || {
            let mut rng = Rng(77);
            let p = init_dense(arch, &mut rng, false, None);
            let before = val_losses_for(arch, &p, train, 0.25, 2.0, 1).0;
            let last = run_training(&cfg, train, val, p, &mut rng, |_| {});
            (
                before,
                val_losses_for(arch, &last, train, 0.25, 2.0, 1).0,
                last,
            )
        };
        let (before, after, a) = run();
        assert!(after < 0.9 * before, "training loss {before} -> {after}");
        assert_eq!(run().2, a, "not deterministic");
        let net = lemonate::nnue::Network::from_bytes(&quantise_for(arch, &a).unwrap()).unwrap();
        assert!(net.has_head());
    }
}
