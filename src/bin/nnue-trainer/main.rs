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

use lemonate::nnue::data::{ChessBoard, RECORD_SIZE};
use lemonate::nnue::{
    BUCKETS, HIDDEN, INPUTS, MAX_OUTPUT_WEIGHT, NetHeader, QA, QB, SCALE, bucket,
};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

const H: usize = HIDDEN;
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
    /// Export the mean of the weights after each of the last `avg_last` epochs (0: off, export
    /// the final weights).
    avg_last: usize,
    /// Scale the first-layer init for sparse inputs, see [`init`].
    init_sparse: bool,
    /// Exponent of the error in the loss; 2 is the squared error.
    loss_power: f32,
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
            avg_last: 0,
            init_sparse: false,
            loss_power: 2.0,
        }
    }
}

const USAGE: &str = "usage: nnue-trainer --data DIR [--data DIR ...] --out FILE [--epochs 40] \
[--threads 4] [--batch 16384] [--lr 0.001] [--wdl 0.25] [--seed 1] [--validation 0.01] [--limit N] \
[--init FILE.f32 [--replicate-output]] [--avg-last N] [--init-sparse] [--loss-power 2.0]
       nnue-trainer --data DIR [--data DIR ...] --stats [--limit N]";

fn parse_args() -> Result<Config, String> {
    parse_from(&std::env::args().skip(1).collect::<Vec<String>>())
}

fn parse_from(args: &[String]) -> Result<Config, String> {
    let mut cfg = Config::default();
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
            "--init-sparse" => {
                cfg.init_sparse = true;
                continue;
            }
            _ => {}
        }
        let v = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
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
            "--validation" => cfg.validation = v.parse().map_err(|_| bad.clone())?,
            "--limit" => cfg.limit = v.parse().map_err(|_| bad.clone())?,
            "--init" => cfg.init = Some(PathBuf::from(v)),
            "--avg-last" => cfg.avg_last = v.parse().map_err(|_| bad.clone())?,
            "--loss-power" => cfg.loss_power = v.parse().map_err(|_| bad.clone())?,
            _ => return Err(format!("unknown flag {flag}")),
        }
    }
    if cfg.data.is_empty() || cfg.threads == 0 || cfg.batch == 0 {
        return Err("--data is required".into());
    }
    if !cfg.stats && cfg.out.as_os_str().is_empty() {
        return Err("--out is required (or --stats)".into());
    }
    if cfg.replicate_output && cfg.init.is_none() {
        return Err("--replicate-output needs --init".into());
    }
    if cfg.avg_last > cfg.epochs {
        return Err(format!(
            "--avg-last {} is more than --epochs {}",
            cfg.avg_last, cfg.epochs
        ));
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
    Ok(cfg)
}

/// Most pieces on a board, so most active inputs per perspective (out of `INPUTS`).
const MAX_ACTIVE: usize = 32;

/// One training position's features and target, decoded from its record when used.
struct Sample {
    /// Feature indices from the side to move's view, then the other side's.
    stm: [u16; MAX_ACTIVE],
    ntm: [u16; MAX_ACTIVE],
    len: usize,
    /// Output bucket, from the piece count.
    bucket: usize,
    target: f32,
}

fn decode(cb: &ChessBoard, wdl: f32) -> Sample {
    let mut s = Sample {
        stm: [0; MAX_ACTIVE],
        ntm: [0; MAX_ACTIVE],
        len: 0,
        bucket: bucket(cb.occ.count_ones()),
        target: 0.0,
    };
    for (pc, sq) in cb.pieces() {
        let colour = usize::from(pc >> 3);
        let piece = usize::from(pc & 7);
        let sq = usize::from(sq);
        s.stm[s.len] = (colour * 384 + piece * 64 + sq) as u16;
        s.ntm[s.len] = ((colour ^ 1) * 384 + piece * 64 + (sq ^ 56)) as u16;
        s.len += 1;
    }
    let score = sigmoid(f32::from(cb.score) / SCALE as f32);
    let result = f32::from(cb.result) / 2.0;
    s.target = (1.0 - wdl) * score + wdl * result;
    s
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn load(cfg: &Config) -> Vec<ChessBoard> {
    let mut files = Vec::new();
    for dir in &cfg.data {
        for e in std::fs::read_dir(dir).expect("read data dir") {
            let p = e.expect("dir entry").path();
            if p.extension().is_some_and(|x| x == "bin") {
                files.push(p);
            }
        }
    }
    files.sort();
    let mut out = Vec::new();
    for f in files {
        let bytes = std::fs::read(&f).expect("read data file");
        let (records, rest) = bytes.as_chunks::<RECORD_SIZE>();
        assert!(
            rest.is_empty(),
            "{} is not a whole number of records",
            f.display()
        );
        out.extend(records.iter().map(ChessBoard::from_bytes));
        if out.len() >= cfg.limit {
            out.truncate(cfg.limit);
            break;
        }
    }
    out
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
fn init(rng: &mut Rng, sparse: bool) -> Vec<f32> {
    let mut p = vec![0f32; PARAMS];
    // Uniform in +-1/sqrt(fan_in), as for a dense layer (fan in 768 and 2H).
    let fan_in = if sparse { MAX_ACTIVE } else { INPUTS };
    let a = 1.0 / (fan_in as f32).sqrt();
    for w in &mut p[FW..FB] {
        *w = (rng.uniform() * 2.0 - 1.0) * a;
    }
    let b = 1.0 / ((2 * H) as f32).sqrt();
    for w in &mut p[OW..OW + 2 * H] {
        *w = (rng.uniform() * 2.0 - 1.0) * b;
    }
    replicate_output(&mut p);
    p
}

/// Copy bucket 0's output row and bias into every other bucket.
fn replicate_output(p: &mut [f32]) {
    for b in 1..BUCKETS {
        p.copy_within(OW..OW + 2 * H, OW + b * 2 * H);
        p[OB + b] = p[OB];
    }
}

/// Error naming the first weight that is NaN or infinite.
fn check_finite(p: &[f32]) -> Result<(), String> {
    match p.iter().position(|x| !x.is_finite()) {
        Some(i) => Err(format!("weight {i} is {} (not finite)", p[i])),
        None => Ok(()),
    }
}

/// Float weights from a `.f32` file written by [`save`]. A file of the one-bucket layout (nets
/// 1-8) is widened with `replicate`; it is an error without it, so a bucketed run never
/// starts from a different layout by accident.
fn load_init(path: &std::path::Path, replicate: bool) -> Result<Vec<f32>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let (words, rest) = bytes.as_chunks::<4>();
    if !rest.is_empty() {
        return Err(format!("{}: not a whole number of f32", path.display()));
    }
    let mut w: Vec<f32> = words.iter().map(|b| f32::from_le_bytes(*b)).collect();
    check_finite(&w).map_err(|e| format!("{}: {e}", path.display()))?;
    match (w.len(), replicate) {
        (PARAMS, false) => Ok(w),
        (V1_PARAMS, true) => {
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
        (PARAMS, true) => Err(format!(
            "{} already has {BUCKETS} buckets; drop --replicate-output",
            path.display()
        )),
        (n, _) => Err(format!(
            "{}: {n} weights, expected {PARAMS} (or {V1_PARAMS} for one bucket) at hidden {H}",
            path.display()
        )),
    }
}

fn screlu(x: f32) -> f32 {
    let c = x.clamp(0.0, 1.0);
    c * c
}

/// Forward pass; fills the two accumulators and returns the raw output.
fn forward(p: &[f32], s: &Sample, acc: &mut [f32; 2 * H]) -> f32 {
    let (us, them) = acc.split_at_mut(H);
    us.copy_from_slice(&p[FB..OW]);
    them.copy_from_slice(&p[FB..OW]);
    for &f in &s.stm[..s.len] {
        let row = &p[FW + f as usize * H..][..H];
        us.iter_mut().zip(row).for_each(|(a, w)| *a += w);
    }
    for &f in &s.ntm[..s.len] {
        let row = &p[FW + f as usize * H..][..H];
        them.iter_mut().zip(row).for_each(|(a, w)| *a += w);
    }
    let ow = &p[OW + s.bucket * 2 * H..][..2 * H];
    let mut out = p[OB + s.bucket];
    for i in 0..2 * H {
        out += screlu(acc[i]) * ow[i];
    }
    out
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
fn backward(p: &[f32], s: &Sample, g: &mut [f32], acc: &mut [f32; 2 * H], power: f32) -> f32 {
    let out = forward(p, s, acc);
    let pred = sigmoid(out);
    let err = pred - s.target;
    let (loss, d_err) = power_loss(err, power);
    let d_out = d_err * pred * (1.0 - pred);
    g[OB + s.bucket] += d_out;
    let ow = &p[OW + s.bucket * 2 * H..][..2 * H];
    let g_ow = &mut g[OW + s.bucket * 2 * H..][..2 * H];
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
    let (d_us, d_them) = d_acc.split_at(H);
    for (gb, (a, b)) in g[FB..OW].iter_mut().zip(d_us.iter().zip(d_them)) {
        *gb += a + b;
    }
    for &f in &s.stm[..s.len] {
        let row = &mut g[FW + f as usize * H..][..H];
        row.iter_mut().zip(d_us).for_each(|(gw, d)| *gw += d);
    }
    for &f in &s.ntm[..s.len] {
        let row = &mut g[FW + f as usize * H..][..H];
        row.iter_mut().zip(d_them).for_each(|(gw, d)| *gw += d);
    }
    loss
}

fn loss_only(p: &[f32], s: &Sample, power: f32) -> f32 {
    let mut acc = [0f32; 2 * H];
    let e = sigmoid(forward(p, s, &mut acc)) - s.target;
    power_loss(e, power).0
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

struct Adam {
    m: Vec<f32>,
    v: Vec<f32>,
    t: i32,
}

impl Adam {
    fn step(&mut self, p: &mut [f32], g: &[f32], lr: f32) {
        const B1: f32 = 0.9;
        const B2: f32 = 0.999;
        const EPS: f32 = 1e-8;
        self.t += 1;
        let c1 = 1.0 - B1.powi(self.t);
        let c2 = 1.0 - B2.powi(self.t);
        for i in 0..p.len() {
            self.m[i] = B1 * self.m[i] + (1.0 - B1) * g[i];
            self.v[i] = B2 * self.v[i] + (1.0 - B2) * g[i] * g[i];
            let step = lr * (self.m[i] / c1) / ((self.v[i] / c2).sqrt() + EPS);
            p[i] = (p[i] - step).clamp(-CLIP, CLIP);
        }
    }
}

/// Learning rate for `epoch` (0-based): full rate, then x0.3 at 50%, 75% and 90% of the run.
fn lr_at(cfg: &Config, epoch: usize) -> f32 {
    let f = epoch as f32 / cfg.epochs as f32;
    let drops = [0.5, 0.75, 0.9].iter().filter(|&&d| f >= d).count();
    cfg.lr * 0.3f32.powi(drops as i32)
}

/// The engine's v2 file (see `lemonate::nnue::NetHeader`): the 32-byte header, then little-endian
/// i16 feature weights `[INPUTS][H]` x QA, feature bias `[H]` x QA, output weights
/// `[BUCKETS][2H]` x QB, output bias `[BUCKETS]` x QA*QB.
fn quantise(p: &[f32]) -> Vec<u8> {
    let q = |x: f32, s: i32| -> i16 { (x * s as f32).round().clamp(-32767.0, 32767.0) as i16 };
    let mut out = Vec::with_capacity(lemonate::nnue::HEADER_SIZE + 2 * PARAMS);
    out.extend_from_slice(&NetHeader::current().to_bytes());
    for &w in &p[FW..FB] {
        out.extend_from_slice(&q(w, QA).to_le_bytes());
    }
    for &w in &p[FB..OW] {
        out.extend_from_slice(&q(w, QA).to_le_bytes());
    }
    for &w in &p[OW..OB] {
        // The engine rejects larger output weights; a warm start can carry weights past CLIP.
        let max = f32::from(MAX_OUTPUT_WEIGHT);
        let qw = (w * QB as f32).round().clamp(-max, max) as i16;
        out.extend_from_slice(&qw.to_le_bytes());
    }
    for &w in &p[OB..] {
        out.extend_from_slice(&q(w, QA * QB).to_le_bytes());
    }
    out
}

fn save(cfg: &Config, p: &[f32], suffix: &str) {
    if let Err(e) = check_finite(p) {
        eprintln!("training diverged, not writing the net: {e}");
        std::process::exit(1);
    }
    let path = if suffix.is_empty() {
        cfg.out.clone()
    } else {
        cfg.out.with_extension(suffix)
    };
    let tmp = path.with_extension("tmp");
    let mut f = std::fs::File::create(&tmp).expect("create net file");
    f.write_all(&quantise(p)).expect("write net");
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

fn main() {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{e}\n{USAGE}");
            std::process::exit(2);
        }
    };
    let t0 = Instant::now();
    let mut rng = Rng(cfg.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let mut boards = load(&cfg);
    print_bucket_stats(&bucket_counts(&boards));
    if cfg.stats {
        return;
    }
    rng.shuffle(&mut boards);
    let samples = boards;
    let n_val = ((samples.len() as f64 * cfg.validation) as usize).min(200_000);
    let (val, train) = samples.split_at(n_val);
    eprintln!(
        "loaded {} positions ({} train, {} validation) in {:.1} s; hidden {H}, {BUCKETS} buckets, {} threads",
        samples.len(),
        train.len(),
        val.len(),
        t0.elapsed().as_secs_f64(),
        cfg.threads
    );
    if train.is_empty() {
        eprintln!("no training data");
        std::process::exit(1);
    }

    let p = match &cfg.init {
        Some(path) => load_init(path, cfg.replicate_output).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(2);
        }),
        None => init(&mut rng, cfg.init_sparse),
    };
    if cfg.loss_power != 2.0 {
        eprintln!(
            "loss |error|^{} (train and val columns use it)",
            cfg.loss_power
        );
    }
    if cfg.avg_last > 0 {
        eprintln!(
            "exporting the mean of the weights after each of the last {} epochs",
            cfg.avg_last
        );
    }
    run_training(&cfg, train, val, p, &mut rng, |export| {
        save(&cfg, export, "")
    });
    eprintln!(
        "done in {:.0} s, wrote {}",
        t0.elapsed().as_secs_f64(),
        cfg.out.display()
    );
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
    mut p: Vec<f32>,
    rng: &mut Rng,
    mut on_epoch: impl FnMut(&[f32]),
) -> Vec<f32> {
    let wdl = cfg.wdl;
    let power = cfg.loss_power;
    let mut adam = Adam {
        m: vec![0.0; PARAMS],
        v: vec![0.0; PARAMS],
        t: 0,
    };
    let mut order: Vec<u32> = (0..train.len() as u32).collect();
    let mut grads: Vec<Vec<f32>> = (0..cfg.threads).map(|_| vec![0f32; PARAMS]).collect();
    let mut total = vec![0f32; PARAMS];
    let mut avg = WeightAvg::new(PARAMS);
    let mut export = p.clone();

    for epoch in 0..cfg.epochs {
        let te = Instant::now();
        let lr = lr_at(cfg, epoch);
        rng.shuffle(&mut order);
        let mut train_loss = 0f64;
        for batch in order.chunks(cfg.batch) {
            let per = batch.len().div_ceil(cfg.threads);
            let params = &p;
            let losses: Vec<f64> = std::thread::scope(|s| {
                let handles: Vec<_> = grads
                    .iter_mut()
                    .zip(batch.chunks(per))
                    .map(|(g, part)| {
                        s.spawn(move || {
                            g.fill(0.0);
                            let mut acc = [0f32; 2 * H];
                            let mut l = 0f64;
                            for &i in part {
                                let smp = decode(&train[i as usize], wdl);
                                l += f64::from(backward(params, &smp, g, &mut acc, power));
                            }
                            l
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            train_loss += losses.iter().sum::<f64>();
            let used = batch.len().div_ceil(per);
            let scale = 1.0 / batch.len() as f32;
            total.fill(0.0);
            for g in &grads[..used] {
                total.iter_mut().zip(g).for_each(|(t, x)| *t += x);
            }
            total.iter_mut().for_each(|t| *t *= scale);
            adam.step(&mut p, &total, lr);
        }
        let val_loss = |w: &[f32]| {
            if val.is_empty() {
                f64::NAN
            } else {
                val.iter()
                    .map(|b| f64::from(loss_only(w, &decode(b, wdl), power)))
                    .sum::<f64>()
                    / val.len() as f64
            }
        };
        let val_now = val_loss(&p);
        let secs = te.elapsed().as_secs_f64();
        eprintln!(
            "epoch {:>3}/{} lr {lr:.6} train {:.6} val {val_now:.6} {secs:.1} s ({:.0} pos/s)",
            epoch + 1,
            cfg.epochs,
            train_loss / train.len() as f64,
            train.len() as f64 / secs
        );
        if cfg.avg_last > 0 && epoch + cfg.avg_last >= cfg.epochs {
            avg.add(&p);
            export = avg.mean();
            eprintln!(
                "          mean of the last {} epoch(s): val {:.6}",
                avg.n,
                val_loss(&export)
            );
        } else {
            export.copy_from_slice(&p);
        }
        on_epoch(&export);
    }
    export
}

#[cfg(test)]
mod tests {
    use super::*;
    use lemonate::Board;

    /// The analytic gradient of the loss `|err|^power` matches a central finite difference in
    /// every parameter block.
    fn check_gradient(power: f32) {
        let mut rng = Rng(42);
        let mut p = init(&mut rng, false);
        // Larger feature weights so many hidden units sit inside SCReLU's (0, 1) range.
        p[FB..OW]
            .iter_mut()
            .for_each(|b| *b = 0.3 + 0.4 * rng.uniform());
        let board =
            Board::from_fen("r1bqk2r/pp1nbppp/2p2n2/3p4/3P4/2N1PN2/PPP1BPPP/R1BQK2R b KQkq - 0 1")
                .unwrap();
        let s = decode(&ChessBoard::from_board(&board, 85, 2), 0.25);
        let mut g = vec![0f32; PARAMS];
        let mut acc = [0f32; 2 * H];
        let loss = backward(&p, &s, &mut g, &mut acc, power);
        assert_eq!(loss, loss_only(&p, &s, power));
        // A miss far from zero, where the power loss differs most from the squared error.
        let miss = sigmoid(forward(&p, &s, &mut acc)) - s.target;
        assert!(miss.abs() > 0.05, "miss {miss}");

        let checks = [
            FW + s.stm[3] as usize * H + 7,
            FW + s.ntm[5] as usize * H + 100,
            FB + 11,
            OW + s.bucket * 2 * H + 3,
            OW + s.bucket * 2 * H + H + 40,
            OB + s.bucket,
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
            p[OW + b * 2 * H + 1] = 5.0 * (b as f32 - 3.5); // far past CLIP: clamped, still loads
        }
        let bytes = quantise(&p);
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
        let net = lemonate::nnue::Network::from_bytes(&quantise(&p)).unwrap();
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
            assert!(
                (float - int).abs() < 10.0 + 0.1 * float.abs(),
                "{fen}: trainer {float} engine {int}"
            );
        }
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
}
