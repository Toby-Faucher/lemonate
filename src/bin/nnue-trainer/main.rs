//! CPU trainer for the `(768 -> H) x 2 -> 1` SCReLU network in `lemonate::nnue`.
//!
//! Reads bulletformat `ChessBoard` files (from `datagen`), trains in f32 with Adam on the
//! mean squared error between `sigmoid(out)` and a blend of `sigmoid(score / 400)` and the game
//! result, and writes the quantised net in the engine's format (`lemonate::nnue::Network`).
//! The trainer is deterministic for a given data set, seed and thread count.
//!
//! ```text
//! nnue-trainer --data DIR [--data DIR2] --out net.nnue [--epochs 40] [--threads 4]
//! ```

use lemonate::nnue::data::{ChessBoard, RECORD_SIZE};
use lemonate::nnue::{HIDDEN, INPUTS, QA, QB, SCALE};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

const H: usize = HIDDEN;
/// Weights are kept within this bound so the quantised i16 values cannot overflow.
const CLIP: f32 = 1.98;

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
}

const USAGE: &str = "usage: nnue-trainer --data DIR [--data DIR ...] --out FILE [--epochs 40] \
[--threads 4] [--batch 16384] [--lr 0.001] [--wdl 0.25] [--seed 1] [--validation 0.01] [--limit N]";

fn parse_args() -> Result<Config, String> {
    let mut cfg = Config {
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
    };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut it = args.iter();
    while let Some(flag) = it.next() {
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
            _ => return Err(format!("unknown flag {flag}")),
        }
    }
    if cfg.data.is_empty() || cfg.out.as_os_str().is_empty() || cfg.threads == 0 || cfg.batch == 0 {
        return Err("--data and --out are required".into());
    }
    Ok(cfg)
}

/// One training position's features and target, decoded from its record when used.
struct Sample {
    /// Feature indices from the side to move's view, then the other side's.
    stm: [u16; 32],
    ntm: [u16; 32],
    len: usize,
    target: f32,
}

fn decode(cb: &ChessBoard, wdl: f32) -> Sample {
    let mut s = Sample {
        stm: [0; 32],
        ntm: [0; 32],
        len: 0,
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
/// output weights `[2H]` (side to move first), output bias.
const FW: usize = 0;
const FB: usize = FW + INPUTS * H;
const OW: usize = FB + H;
const OB: usize = OW + 2 * H;
const PARAMS: usize = OB + 1;

fn init(rng: &mut Rng) -> Vec<f32> {
    let mut p = vec![0f32; PARAMS];
    // Uniform in +-1/sqrt(fan_in), as for a dense layer (fan in 768 and 2H).
    let a = 1.0 / (INPUTS as f32).sqrt();
    for w in &mut p[FW..FB] {
        *w = (rng.uniform() * 2.0 - 1.0) * a;
    }
    let b = 1.0 / ((2 * H) as f32).sqrt();
    for w in &mut p[OW..OB] {
        *w = (rng.uniform() * 2.0 - 1.0) * b;
    }
    p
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
    let ow = &p[OW..OB];
    let mut out = p[OB];
    for i in 0..2 * H {
        out += screlu(acc[i]) * ow[i];
    }
    out
}

/// Adds this sample's gradient into `g` and returns its loss.
fn backward(p: &[f32], s: &Sample, g: &mut [f32], acc: &mut [f32; 2 * H]) -> f32 {
    let out = forward(p, s, acc);
    let pred = sigmoid(out);
    let err = pred - s.target;
    let d_out = 2.0 * err * pred * (1.0 - pred);
    g[OB] += d_out;
    let ow = &p[OW..OB];
    let mut d_acc = [0f32; 2 * H];
    for i in 0..2 * H {
        let x = acc[i];
        g[OW + i] += d_out * screlu(x);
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
    err * err
}

fn loss_only(p: &[f32], s: &Sample) -> f32 {
    let mut acc = [0f32; 2 * H];
    let e = sigmoid(forward(p, s, &mut acc)) - s.target;
    e * e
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

/// The engine's file layout (see `lemonate::nnue::Network`): little-endian i16 feature weights
/// `[INPUTS][H]` x QA, feature bias `[H]` x QA, output weights `[2H]` x QB, output bias x QA*QB.
fn quantise(p: &[f32]) -> Vec<u8> {
    let q = |x: f32, s: i32| -> i16 { (x * s as f32).round().clamp(-32767.0, 32767.0) as i16 };
    let mut out = Vec::with_capacity(2 * PARAMS);
    for &w in &p[FW..FB] {
        out.extend_from_slice(&q(w, QA).to_le_bytes());
    }
    for &w in &p[FB..OW] {
        out.extend_from_slice(&q(w, QA).to_le_bytes());
    }
    for &w in &p[OW..OB] {
        out.extend_from_slice(&q(w, QB).to_le_bytes());
    }
    out.extend_from_slice(&q(p[OB], QA * QB).to_le_bytes());
    out
}

fn save(cfg: &Config, p: &[f32], suffix: &str) {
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
    rng.shuffle(&mut boards);
    let samples = boards;
    let n_val = ((samples.len() as f64 * cfg.validation) as usize).min(200_000);
    let (val, train) = samples.split_at(n_val);
    let wdl = cfg.wdl;
    eprintln!(
        "loaded {} positions ({} train, {} validation) in {:.1} s; hidden {H}, {} threads",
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

    let mut p = init(&mut rng);
    let mut adam = Adam {
        m: vec![0.0; PARAMS],
        v: vec![0.0; PARAMS],
        t: 0,
    };
    let mut order: Vec<u32> = (0..train.len() as u32).collect();
    let mut grads: Vec<Vec<f32>> = (0..cfg.threads).map(|_| vec![0f32; PARAMS]).collect();
    let mut total = vec![0f32; PARAMS];

    for epoch in 0..cfg.epochs {
        let te = Instant::now();
        let lr = lr_at(&cfg, epoch);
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
                                l += f64::from(backward(params, &smp, g, &mut acc));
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
        let val_loss = if val.is_empty() {
            f64::NAN
        } else {
            val.iter()
                .map(|b| f64::from(loss_only(&p, &decode(b, wdl))))
                .sum::<f64>()
                / val.len() as f64
        };
        let secs = te.elapsed().as_secs_f64();
        eprintln!(
            "epoch {:>3}/{} lr {lr:.6} train {:.6} val {val_loss:.6} {secs:.1} s ({:.0} pos/s)",
            epoch + 1,
            cfg.epochs,
            train_loss / train.len() as f64,
            train.len() as f64 / secs
        );
        save(&cfg, &p, "");
    }
    eprintln!(
        "done in {:.0} s, wrote {}",
        t0.elapsed().as_secs_f64(),
        cfg.out.display()
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use lemonate::Board;

    /// The analytic gradient matches a central finite difference in every parameter block.
    #[test]
    fn gradient_matches_finite_difference() {
        let mut rng = Rng(42);
        let mut p = init(&mut rng);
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
        backward(&p, &s, &mut g, &mut acc);

        let checks = [
            FW + s.stm[3] as usize * H + 7,
            FW + s.ntm[5] as usize * H + 100,
            FB + 11,
            OW + 3,
            OW + H + 40,
            OB,
        ];
        assert!(
            checks.iter().all(|&i| g[i] != 0.0),
            "a checked gradient is zero, so the test proves nothing"
        );
        for i in checks {
            let eps = 1e-3f32;
            let mut q = p.clone();
            q[i] += eps;
            let up = loss_only(&q, &s);
            q[i] -= 2.0 * eps;
            let down = loss_only(&q, &s);
            let numeric = (up - down) / (2.0 * eps);
            let tol = 1e-4 + 0.05 * numeric.abs().max(g[i].abs());
            assert!(
                (numeric - g[i]).abs() <= tol,
                "param {i}: analytic {} numeric {numeric}",
                g[i]
            );
        }
    }

    /// The quantised file has the size and layout the engine expects.
    #[test]
    fn quantised_net_loads() {
        let p = init(&mut Rng(7));
        let bytes = quantise(&p);
        assert!(lemonate::nnue::Network::from_bytes(&bytes).is_some());
    }
}
