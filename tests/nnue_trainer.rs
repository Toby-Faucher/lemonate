//! The trainer's recipe flags (`--avg-last`, `--init-sparse`, `--loss-power`) run end to end and
//! produce nets the engine loads, and a run without them is bit-identical to the trainer before
//! they existed.
//!
//! The data is 1733 positions of 24 games from `datagen --games 24 --nodes 400 --seed 5` (with
//! game ids, as `datagen` writes them), kept in `tests/data/trainer-tiny/`.

use lemonate::nnue::{BUCKETS, HIDDEN, InputArch, NetHeader, Network, NnueStack, SCALE, bucket};
use lemonate::{Board, Color, PieceType};
use std::path::{Path, PathBuf};
use std::process::Command;

/// FNV-1a 64 of the files that the trainer writes for [`BASE_ARGS`] with no recipe flags: the
/// quantised net and the float weights. They were regenerated when the validation set became
/// whole games (the old split took random positions), the one change that alters a default run;
/// from then on they pin the default run against the recipe flags. Regenerated again when `HIDDEN` went
/// from 256 to 384 (net 10d), to 512 (net 10e) and to 768 (net 14v768): the width is part of every written file
/// (the `hidden-512` and `hidden-640` builds have their own values, below).
#[cfg(not(any(
    feature = "hidden-512",
    feature = "hidden-640",
    feature = "hidden-1024"
)))]
const REFERENCE_NET_HASH: u64 = 0xdea1_933a_2a02_a344;
#[cfg(not(any(
    feature = "hidden-512",
    feature = "hidden-640",
    feature = "hidden-1024"
)))]
const REFERENCE_F32_HASH: u64 = 0x290d_ef11_ca1e_4743;
#[cfg(all(
    feature = "hidden-1024",
    not(any(feature = "hidden-512", feature = "hidden-640"))
))]
const REFERENCE_NET_HASH: u64 = 0xbb6f_4df6_bd19_81cd;
#[cfg(all(
    feature = "hidden-1024",
    not(any(feature = "hidden-512", feature = "hidden-640"))
))]
const REFERENCE_F32_HASH: u64 = 0x21ad_1af9_f6e4_1f35;
#[cfg(feature = "hidden-512")]
const REFERENCE_NET_HASH: u64 = 0x1e32_714d_5164_4f93;
#[cfg(feature = "hidden-512")]
const REFERENCE_F32_HASH: u64 = 0xa600_8e3d_7e68_f6f6;
#[cfg(all(feature = "hidden-640", not(feature = "hidden-512")))]
const REFERENCE_NET_HASH: u64 = 0x8c04_2413_0725_518b;
#[cfg(all(feature = "hidden-640", not(feature = "hidden-512")))]
const REFERENCE_F32_HASH: u64 = 0x2c2e_36e7_c573_e957;

const BASE_ARGS: [&str; 12] = [
    "--epochs",
    "3",
    "--batch",
    "256",
    "--threads",
    "2",
    "--validation",
    "0.05",
    "--seed",
    "3",
    "--lr",
    "0.001",
];

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

fn scratch(name: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("lemonate-trainer-{}-{}", name, std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Runs the trainer with the shared arguments plus `extra`; returns the net and float weights.
fn train(name: &str, extra: &[&str]) -> (Vec<u8>, Vec<u8>) {
    let (net, f32s, _) = train_logged(name, extra);
    (net, f32s)
}

/// Like [`train`], and the trainer's log too.
fn train_logged(name: &str, extra: &[&str]) -> (Vec<u8>, Vec<u8>, String) {
    let dir = scratch(name);
    let out = dir.join("net.nnue");
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/trainer-tiny");
    let output = Command::new(env!("CARGO_BIN_EXE_nnue-trainer"))
        .args([
            "--data",
            data.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
        ])
        .args(BASE_ARGS)
        .args(extra)
        .output()
        .expect("run nnue-trainer");
    let log = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(
        output.status.success(),
        "nnue-trainer {extra:?} failed:\n{log}"
    );
    let net = std::fs::read(&out).unwrap();
    let f32s = std::fs::read(out.with_extension("f32")).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    (net, f32s, log)
}

/// The engine loads the net and evaluates a position with it.
fn assert_engine_loads(net: &[u8], what: &str) {
    let network = Network::from_bytes(net).unwrap_or_else(|e| panic!("{what}: {e}"));
    let eval = network.evaluate(
        &Board::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").unwrap(),
    );
    assert!(
        eval.abs() < 10_000,
        "{what}: start position evaluates to {eval}"
    );
}

#[test]
fn default_run_is_identical_to_the_trainer_without_the_flags() {
    let (net, f32s) = train("default", &[]);
    assert_eq!(fnv1a(&net), REFERENCE_NET_HASH, "quantised net changed");
    assert_eq!(fnv1a(&f32s), REFERENCE_F32_HASH, "float weights changed");
    // Each flag at its off value is the default.
    for off in [
        ["--avg-last", "0"],
        ["--loss-power", "2.0"],
        ["--loss-power", "2"],
        ["--sam-rho", "0"],
        ["--arch", "v2"],
        ["--lr-schedule", "step"],
        ["--wdl", "0.25"],
    ] {
        let (n, f) = train("off", &off);
        assert_eq!(
            (fnv1a(&n), fnv1a(&f)),
            (REFERENCE_NET_HASH, REFERENCE_F32_HASH),
            "{off:?}"
        );
    }
    assert_engine_loads(&net, "default");
}

#[test]
fn each_flag_trains_and_the_engine_loads_the_net() {
    let default = (REFERENCE_NET_HASH, REFERENCE_F32_HASH);
    let runs: [(&str, &[&str]); 8] = [
        ("avg", &["--avg-last", "2"]),
        ("sam", &["--sam-rho", "0.05"]),
        ("sparse", &["--init-sparse"]),
        ("power", &["--loss-power", "2.4"]),
        ("wdl", &["--wdl", "0.4"]),
        ("cosine", &["--lr-schedule", "cosine"]),
        ("linear", &["--lr-schedule", "linear"]),
        (
            "all",
            &["--avg-last", "2", "--init-sparse", "--loss-power", "2.4"],
        ),
    ];
    let mut seen = vec![default];
    for (name, flags) in runs {
        let (net, f32s) = train(name, flags);
        assert_engine_loads(&net, name);
        let (words, rest) = f32s.as_chunks::<4>();
        assert!(rest.is_empty());
        let weights: Vec<f32> = words.iter().map(|b| f32::from_le_bytes(*b)).collect();
        assert!(
            weights.iter().all(|w| w.is_finite() && w.abs() <= 1.98),
            "{name}"
        );
        let hashes = (fnv1a(&net), fnv1a(&f32s));
        assert!(
            !seen.contains(&hashes),
            "{name} gave the same net as another run"
        );
        seen.push(hashes);
    }
}

/// The float net of a `.f32` file with inputs `arch`, evaluated from the definition: each
/// perspective's accumulator sums the rows of its features (`InputArch::feature`), then the
/// SCReLU output layer of the position's bucket, in centipawns for the side to move.
fn float_eval(w: &[f32], arch: InputArch, board: &Board) -> f32 {
    let h = HIDDEN;
    let (fb, ow) = (arch.inputs() * h, arch.inputs() * h + h);
    let ob = ow + BUCKETS * 2 * h;
    assert_eq!(w.len(), ob + BUCKETS);
    let orient = |c: Color, sq: usize| if c == Color::White { sq } else { sq ^ 56 };
    let pts = [
        PieceType::Pawn,
        PieceType::Knight,
        PieceType::Bishop,
        PieceType::Rook,
        PieceType::Queen,
        PieceType::King,
    ];
    let acc = |persp: Color| {
        let king = board
            .piece_bitboard(persp, PieceType::King)
            .first_square()
            .unwrap();
        let own_king = orient(persp, king.index());
        let mut a = w[fb..fb + h].to_vec();
        for color in [Color::White, Color::Black] {
            for (pi, &pt) in pts.iter().enumerate() {
                for sq in board.piece_bitboard(color, pt) {
                    let f = arch.feature(
                        own_king,
                        usize::from(color != persp),
                        pi,
                        orient(persp, sq.index()),
                    );
                    a.iter_mut()
                        .zip(&w[f * h..][..h])
                        .for_each(|(x, y)| *x += y);
                }
            }
        }
        a
    };
    let stm = board.side_to_move();
    let (us, them) = (acc(stm), acc(stm.opposite()));
    let b = bucket(board.all_pieces().count_pieces());
    let row = &w[ow + b * 2 * h..][..2 * h];
    let screlu = |x: f32| x.clamp(0.0, 1.0).powi(2);
    let out: f32 = us
        .iter()
        .chain(&them)
        .zip(row)
        .map(|(x, r)| screlu(*x) * r)
        .sum();
    (out + w[ob + b]) * SCALE as f32
}

/// A tiny v3 net with 4 king buckets trains, is written as a v3 file, loads in the engine, and
/// the engine's evaluation (from scratch and incrementally along a game with castling and king
/// walks across the d/e line) matches the trainer's float weights within quantisation error.
#[test]
fn smooth_lr_schedules_decay_within_the_epochs_and_end_at_zero() {
    let (_, _, step) = train_logged("lr-step", &[]);
    assert!(!step.contains("lr_end"), "the step log changed:\n{step}");
    for name in ["cosine", "linear"] {
        let (_, _, log) = train_logged(name, &["--lr-schedule", name]);
        let epochs: Vec<&str> = log.lines().filter(|l| l.starts_with("epoch")).collect();
        assert_eq!(epochs.len(), 3, "{log}");
        // the run starts at --lr and the last batch's rate is 0; each epoch ends below its start
        assert!(epochs[0].contains(" lr 0.001000 "), "{name}: {}", epochs[0]);
        assert!(
            epochs[2].ends_with(" lr_end 0.000000"),
            "{name}: {}",
            epochs[2]
        );
        for l in &epochs[..2] {
            assert!(!l.ends_with(" lr_end 0.000000"), "{name}: {l}");
        }
    }
}

#[test]
fn v3_net_trains_and_the_engine_evaluates_it_like_the_trainer() {
    let arch = InputArch::Mirrored { king_buckets: 4 };
    let (net, f32s) = train("v3", &["--arch", "v3", "--king-buckets", "4"]);
    let (header, _) = NetHeader::parse(&net).unwrap();
    assert_eq!(
        (header.version, header.inputs, header.king_buckets),
        (3, 3072, 4)
    );
    let weights: Vec<f32> = f32s
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    let network: &'static Network = Box::leak(Network::from_bytes(&net).unwrap());
    assert_eq!(network.arch(), arch);
    // The plain run's net differs: the feature set really changed.
    assert_ne!(fnv1a(&net), REFERENCE_NET_HASH);

    let mut board =
        Board::from_fen("r3k2r/ppp2ppp/2n1bn2/3pp3/3PP3/2N1BN2/PPP2PPP/R3K2R w KQkq - 0 1")
            .unwrap();
    let mut stack = NnueStack::with_net(network, 32);
    stack.reset(&board);
    let line = [
        "e1c1", "e8g8", "c1b1", "g8h8", "d4e5", "f6e4", "b1a1", "h8g8", "c3e4", "d5e4", "a1b1",
        "f8e8", "b1c1", "g8f8", "c1d2", "f8e7", "a2a3", "e7d7",
    ];
    let mut checked = 0;
    for uci in line {
        let moves = board.generate_legal_moves();
        let mv = lemonate::uci::parse_uci_move(uci, &moves)
            .unwrap_or_else(|| panic!("{uci} is not legal"));
        stack.push(mv);
        board.do_move(mv);
        let (inc, full) = (stack.evaluate(&board), network.evaluate(&board));
        assert_eq!(inc, full, "after {uci}");
        let float = float_eval(&weights, arch, &board);
        assert!(
            (float - full as f32).abs() < 10.0 + 0.1 * float.abs(),
            "after {uci}: trainer {float} engine {full}"
        );
        checked += 1;
    }
    assert_eq!(checked, line.len());
}

/// `--avg-last 1` averages one epoch: the final weights.
#[test]
fn avg_last_one_is_the_default_net() {
    let (net, f32s) = train("avg1", &["--avg-last", "1"]);
    assert_eq!(
        (fnv1a(&net), fnv1a(&f32s)),
        (REFERENCE_NET_HASH, REFERENCE_F32_HASH)
    );
}

#[test]
fn bad_flag_values_are_refused() {
    for bad in [
        &["--avg-last", "9"][..],
        &["--loss-power", "0.5"],
        &["--loss-power", "NaN"],
        &["--lr", "0"],
        &["--wdl", "2"],
        &["--lr-schedule", "exp"],
        &["--validation", "1"],
        &["--threads", "0"],
        &["--epochs", "0"],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_nnue-trainer"))
            .args(["--data", "x", "--out", "y", "--epochs", "3"])
            .args(bad)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2), "{bad:?}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("usage:"),
            "{bad:?}"
        );
    }
}

const TINY: &str = "tests/data/trainer-tiny/tiny.bin";

fn tiny_bytes() -> Vec<u8> {
    std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join(TINY)).unwrap()
}

/// Runs the trainer on `data` (a directory); returns exit code and stderr.
fn run_on(data: &Path, out: &Path, extra: &[&str]) -> (Option<i32>, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_nnue-trainer"))
        .args([
            "--data",
            data.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
        ])
        .args(["--epochs", "1", "--batch", "256", "--threads", "2"])
        .args(extra)
        .output()
        .expect("run nnue-trainer");
    (
        output.status.code(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

/// The validation set is whole games: the tiny data holds 24 games (ids 0..24), and the
/// trainer reports the games it held out.
#[test]
fn validation_set_is_whole_games() {
    let dir = scratch("split");
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/trainer-tiny");
    let (code, log) = run_on(&data, &dir.join("n.nnue"), &["--validation", "0.2"]);
    assert_eq!(code, Some(0), "{log}");
    let line = log.lines().find(|l| l.starts_with("loaded")).unwrap();
    // "loaded 1733 positions (T train, V validation from G whole game(s)) ..."
    let nums: Vec<usize> = line
        .split(|c: char| !c.is_ascii_digit())
        .filter_map(|x| x.parse().ok())
        .collect();
    let (total, train, val, games) = (nums[0], nums[1], nums[2], nums[3]);
    assert_eq!(train + val, total);
    assert!((1..24).contains(&games), "{line}");
    // The 24 games are all in the data, so the held-out games' positions are exactly `val`.
    let bytes = tiny_bytes();
    let (records, _) = bytes.as_chunks::<32>();
    let mut per_game = std::collections::HashMap::new();
    for r in records {
        let id = lemonate::nnue::data::ChessBoard::from_bytes(r).game_id();
        *per_game.entry(id).or_insert(0usize) += 1;
    }
    assert_eq!(per_game.len(), 24);
    let sizes: Vec<usize> = per_game.values().copied().collect();
    // Some combination of `games` whole games sums to `val`: at least check the bounds.
    let (lo, hi) = {
        let mut s = sizes.clone();
        s.sort_unstable();
        (
            s[..games].iter().sum::<usize>(),
            s[s.len() - games..].iter().sum::<usize>(),
        )
    };
    assert!(
        (lo..=hi).contains(&val),
        "{val} not in {lo}..={hi} for {games} games"
    );
    // A smaller fraction holds out fewer positions, and 0 holds out none.
    let (code, log) = run_on(&data, &dir.join("n.nnue"), &["--validation", "0"]);
    assert_eq!(code, Some(0), "{log}");
    assert!(
        log.contains("1733 train, 0 validation from 0 whole game(s)"),
        "{log}"
    );
    assert!(!log.contains("warning: no validation set"), "{log}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Data from before game ids (zeros in the extra bytes) is one game per file: a single file
/// trains with a warning and no validation set, several files are held out whole.
#[test]
fn data_without_game_ids_splits_by_file() {
    let dir = scratch("legacy");
    let mut bytes = tiny_bytes();
    for rec in bytes.chunks_mut(32) {
        rec[29..32].fill(0);
    }
    let one = dir.join("one");
    std::fs::create_dir_all(&one).unwrap();
    std::fs::write(one.join("a.bin"), &bytes).unwrap();
    let (code, log) = run_on(&one, &dir.join("n.nnue"), &["--validation", "0.1"]);
    assert_eq!(code, Some(0), "{log}");
    assert!(log.contains("0 validation from 0 whole game(s)"), "{log}");
    assert!(log.contains("warning: no validation set"), "{log}");

    // Ten files of 100 positions (the last holds the rest): the 20% target takes one or two.
    let many = dir.join("many");
    std::fs::create_dir_all(&many).unwrap();
    let per = (bytes.len() / 32 / 10) * 32;
    for (i, part) in bytes.chunks(per).enumerate() {
        std::fs::write(many.join(format!("{i:02}.bin")), part).unwrap();
    }
    let (code, log) = run_on(&many, &dir.join("n.nnue"), &["--validation", "0.2"]);
    assert_eq!(code, Some(0), "{log}");
    assert!(!log.contains("warning: no validation set"), "{log}");
    let line = log.lines().find(|l| l.starts_with("loaded")).unwrap();
    assert!(
        line.contains("whole game(s)") && !line.contains("0 whole"),
        "{line}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Missing, empty, truncated and corrupt data exit with a message naming the problem and file,
/// not a panic.
#[test]
fn damaged_data_is_a_clear_error() {
    let dir = scratch("damaged");
    let out = dir.join("n.nnue");
    let run = |data: &Path| run_on(data, &out, &[]);
    let check = |(code, log): (Option<i32>, String), want: &[&str]| {
        assert_eq!(code, Some(2), "{log}");
        assert!(!log.contains("panicked"), "{log}");
        for w in want {
            assert!(log.contains(w), "{w} missing from:\n{log}");
        }
    };
    check(run(&dir.join("missing")), &["data directory", "missing"]);
    let data = dir.join("data");
    std::fs::create_dir_all(&data).unwrap();
    check(run(&data), &["no .bin files"]);

    let good = tiny_bytes();
    let file = data.join("x.bin");
    std::fs::write(&file, &good[..good.len() - 5]).unwrap();
    check(run(&data), &["x.bin", "not a whole number", "truncated"]);

    let mut bad = good.clone();
    bad[32 * 3 + 26] = 9; // the result byte of record 3
    std::fs::write(&file, &bad).unwrap();
    check(run(&data), &["x.bin: record 3", "result 9"]);

    let mut bad = good.clone();
    bad[8] = 0x0f; // the first piece's code of record 0
    std::fs::write(&file, &bad).unwrap();
    check(run(&data), &["record 0", "not a piece"]);

    // --stats reads the data the same way.
    let output = Command::new(env!("CARGO_BIN_EXE_nnue-trainer"))
        .args(["--data", data.to_str().unwrap(), "--stats"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("record 0"));
    assert!(!out.exists(), "no net is written from bad data");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The `val` and `val_result` figures of the last epoch line of a trainer log, as printed.
fn last_val(log: &str) -> (String, String) {
    let line = log
        .lines()
        .rfind(|l| l.starts_with("epoch"))
        .unwrap_or_else(|| panic!("no epoch line in:\n{log}"));
    let after = |key: &str| {
        let words: Vec<&str> = line.split_whitespace().collect();
        let at = words.iter().position(|w| *w == key).unwrap();
        words[at + 1].to_string()
    };
    (after("val"), after("val_result"))
}

/// The hex after "sha256 " in the trainer's validation-file line.
fn logged_sha(log: &str) -> String {
    let line = log
        .lines()
        .find(|l| l.starts_with("validation file"))
        .unwrap_or_else(|| panic!("no validation file line in:\n{log}"));
    line.rsplit("sha256 ").next().unwrap().to_string()
}

/// `--val FILE` validates on that file instead of a split: nothing is held out of the training
/// data, the file's sha256 is logged, both losses are reported, and the same net (same seed and
/// data) gets the same two figures on a second run.
#[test]
fn val_file_is_a_fixed_held_out_set_with_a_reproducible_loss() {
    let dir = scratch("valfile");
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/trainer-tiny");
    // The first 200 positions of the tiny data stand in for a file made elsewhere.
    let val = dir.join("val.bin");
    std::fs::write(&val, &tiny_bytes()[..200 * 32]).unwrap();
    let args = ["--val", val.to_str().unwrap(), "--seed", "3"];

    let (code, log) = run_on(&data, &dir.join("a.nnue"), &args);
    assert_eq!(code, Some(0), "{log}");
    assert!(
        log.contains("loaded 1733 positions (1733 train, 200 validation from the --val file)"),
        "{log}"
    );
    assert_eq!(
        logged_sha(&log),
        "bb10f77febcb4a1da8d5a67a4e55843186cbd3aa247b263048ee13dc6ae42dc2"
    );
    assert!(
        log.contains("200 of 1733 training positions are also a board of the --val file"),
        "{log}"
    );
    let (blend, result) = last_val(&log);
    assert!(
        blend.parse::<f64>().unwrap() > 0.0 && result.parse::<f64>().unwrap() > 0.0,
        "{blend} {result}"
    );
    assert_ne!(blend, result, "the two targets differ, so do the losses");

    // Same net on a second run: the same bytes and the same two validation losses.
    let (code, log2) = run_on(&data, &dir.join("b.nnue"), &args);
    assert_eq!(code, Some(0), "{log2}");
    assert_eq!(last_val(&log2), (blend, result));
    assert_eq!(logged_sha(&log2), logged_sha(&log));
    assert_eq!(
        std::fs::read(dir.join("a.nnue")).unwrap(),
        std::fs::read(dir.join("b.nnue")).unwrap()
    );

    // A different file has a different sha and (here) a different loss.
    let other = dir.join("other.bin");
    std::fs::write(&other, &tiny_bytes()[400 * 32..600 * 32]).unwrap();
    let (code, log3) = run_on(
        &data,
        &dir.join("c.nnue"),
        &["--val", other.to_str().unwrap(), "--seed", "3"],
    );
    assert_eq!(code, Some(0), "{log3}");
    assert_ne!(logged_sha(&log3), logged_sha(&log));
    assert_ne!(last_val(&log3).0, last_val(&log).0);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The validation file is built by the documented command: `datagen --seed 9999`. Its games are
/// not the training data's, and the trainer takes it.
#[test]
// datagen plays with the embedded net, which a `hidden-512` or `hidden-640` build cannot load.
#[cfg_attr(
    any(
        feature = "hidden-512",
        feature = "hidden-640",
        feature = "hidden-1024"
    ),
    ignore = "needs the shipped 768-wide net"
)]
fn val_file_from_a_datagen_seed_is_accepted() {
    let dir = scratch("valdatagen");
    let games = dir.join("games");
    let output = Command::new(env!("CARGO_BIN_EXE_datagen"))
        .args([
            "--games",
            "4",
            "--nodes",
            "400",
            "--seed",
            "9999",
            "--threads",
            "1",
        ])
        .args(["--out", games.to_str().unwrap()])
        .output()
        .expect("run datagen");
    assert!(output.status.success());
    let mut bytes = Vec::new();
    let mut chunks: Vec<_> = std::fs::read_dir(&games)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "bin"))
        .collect();
    chunks.sort();
    for c in chunks {
        bytes.extend(std::fs::read(c).unwrap());
    }
    let val = dir.join("val.bin");
    std::fs::write(&val, &bytes).unwrap();
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/trainer-tiny");
    let (code, log) = run_on(
        &data,
        &dir.join("n.nnue"),
        &["--val", val.to_str().unwrap()],
    );
    assert_eq!(code, Some(0), "{log}");
    let n = bytes.len() / 32;
    assert!(
        log.contains(&format!("(1733 train, {n} validation from the --val file)")),
        "{log}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A val file that is missing, truncated, empty, corrupt, one of the training files, or given
/// together with `--validation` is refused with a message naming the problem.
#[test]
fn bad_val_files_are_refused() {
    let dir = scratch("badval");
    let data = dir.join("data");
    std::fs::create_dir_all(&data).unwrap();
    std::fs::write(data.join("x.bin"), tiny_bytes()).unwrap();
    let out = dir.join("n.nnue");
    let run = |val: &Path, extra: &[&str]| {
        let mut args = vec!["--val", val.to_str().unwrap()];
        args.extend_from_slice(extra);
        run_on(&data, &out, &args)
    };
    let check = |(code, log): (Option<i32>, String), want: &str| {
        assert_eq!(code, Some(2), "{log}");
        assert!(!log.contains("panicked"), "{log}");
        assert!(log.contains(want), "{want:?} missing from:\n{log}");
    };
    check(run(&dir.join("nope.bin"), &[]), "--val");
    check(run(&dir.join("nope.bin"), &[]), "nope.bin");
    let good = tiny_bytes();
    let v = dir.join("v.bin");
    std::fs::write(&v, &good[..good.len() - 5]).unwrap();
    check(run(&v, &[]), "not a whole number");
    std::fs::write(&v, b"").unwrap();
    check(run(&v, &[]), "holds no positions");
    let mut bad = good.clone();
    bad[26] = 9;
    std::fs::write(&v, &bad).unwrap();
    check(run(&v, &[]), "v.bin: record 0");
    check(
        run(&data.join("x.bin"), &[]),
        "is one of the training files",
    );
    std::fs::write(&v, &good[..320]).unwrap();
    check(
        run(&v, &["--validation", "0.1"]),
        "cannot be combined with --validation",
    );
    assert!(!out.exists(), "no net is written");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `--dedupe` keeps the first copy of each board and says how many it dropped; without it the
/// run is the default one. The tiny data has 1733 positions of 1677 distinct boards.
#[test]
fn dedupe_drops_repeated_boards_and_is_off_by_default() {
    let dir = scratch("dedupe");
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/trainer-tiny");
    let bytes = tiny_bytes();
    let boards: std::collections::HashSet<&[u8]> = bytes.chunks(32).map(|r| &r[..24]).collect();
    assert_eq!((bytes.len() / 32, boards.len()), (1733, 1677));

    let (code, log) = run_on(&data, &dir.join("a.nnue"), &["--validation", "0"]);
    assert_eq!(code, Some(0), "{log}");
    assert!(!log.contains("dedupe:"), "{log}");
    assert!(log.contains("1733 train, 0 validation"), "{log}");

    let (code, log) = run_on(
        &data,
        &dir.join("b.nnue"),
        &["--validation", "0", "--dedupe"],
    );
    assert_eq!(code, Some(0), "{log}");
    assert!(
        log.contains("dedupe: removed 56 of 1733 positions (3.23%) that repeat an earlier board"),
        "{log}"
    );
    assert!(log.contains("1677 train, 0 validation"), "{log}");

    // --stats reports the deduplicated counts too.
    let output = Command::new(env!("CARGO_BIN_EXE_nnue-trainer"))
        .args(["--data", data.to_str().unwrap(), "--stats", "--dedupe"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&output.stderr).contains("dedupe: removed 56 of 1733"));

    // With a val file, its boards are dropped from the training data as well: the first 200
    // positions hold 200 or fewer distinct boards, all of which leave the 1677.
    let val = dir.join("val.bin");
    std::fs::write(&val, &bytes[..200 * 32]).unwrap();
    let held: std::collections::HashSet<&[u8]> =
        bytes[..200 * 32].chunks(32).map(|r| &r[..24]).collect();
    let (code, log) = run_on(
        &data,
        &dir.join("c.nnue"),
        &["--val", val.to_str().unwrap(), "--dedupe"],
    );
    assert_eq!(code, Some(0), "{log}");
    let want = format!(
        "{} train, 200 validation from the --val file",
        1677 - held.len()
    );
    assert!(log.contains(&want), "{want:?} missing from:\n{log}");
    std::fs::remove_dir_all(&dir).unwrap();
}

// ---- --stream ----

/// The streaming options the tests use: 1733 positions through a buffer of 600 in chunks of 100.
const STREAM: [&str; 5] = [
    "--stream",
    "--shuffle-buffer",
    "600",
    "--stream-chunk",
    "100",
];

/// The part of the log line "loaded N positions (T train, V validation from G whole game(s))"
/// that does not depend on the time or the mode.
fn loaded_counts(log: &str) -> String {
    let line = log
        .lines()
        .find(|l| l.starts_with("loaded"))
        .unwrap_or_else(|| panic!("no loaded line in:\n{log}"));
    line.split(" in ").next().unwrap().to_string()
}

/// The two numbers of "at most N of M positions at once" in a streaming log.
fn buffer_use(log: &str) -> (usize, usize) {
    let line = log
        .lines()
        .find(|l| l.starts_with("streamed"))
        .unwrap_or_else(|| panic!("no streamed line in:\n{log}"));
    let words: Vec<&str> = line.split_whitespace().collect();
    let at = words.iter().position(|w| *w == "most").unwrap();
    (
        words[at + 1].parse().unwrap(),
        words[at + 3].parse().unwrap(),
    )
}

/// `--stream` trains a net the engine loads, repeats bit for bit for a seed and a thread count,
/// follows the seed, and holds out the same games as the in-memory run.
#[test]
fn stream_mode_trains_a_net_deterministically() {
    let (net, f32s, log) = train_logged("stream", &STREAM);
    assert_engine_loads(&net, "stream");
    let (words, rest) = f32s.as_chunks::<4>();
    assert!(rest.is_empty());
    assert!(
        words
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .all(|w| w.is_finite() && w.abs() <= 1.98)
    );
    // Epochs ran, and the buffer held at most what it was given, in several buffers.
    assert_eq!(
        log.lines().filter(|l| l.starts_with("epoch")).count(),
        3,
        "{log}"
    );
    assert!(
        log.contains("streaming: shuffle buffer 600 positions"),
        "{log}"
    );
    let (peak, capacity) = buffer_use(&log);
    assert_eq!(capacity, 600);
    assert!((500..=600).contains(&peak), "peak {peak}");
    assert!(log.contains("streamed 3 buffers per epoch"), "{log}");

    // The same seed and threads: the same bytes. Another seed, another net. Not the in-memory
    // net either (the order differs), and the default run is untouched.
    let hashes = |n: &[u8], f: &[u8]| (fnv1a(n), fnv1a(f));
    let again = train_logged("stream-again", &STREAM);
    assert_eq!(hashes(&net, &f32s), hashes(&again.0, &again.1));
    let seeded = train_logged("stream-seed", &[&STREAM[..], &["--seed", "4"]].concat());
    assert_ne!(hashes(&net, &f32s), hashes(&seeded.0, &seeded.1));
    assert_ne!(
        hashes(&net, &f32s),
        (REFERENCE_NET_HASH, REFERENCE_F32_HASH)
    );
    // The thread count is part of the contract: three threads repeat too.
    let three = [&STREAM[..], &["--threads", "3"]].concat();
    let (n3, f3, _) = train_logged("stream-3a", &three);
    let (n3b, f3b, _) = train_logged("stream-3b", &three);
    assert_eq!(hashes(&n3, &f3), hashes(&n3b, &f3b));

    // The held-out games are the in-memory run's: the same counts of positions and games.
    let (_, _, ram_log) = train_logged("stream-ram", &[]);
    assert_eq!(loaded_counts(&log), loaded_counts(&ram_log));
    assert!(loaded_counts(&log).contains("1733 positions"), "{log}");
    assert!(!loaded_counts(&log).contains(" 0 validation"), "{log}");
    // ... and with --limit too, and without a validation set.
    for extra in [&["--limit", "900"][..], &["--validation", "0"]] {
        let (_, _, s) = train_logged("stream-lim", &[&STREAM[..], extra].concat());
        let (_, _, r) = train_logged("stream-lim-ram", extra);
        assert_eq!(loaded_counts(&s), loaded_counts(&r), "{extra:?}");
    }
}

/// `--arch v3 --king-buckets 4` works with `--stream`: the net is a v3 file with 4 king buckets that
/// the engine loads, the run repeats bit for bit, and it is not the plain streamed net.
#[test]
fn v3_trains_in_stream_mode() {
    let v3 = [&STREAM[..], &["--arch", "v3", "--king-buckets", "4"]].concat();
    let (net, f32s, log) = train_logged("stream-v3", &v3);
    let (header, _) = NetHeader::parse(&net).unwrap();
    assert_eq!(
        (header.version, header.inputs, header.king_buckets),
        (3, 3072, 4),
        "{log}"
    );
    let network: &'static Network = Box::leak(Network::from_bytes(&net).unwrap());
    assert_eq!(network.arch(), InputArch::Mirrored { king_buckets: 4 });
    assert!(
        log.contains("inputs v3: mirrored to the king's side, 4 king bucket(s)"),
        "{log}"
    );
    assert!(log.contains("streamed 3 buffers per epoch"), "{log}");
    assert_eq!(
        log.lines().filter(|l| l.starts_with("epoch")).count(),
        3,
        "{log}"
    );
    assert!(
        f32s.as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .all(|w| w.is_finite())
    );

    // The same seed and threads: the same bytes; and not the plain streamed net.
    let (again, again_f32s, _) = train_logged("stream-v3-again", &v3);
    assert_eq!(
        (fnv1a(&net), fnv1a(&f32s)),
        (fnv1a(&again), fnv1a(&again_f32s))
    );
    let (plain, _, _) = train_logged("stream-plain", &STREAM);
    assert_ne!(fnv1a(&net), fnv1a(&plain));
}

/// A buffer bigger than the data is one buffer per epoch: a full shuffle, like in memory.
#[test]
fn stream_buffer_larger_than_the_data_is_one_block() {
    let (net, _, log) = train_logged("stream-big", &["--stream"]);
    assert_engine_loads(&net, "stream-big");
    assert!(log.contains("streamed 1 buffers per epoch"), "{log}");
    let (peak, capacity) = buffer_use(&log);
    assert_eq!(capacity, 50_000_000);
    assert!(loaded_counts(&log).contains("1733 positions"), "{log}");
    assert!(peak <= 1733 && peak > 1500, "peak {peak}");
}

/// `--stream` refuses the options it cannot honour, and the options that need it, with the
/// reason, before reading any data.
#[test]
fn stream_flags_are_refused_with_the_reason() {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/trainer-tiny");
    for (flags, want) in [
        (
            &["--stream", "--dedupe"][..],
            "--dedupe cannot be combined with --stream: finding repeated boards needs every board in memory",
        ),
        (
            &["--shuffle-buffer", "100"],
            "--shuffle-buffer only applies with --stream",
        ),
        (
            &["--stream-chunk", "100"],
            "--stream-chunk only applies with --stream",
        ),
        (
            &["--stream", "--shuffle-buffer", "10", "--stream-chunk", "11"],
            "--shuffle-buffer 10 must be at least --stream-chunk 11",
        ),
        (
            &["--stream", "--stream-chunk", "0"],
            "--stream-chunk must be at least 1",
        ),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_nnue-trainer"))
            .args([
                "--data",
                data.to_str().unwrap(),
                "--out",
                "/nonexistent/net",
            ])
            .args(flags)
            .output()
            .unwrap();
        let log = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(2), "{flags:?}: {log}");
        assert!(
            log.contains(want),
            "{flags:?}: {want:?} missing from:\n{log}"
        );
        assert!(log.contains("usage:"), "{flags:?}");
    }
}

/// Damaged data is the same clear error with `--stream`, found by the scan before training.
#[test]
fn stream_reports_damaged_data_like_the_in_memory_mode() {
    let dir = scratch("stream-damaged");
    let out = dir.join("n.nnue");
    let run = |data: &Path| run_on(data, &out, &STREAM);
    let check = |(code, log): (Option<i32>, String), want: &[&str]| {
        assert_eq!(code, Some(2), "{log}");
        assert!(!log.contains("panicked"), "{log}");
        assert!(!log.contains("epoch"), "{log}");
        for w in want {
            assert!(log.contains(w), "{w} missing from:\n{log}");
        }
    };
    check(run(&dir.join("missing")), &["data directory", "missing"]);
    let data = dir.join("data");
    std::fs::create_dir_all(&data).unwrap();
    check(run(&data), &["no .bin files"]);

    let good = tiny_bytes();
    let file = data.join("x.bin");
    std::fs::write(&file, &good[..good.len() - 5]).unwrap();
    check(run(&data), &["x.bin", "not a whole number", "truncated"]);
    std::fs::write(&file, []).unwrap();
    check(run(&data), &["the data holds no positions"]);

    let mut bad = good.clone();
    bad[32 * 3 + 26] = 9; // the result byte of record 3
    std::fs::write(&file, &bad).unwrap();
    check(run(&data), &["x.bin: record 3", "result 9"]);
    let mut bad = good.clone();
    bad[8] = 0x0f; // the first piece's code of record 0
    std::fs::write(&file, &bad).unwrap();
    check(run(&data), &["record 0", "not a piece"]);

    // --stats reads (and so checks) the data the same way.
    let output = Command::new(env!("CARGO_BIN_EXE_nnue-trainer"))
        .args(["--stream", "--data", data.to_str().unwrap(), "--stats"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("record 0"));
    assert!(!out.exists(), "no net is written from bad data");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `--stream --stats` prints the in-memory run's bucket table without loading the data.
#[test]
fn stream_stats_match_the_in_memory_stats() {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/trainer-tiny");
    let stats = |extra: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_nnue-trainer"))
            .args(["--data", data.to_str().unwrap(), "--stats"])
            .args(extra)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(0));
        String::from_utf8_lossy(&output.stderr).into_owned()
    };
    let ram = stats(&[]);
    assert!(ram.contains("positions per output bucket"), "{ram}");
    assert_eq!(stats(&["--stream"]), ram);
    let ram = stats(&["--limit", "500"]);
    assert_eq!(stats(&["--stream", "--limit", "500"]), ram);
    assert_ne!(ram, stats(&[]));
}

/// `--stream --val FILE` validates on the file as the in-memory mode does (same sha256, same
/// board overlap count), refuses a file that is one of the training files, and does not offer
/// `--dedupe`.
#[test]
fn stream_with_a_val_file_matches_the_in_memory_run() {
    let dir = scratch("stream-valfile");
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/trainer-tiny");
    let val = dir.join("val.bin");
    std::fs::write(&val, &tiny_bytes()[..200 * 32]).unwrap();
    let args = ["--val", val.to_str().unwrap(), "--seed", "3"];

    let (code, ram) = run_on(&data, &dir.join("a.nnue"), &args);
    assert_eq!(code, Some(0), "{ram}");
    let (code, log) = run_on(&data, &dir.join("b.nnue"), &[&args[..], &STREAM].concat());
    assert_eq!(code, Some(0), "{log}");
    assert_eq!(logged_sha(&log), logged_sha(&ram));
    assert!(
        log.contains("loaded 1733 positions (1733 train, 200 validation from the --val file)"),
        "{log}"
    );
    assert!(
        log.contains("200 of 1733 training positions are also a board of the --val file"),
        "{log}"
    );
    let (blend, result) = last_val(&log);
    assert!(
        blend.parse::<f64>().unwrap() > 0.0 && result.parse::<f64>().unwrap() > 0.0,
        "{blend} {result}"
    );
    // Repeats for a second run.
    let (code, again) = run_on(&data, &dir.join("c.nnue"), &[&args[..], &STREAM].concat());
    assert_eq!(code, Some(0), "{again}");
    assert_eq!(last_val(&again), (blend, result));
    assert_eq!(
        std::fs::read(dir.join("b.nnue")).unwrap(),
        std::fs::read(dir.join("c.nnue")).unwrap()
    );

    // The val file may not be a training file.
    let one = dir.join("one");
    std::fs::create_dir_all(&one).unwrap();
    std::fs::write(one.join("a.bin"), tiny_bytes()).unwrap();
    let (code, log) = run_on(
        &one,
        &dir.join("d.nnue"),
        &["--val", one.join("a.bin").to_str().unwrap(), "--stream"],
    );
    assert_eq!(code, Some(2), "{log}");
    assert!(log.contains("is one of the training files"), "{log}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `--export-shards` writes every training position of the run once, over parts as in one go, and the
/// validation set and starting weights of the run itself.
#[test]
fn exported_shards_are_the_runs_data() {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/trainer-tiny");
    let export = |name: &str, extra: &[&str]| {
        let dir = scratch(name);
        let output = Command::new(env!("CARGO_BIN_EXE_nnue-trainer"))
            .args(["--data", data.to_str().unwrap(), "--stream"])
            .args(["--validation", "0.05", "--seed", "3"])
            .args(["--export-shards", dir.to_str().unwrap(), "--shards", "3"])
            .args(extra)
            .output()
            .expect("run nnue-trainer");
        let log = String::from_utf8_lossy(&output.stderr).into_owned();
        assert!(output.status.success(), "{log}");
        (dir, String::from_utf8(output.stdout).unwrap())
    };
    let records = |bytes: &[u8]| -> Vec<Vec<u8>> { bytes.chunks(32).map(<[u8]>::to_vec).collect() };
    let (whole, _) = export("export-whole", &[]);
    let (part, printed) = export("export-part", &["--shard-range", "1..3"]);
    assert!(!part.join("shard-000.bin").exists());
    assert_eq!(printed.lines().count(), 3, "{printed}");

    let mut got = records(&std::fs::read(whole.join("val.bin")).unwrap());
    let n_val = got.len();
    assert!(n_val > 0);
    for i in 0..3 {
        let name = format!("shard-{i:03}.bin");
        let shard = std::fs::read(whole.join(&name)).unwrap();
        assert!(shard.len() > 32 * 300, "{name}: {} bytes", shard.len());
        if i > 0 {
            assert_eq!(std::fs::read(part.join(&name)).unwrap(), shard, "{name}");
        }
        got.extend(records(&shard));
    }
    let mut want = Vec::new();
    for f in std::fs::read_dir(&data).unwrap() {
        let f = f.unwrap().path();
        if f.extension().is_some_and(|x| x == "bin") {
            want.extend(records(&std::fs::read(f).unwrap()));
        }
    }
    got.sort();
    want.sort();
    assert_eq!(got, want);

    // The weights a run with this data and seed starts from: one epoch at a rate too small to move them.
    let (_, trained) = train("export-init", &["--epochs", "1", "--lr", "1e-30"]);
    let floats = |bytes: &[u8]| -> Vec<f32> {
        let (words, rest) = bytes.as_chunks::<4>();
        assert!(rest.is_empty());
        words.iter().map(|w| f32::from_le_bytes(*w)).collect()
    };
    let (init, trained) = (
        floats(&std::fs::read(whole.join("init.f32")).unwrap()),
        floats(&trained),
    );
    assert_eq!(init.len(), trained.len());
    let moved = init.iter().zip(&trained).map(|(a, b)| (a - b).abs());
    assert!(moved.fold(0.0, f32::max) < 1e-20);
    std::fs::remove_dir_all(whole).unwrap();
    std::fs::remove_dir_all(part).unwrap();
}
