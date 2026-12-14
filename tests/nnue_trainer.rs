//! The trainer's recipe flags (`--avg-last`, `--init-sparse`, `--loss-power`) run end to end and
//! produce nets the engine loads, and a run without them is bit-identical to the trainer before
//! they existed.
//!
//! The data is 1733 positions of 24 games from `datagen --games 24 --nodes 400 --seed 5` (with
//! game ids, as `datagen` writes them), kept in `tests/data/trainer-tiny/`.

use lemonate::Board;
use lemonate::nnue::Network;
use std::path::{Path, PathBuf};
use std::process::Command;

/// FNV-1a 64 of the files that the trainer writes for [`BASE_ARGS`] with no recipe flags: the
/// quantised net and the float weights. They were regenerated when the validation set became
/// whole games (the old split took random positions), the one change that alters a default run;
/// from then on they pin the default run against the recipe flags.
const REFERENCE_NET_HASH: u64 = 0x4b21_7042_aadc_288d;
const REFERENCE_F32_HASH: u64 = 0x924e_c095_6a07_7f0b;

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
    let log = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "nnue-trainer {extra:?} failed:\n{log}"
    );
    let net = std::fs::read(&out).unwrap();
    let f32s = std::fs::read(out.with_extension("f32")).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    (net, f32s)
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
    let runs: [(&str, &[&str]); 5] = [
        ("avg", &["--avg-last", "2"]),
        ("sam", &["--sam-rho", "0.05"]),
        ("sparse", &["--init-sparse"]),
        ("power", &["--loss-power", "2.4"]),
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
