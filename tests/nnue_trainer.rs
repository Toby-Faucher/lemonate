//! The trainer's recipe flags (`--avg-last`, `--init-sparse`, `--loss-power`) run end to end and
//! produce nets the engine loads, and a run without them is bit-identical to the trainer before
//! they existed.
//!
//! The data is 2002 positions from `datagen --games 24 --nodes 400 --seed 5`, kept in
//! `tests/data/trainer-tiny/`.

use lemonate::Board;
use lemonate::nnue::Network;
use std::path::{Path, PathBuf};
use std::process::Command;

/// FNV-1a 64 of the files that `nnue-trainer` at the head of the output-buckets PR (643c81e,
/// before these flags) wrote for [`BASE_ARGS`]: the quantised net and the float weights.
const REFERENCE_NET_HASH: u64 = 0x2acf_6745_ebdb_7d4b;
const REFERENCE_F32_HASH: u64 = 0x8af4_3474_7170_246a;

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
    let runs: [(&str, &[&str]); 4] = [
        ("avg", &["--avg-last", "2"]),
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
