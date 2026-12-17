//! `import-binpack` end to end on the slice of real data in `tests/data/binpack-slice`: the shards
//! hold exactly the records an independent reading of the slice (the board's own FEN parser,
//! `ChessBoard::from_board`, the board's check and material tests) gives, whatever the options.

use lemonate::Board;
use lemonate::nnue::binpack::{MATE_BOUND, MoveKind, Reader, VALUE_NONE};
use lemonate::nnue::data::{ChessBoard, RECORD_SIZE, RESULT_NONE};
use std::collections::HashSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const SLICE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/data/binpack-slice/slice.binpack"
);
const SLICE_BYTES: &[u8] = include_bytes!("data/binpack-slice/slice.binpack");

fn scratch(name: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("lemonate-binpack-{}-{}", name, std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Runs the importer, with `stdin` as its input when given; (success, stdout, stderr).
fn import(args: &[&str], stdin: Option<&[u8]>) -> (bool, String, String) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_import-binpack"))
        .args(args)
        .stdin(if stdin.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("run import-binpack");
    if let Some(data) = stdin {
        // The importer may refuse before it reads a byte (a bad option, a scale it cannot fit
        // on a pipe) and then the write ends in a broken pipe: that is its answer, which every
        // caller checks through the exit status and the log. Any other write error is a real one.
        if let Err(e) = child.stdin.take().unwrap().write_all(data) {
            assert_eq!(
                e.kind(),
                std::io::ErrorKind::BrokenPipe,
                "writing the input: {e}"
            );
        }
    }
    let o = child.wait_with_output().unwrap();
    (
        o.status.success(),
        String::from_utf8_lossy(&o.stdout).into_owned(),
        String::from_utf8_lossy(&o.stderr).into_owned(),
    )
}

fn convert(out: &Path, extra: &[&str]) -> (String, String) {
    let o = out.to_str().unwrap();
    let mut args = vec!["--out", o];
    args.extend_from_slice(extra);
    args.push(SLICE);
    let (ok, _, log) = import(&args, None);
    assert!(ok, "import failed:\n{log}");
    (
        std::fs::read_to_string(out.join("manifest.txt")).unwrap(),
        log,
    )
}

/// The records of shard files, in shard order: (shard, record).
fn read_shards(dir: &Path) -> Vec<(usize, ChessBoard)> {
    let mut out = Vec::new();
    for s in 0.. {
        let Ok(bytes) = std::fs::read(dir.join(format!("shard-{s:04}.bin"))) else {
            break;
        };
        assert_eq!(bytes.len() % RECORD_SIZE, 0);
        for rec in bytes.as_chunks::<RECORD_SIZE>().0 {
            out.push((s, ChessBoard::from_bytes(rec)));
        }
    }
    out
}

/// What the slice should become with `scale` and the default filters, from the board's side: the 29
/// bytes of each record (everything but the game id).
fn expected(scale: f64, score_only: bool) -> Vec<[u8; 29]> {
    let mut out = Vec::new();
    let mut r = Reader::new(SLICE_BYTES);
    while let Some(e) = r.next_entry().unwrap() {
        if e.score == VALUE_NONE || i32::from(e.score).abs() >= i32::from(MATE_BOUND) {
            continue;
        }
        let board = Board::from_fen(&e.pos.to_fen()).unwrap();
        let captures = match e.mv.kind {
            MoveKind::Promotion | MoveKind::EnPassant => true,
            MoveKind::Castle => false,
            MoveKind::Normal => board
                .piece_at(lemonate::Square::from_index(usize::from(e.mv.to)))
                .is_some(),
        };
        if board.is_in_check() || board.is_insufficient_material() || captures {
            continue;
        }
        let score = (f64::from(e.score) * scale).round().clamp(-4000.0, 4000.0) as i16;
        let result = if score_only {
            RESULT_NONE
        } else {
            (e.result + 1) as u8
        };
        let rec = ChessBoard::from_board(&board, score, result);
        out.push(rec.to_bytes()[..29].try_into().unwrap());
    }
    out
}

fn bytes29(records: &[(usize, ChessBoard)]) -> Vec<[u8; 29]> {
    let mut v: Vec<[u8; 29]> = records
        .iter()
        .map(|(_, r)| r.to_bytes()[..29].try_into().unwrap())
        .collect();
    v.sort_unstable();
    v
}

fn count(manifest: &str, what: &str) -> u64 {
    let line = manifest
        .lines()
        .find(|l| l.starts_with(&format!("# {what}: ")))
        .unwrap_or_else(|| panic!("no `{what}` in\n{manifest}"));
    line.rsplit(": ").next().unwrap().parse().unwrap()
}

#[test]
fn the_shards_hold_the_records_of_an_independent_reading_of_the_slice() {
    let dir = scratch("all");
    let (manifest, log) = convert(&dir, &["--shards", "4", "--cp-scale", "1.25"]);
    assert!(
        log.contains(&manifest),
        "the log ends with the manifest:\n{log}"
    );
    let got = read_shards(&dir);
    let mut want = expected(1.25, false);
    want.sort_unstable();
    assert_eq!(want.len(), 2473, "the slice's kept positions");
    assert_eq!(bytes29(&got), want);
    // Counts: what was read, what was written, why the rest was not.
    assert_eq!(count(&manifest, "entries read"), 3125);
    assert_eq!(count(&manifest, "positions written"), 2473);
    assert_eq!(count(&manifest, "skipped, no score (VALUE_NONE)"), 399);
    assert_eq!(count(&manifest, "skipped, side to move in check"), 204);
    assert_eq!(
        count(&manifest, "skipped, best move a capture or promotion"),
        49
    );
    assert!(
        manifest.contains("# results written (loss draw win none): 1141 61 1271 0\n"),
        "{manifest}"
    );
    // Every record is valid, sits in the shard its board hashes to and carries its pseudo-game.
    let mut seen = [0u64; 4];
    for (s, rec) in &got {
        rec.validate().unwrap();
        assert_eq!(rec.board_key() % 4, *s as u64);
        assert_eq!(u64::from(rec.game_id()), seen[*s] / 128);
        seen[*s] += 1;
    }
    for (s, n) in seen.iter().enumerate() {
        assert!(
            manifest.contains(&format!("shard-{s:04}.bin {n}\n")),
            "{manifest}"
        );
    }
}

#[test]
fn score_only_records_have_no_result() {
    let dir = scratch("score-only");
    convert(
        &dir,
        &["--shards", "2", "--cp-scale", "0.5", "--score-only"],
    );
    let got = read_shards(&dir);
    assert!(got.iter().all(|(_, r)| r.result == RESULT_NONE));
    let mut want = expected(0.5, true);
    want.sort_unstable();
    assert_eq!(bytes29(&got), want);
}

#[test]
fn a_sample_is_repeatable_follows_the_seed_and_is_a_share_of_the_whole() {
    let (a, b, c) = (scratch("s1"), scratch("s2"), scratch("s3"));
    let args = |seed: &'static str| {
        [
            "--shards",
            "2",
            "--cp-scale",
            "1",
            "--sample-rate",
            "0.5",
            "--seed",
            seed,
        ]
    };
    let (ma, _) = convert(&a, &args("7"));
    convert(&b, &args("7"));
    convert(&c, &args("8"));
    for s in 0..2 {
        let name = format!("shard-{s:04}.bin");
        assert_eq!(
            std::fs::read(a.join(&name)).unwrap(),
            std::fs::read(b.join(&name)).unwrap()
        );
    }
    assert_ne!(
        bytes29(&read_shards(&a)),
        bytes29(&read_shards(&c)),
        "another seed, another sample"
    );
    let (sampled, read) = (
        count(&ma, "entries in the sample"),
        count(&ma, "entries read"),
    );
    assert_eq!(read, 3125);
    assert!(
        (1400..1700).contains(&sampled),
        "half of 3125 entries, got {sampled}"
    );
    // Everything in the sample is in the whole slice's conversion.
    let whole: HashSet<[u8; 29]> = expected(1.0, false).into_iter().collect();
    assert!(bytes29(&read_shards(&a)).iter().all(|r| whole.contains(r)));
}

#[test]
fn a_limit_stops_the_run_and_says_how_far_it_read() {
    let dir = scratch("limit");
    let (manifest, _) = convert(&dir, &["--shards", "2", "--cp-scale", "1", "--limit", "10"]);
    assert_eq!(read_shards(&dir).len(), 10);
    assert_eq!(count(&manifest, "positions written"), 10);
    let line = manifest
        .lines()
        .find(|l| l.starts_with("# input read: "))
        .unwrap();
    assert!(
        line.ends_with(": stopped at --limit, so the sample covers only that part of the input"),
        "{line}"
    );
}

#[test]
fn dedupe_drops_repeated_boards() {
    let dir = scratch("dedupe");
    let (manifest, _) = convert(&dir, &["--shards", "2", "--cp-scale", "1", "--dedupe"]);
    let got = read_shards(&dir);
    let keys: HashSet<u64> = got.iter().map(|(_, r)| r.board_key()).collect();
    assert_eq!(keys.len(), got.len(), "no board twice");
    let all: HashSet<u64> = expected(1.0, false)
        .iter()
        .map(|b| {
            let mut rec = [0u8; RECORD_SIZE];
            rec[..29].copy_from_slice(b);
            ChessBoard::from_bytes(&rec).board_key()
        })
        .collect();
    assert_eq!(got.len(), all.len());
    assert_eq!(
        count(&manifest, "skipped, board already written"),
        2473 - all.len() as u64
    );
}

#[test]
fn the_scale_is_fitted_and_used_when_none_is_given() {
    let (ok, out, log) = import(&["--fit-scale", SLICE], None);
    assert!(ok, "{log}");
    let k: f64 = out
        .lines()
        .next()
        .unwrap()
        .strip_prefix("K ")
        .unwrap()
        .parse()
        .unwrap();
    let scale: f64 = out
        .lines()
        .nth(1)
        .unwrap()
        .strip_prefix("cp_scale ")
        .unwrap()
        .parse()
        .unwrap();
    assert!((100.0..400.0).contains(&k), "K {k}");
    assert!(
        (scale - 255.0 / k).abs() < 1e-4,
        "cp_scale {scale} for K {k}"
    );
    let dir = scratch("auto");
    let (manifest, _) = convert(&dir, &["--shards", "2"]);
    assert!(manifest.contains("# fit: K "), "{manifest}");
    // The manifest records the factor it used in full; the records are those at that factor.
    let used: f64 = manifest
        .split("cp_scale ")
        .nth(1)
        .unwrap()
        .split(' ')
        .next()
        .unwrap()
        .parse()
        .unwrap();
    assert!((used - scale).abs() < 1e-4, "{used} vs {scale}");
    let mut want = expected(used, false);
    want.sort_unstable();
    assert_eq!(bytes29(&read_shards(&dir)), want);
}

#[test]
fn too_little_data_to_fit_the_scale_is_refused() {
    // The first chain of the slice: 64 positions.
    let mut head = b"BINP".to_vec();
    head.extend_from_slice(&152u32.to_le_bytes());
    head.extend_from_slice(&SLICE_BYTES[8..160]);
    let dir = scratch("tiny");
    let file = dir.join("tiny.binpack");
    std::fs::write(&file, &head).unwrap();
    let out = dir.join("out");
    let (ok, _, log) = import(
        &["--out", out.to_str().unwrap(), file.to_str().unwrap()],
        None,
    );
    assert!(!ok);
    assert_eq!(
        log.lines().last().unwrap(),
        "error: only 57 positions in 1 blocks: too few to fit the score scale (need 1000); pass --cp-scale"
    );
    assert!(!out.exists(), "nothing is written when the run is refused");
    // With a scale given it converts.
    let (ok, _, log) = import(
        &[
            "--out",
            out.to_str().unwrap(),
            "--cp-scale",
            "1",
            file.to_str().unwrap(),
        ],
        None,
    );
    assert!(ok, "{log}");
    assert_eq!(
        count(
            &std::fs::read_to_string(out.join("manifest.txt")).unwrap(),
            "entries read"
        ),
        64
    );
}

#[test]
fn standard_input_reads_the_same_as_a_file_and_a_directory_with_shards_is_refused() {
    let (a, b) = (scratch("file"), scratch("stdin"));
    convert(&a, &["--shards", "2", "--cp-scale", "1"]);
    let (ok, _, log) = import(
        &[
            "--out",
            b.to_str().unwrap(),
            "--shards",
            "2",
            "--cp-scale",
            "1",
            "-",
        ],
        Some(SLICE_BYTES),
    );
    assert!(ok, "{log}");
    for s in 0..2 {
        let name = format!("shard-{s:04}.bin");
        assert_eq!(
            std::fs::read(a.join(&name)).unwrap(),
            std::fs::read(b.join(&name)).unwrap()
        );
    }
    let (ok, _, log) = import(
        &["--out", a.to_str().unwrap(), "--cp-scale", "1", SLICE],
        None,
    );
    assert!(!ok);
    assert!(log.contains("already holds shards"), "{log}");
    // And the scale cannot be fitted on a pipe.
    let (ok, _, log) = import(
        &["--out", scratch("pipe").join("o").to_str().unwrap(), "-"],
        Some(SLICE_BYTES),
    );
    assert!(!ok);
    assert_eq!(
        log.lines().last().unwrap(),
        "error: the scale cannot be fitted on standard input: pass --cp-scale"
    );
}

#[test]
fn a_target_picks_the_sample_rate_from_the_size_of_the_input() {
    let dir = scratch("target");
    let (manifest, log) = convert(
        &dir,
        &[
            "--shards",
            "2",
            "--cp-scale",
            "1",
            "--target-positions",
            "600",
        ],
    );
    assert!(
        log.contains("target 600 positions: the input holds about 3125 entries, 79.1% of them pass the filters (about 2473 positions), so --sample-rate 0.242"),
        "{log}"
    );
    let written = count(&manifest, "positions written");
    assert!(
        (450..=750).contains(&written),
        "about 600 positions, got {written}"
    );
    assert_eq!(read_shards(&dir).len() as u64, written);
    // A target above what the input holds takes all of it.
    let all = scratch("target-all");
    let (manifest, log) = convert(
        &all,
        &[
            "--shards",
            "2",
            "--cp-scale",
            "1",
            "--target-positions",
            "100000",
        ],
    );
    assert!(
        log.contains("so --sample-rate 1.000000 (all of it: the input is smaller than the target)"),
        "{log}"
    );
    assert_eq!(count(&manifest, "positions written"), 2473);
    // The estimate cannot be made from a pipe.
    let (ok, _, log) = import(
        &[
            "--out",
            scratch("target-pipe").join("o").to_str().unwrap(),
            "--cp-scale",
            "1",
            "--target-positions",
            "5",
            "-",
        ],
        Some(SLICE_BYTES),
    );
    assert!(!ok);
    assert_eq!(
        log.lines().last().unwrap(),
        "error: --target-positions needs files, not standard input: pass --sample-rate"
    );
}

#[test]
fn the_fit_samples_blocks_spread_over_a_file_of_many() {
    // Forty copies of the slice's block: a file of 40 blocks and 125,000 entries. The fit asked for
    // 8 blocks reads 8 of them and sizes the file from them (the estimate is exact for equal blocks).
    let mut data = Vec::new();
    for _ in 0..40 {
        data.extend_from_slice(SLICE_BYTES);
    }
    let dir = scratch("many");
    let file = dir.join("many.binpack");
    std::fs::write(&file, &data).unwrap();
    let (ok, out, log) = import(
        &["--fit-scale", "--fit-blocks", "8", file.to_str().unwrap()],
        None,
    );
    assert!(ok, "{log}");
    assert!(log.contains("on 19784 positions of 8 blocks"), "{log}");
    assert!(out.contains("entries_estimate 125000\n"), "{out}");
    assert!(out.contains("kept_fraction 0.7914\n"), "{out}");
    // More blocks than the file holds read each once.
    let (ok, _, log) = import(
        &["--fit-scale", "--fit-blocks", "500", file.to_str().unwrap()],
        None,
    );
    assert!(ok, "{log}");
    assert!(log.contains("on 98920 positions of 40 blocks"), "{log}");
}
