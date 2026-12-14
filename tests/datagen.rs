//! The datagen binary is deterministic whatever the thread count, and resumes a stopped run
//! to the same bytes; a run over a chunk range writes exactly those chunks. It records its
//! settings and refuses to add to output made with other ones, tags every position with its
//! game, and rejects bad flags and damaged output with a clear message.

use lemonate::nnue::data::{ChessBoard, RECORD_SIZE};
use std::path::{Path, PathBuf};
use std::process::Command;

fn run(out: &Path, threads: &str) {
    run_with(out, threads, &[]);
}

fn run_with(out: &Path, threads: &str, extra: &[&str]) {
    let status = Command::new(env!("CARGO_BIN_EXE_datagen"))
        .args([
            "--out",
            out.to_str().unwrap(),
            "--games",
            "6",
            "--chunk",
            "2",
            "--nodes",
            "400",
        ])
        .args(["--threads", threads, "--seed", "7"])
        .args(extra)
        .status()
        .expect("run datagen");
    assert!(status.success());
}

/// The chunk files of `dir` (not the fingerprint), by name.
fn chunks(dir: &Path) -> Vec<(String, Vec<u8>)> {
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "bin"))
        .map(|p| {
            (
                p.file_name().unwrap().to_string_lossy().into_owned(),
                std::fs::read(&p).unwrap(),
            )
        })
        .collect();
    files.sort();
    files
}

fn scratch(name: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("lemonate-datagen-{}-{}", name, std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

#[test]
fn deterministic_and_resumable() {
    let (a, b) = (scratch("a"), scratch("b"));
    run(&a, "1");
    run(&b, "3");
    let first = chunks(&a);
    assert_eq!(first.len(), 3, "6 games in chunks of 2");
    assert_eq!(first, chunks(&b), "thread count changed the data");

    std::fs::remove_file(b.join("chunk-000001.bin")).unwrap();
    run(&b, "2");
    assert_eq!(first, chunks(&b), "resumed run differs");

    // A run limited to a chunk range (one machine of several) writes exactly those chunks.
    let c = scratch("c");
    run_with(&c, "2", &["--chunks", "1..3"]);
    assert_eq!(
        chunks(&c),
        first[1..].to_vec(),
        "chunk range differs from the full run"
    );
    let _ = std::fs::remove_dir_all(&c);

    let bytes: Vec<u8> = first.iter().flat_map(|(_, d)| d.clone()).collect();
    let (records, rest) = bytes.as_chunks::<RECORD_SIZE>();
    assert!(!records.is_empty() && rest.is_empty());
    for rec in records {
        let cb = ChessBoard::from_bytes(rec);
        assert!(cb.result <= 2);
        let kings = cb.pieces().filter(|&(pc, _)| pc & 7 == 5).count();
        assert_eq!(kings, 2);
    }
    let _ = std::fs::remove_dir_all(&a);
    let _ = std::fs::remove_dir_all(&b);
}

#[test]
fn soft_nodes_is_deterministic_and_off_by_default() {
    let soft = ["--nodes", "1600", "--soft-nodes", "400"];
    let (a, b, c) = (scratch("soft-a"), scratch("soft-b"), scratch("soft-c"));
    run_with(&a, "1", &soft);
    run_with(&b, "3", &soft);
    assert_eq!(chunks(&a), chunks(&b), "thread count changed the data");

    // Without the flag nothing changes: --nodes alone is the old behaviour.
    run_with(&c, "1", &["--nodes", "1600"]);
    assert_ne!(chunks(&a), chunks(&c), "--soft-nodes had no effect");
    for d in [a, b, c] {
        let _ = std::fs::remove_dir_all(&d);
    }
}

#[test]
fn resign_flags_default_to_the_old_values() {
    let (a, b, c) = (
        scratch("resign-a"),
        scratch("resign-b"),
        scratch("resign-c"),
    );
    run_with(&a, "1", &[]);
    run_with(&b, "1", &["--resign-score", "2000", "--resign-plies", "4"]);
    assert_eq!(chunks(&a), chunks(&b), "explicit defaults differ from none");

    run_with(&c, "1", &["--resign-score", "300", "--resign-plies", "2"]);
    assert_ne!(chunks(&a), chunks(&c), "the resign flags had no effect");
    for d in [a, b, c] {
        let _ = std::fs::remove_dir_all(&d);
    }
}

/// Runs datagen with the shared test settings plus `extra`; returns (exit code, stderr).
fn try_run(out: &Path, extra: &[&str]) -> (Option<i32>, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_datagen"))
        .args([
            "--out",
            out.to_str().unwrap(),
            "--games",
            "6",
            "--chunk",
            "2",
            "--nodes",
            "400",
            "--threads",
            "2",
            "--seed",
            "7",
        ])
        .args(extra)
        .output()
        .expect("run datagen");
    (
        output.status.code(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

/// Every position carries its game number, games are contiguous, and each chunk holds exactly
/// the games it should.
#[test]
fn positions_carry_their_game_number() {
    let dir = scratch("gameid");
    run(&dir, "2");
    for (name, bytes) in chunks(&dir) {
        let k: u32 = name["chunk-".len()..name.len() - ".bin".len()]
            .parse()
            .unwrap();
        let ids: Vec<u32> = bytes
            .as_chunks::<RECORD_SIZE>()
            .0
            .iter()
            .map(|r| ChessBoard::from_bytes(r).game_id())
            .collect();
        assert!(!ids.is_empty(), "{name}");
        assert!(ids.windows(2).all(|w| w[0] <= w[1]), "{name}: {ids:?}");
        assert!(ids.iter().all(|&g| g / 2 == k), "{name}: {ids:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A resume with other settings is refused and leaves the directory as it was; the same
/// settings (and a different thread count) resume.
#[test]
fn resume_with_other_settings_is_refused() {
    let dir = scratch("fingerprint");
    let (code, log) = try_run(&dir, &["--chunks", "0..2"]);
    assert_eq!(code, Some(0), "{log}");
    let record = std::fs::read_to_string(dir.join("datagen.fingerprint")).unwrap();
    for key in [
        "format=",
        "net=",
        "search_probe=",
        "nodes=400",
        "seed=7",
        "random_plies=8",
    ] {
        assert!(record.contains(key), "{key} missing from\n{record}");
    }
    let before = chunks(&dir);
    assert_eq!(before.len(), 2);

    for (flags, field) in [
        (&["--nodes", "401"][..], "nodes:"),
        (&["--seed", "8"], "seed:"),
        (&["--random-plies", "6"], "random_plies:"),
        (&["--soft-nodes", "200"], "soft_nodes:"),
        (&["--resign-score", "1500"], "resign_score:"),
        (&["--hash", "8"], "hash_mb:"),
        (&["--chunk", "3"], "chunk:"),
    ] {
        let (code, log) = try_run(&dir, flags);
        assert_eq!(code, Some(1), "{flags:?}:\n{log}");
        assert!(
            log.contains("other settings") && log.contains(field),
            "{flags:?}:\n{log}"
        );
        assert_eq!(chunks(&dir), before, "{flags:?} changed the output");
    }
    // The same settings finish the run: chunk 2 appears, chunks 0 and 1 are untouched.
    let (code, log) = try_run(&dir, &["--threads", "1"]);
    assert_eq!(code, Some(0), "{log}");
    let after = chunks(&dir);
    assert_eq!(after.len(), 3);
    assert_eq!(after[..2], before[..]);
    // Extending the game count past a chunk boundary adds chunks.
    let output = Command::new(env!("CARGO_BIN_EXE_datagen"))
        .args([
            "--out",
            dir.to_str().unwrap(),
            "--games",
            "8",
            "--chunk",
            "2",
        ])
        .args(["--nodes", "400", "--seed", "7", "--threads", "1"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(chunks(&dir).len(), 4);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Output from before fingerprints is not silently extended; `--adopt-existing` takes it on
/// trust. A truncated chunk is refused either way.
#[test]
fn unfingerprinted_and_damaged_output_is_refused() {
    let dir = scratch("legacy");
    run(&dir, "1");
    let full = chunks(&dir);
    std::fs::remove_file(dir.join("datagen.fingerprint")).unwrap();

    let (code, log) = try_run(&dir, &[]);
    assert_eq!(code, Some(1), "{log}");
    assert!(
        log.contains("no datagen.fingerprint") && log.contains("--adopt-existing"),
        "{log}"
    );
    assert!(!dir.join("datagen.fingerprint").exists());

    // Adopting a truncated chunk is still refused.
    let path = dir.join("chunk-000001.bin");
    let mut bytes = std::fs::read(&path).unwrap();
    bytes.pop();
    std::fs::write(&path, &bytes).unwrap();
    let (code, log) = try_run(&dir, &["--adopt-existing"]);
    assert_eq!(code, Some(1), "{log}");
    assert!(
        log.contains("chunk-000001.bin") && log.contains("not a whole number"),
        "{log}"
    );

    std::fs::write(&path, &full[1].1).unwrap();
    let (code, log) = try_run(&dir, &["--adopt-existing"]);
    assert_eq!(code, Some(0), "{log}");
    assert!(dir.join("datagen.fingerprint").exists());
    assert_eq!(chunks(&dir), full);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bad_arguments_exit_with_usage() {
    let dir = scratch("badargs");
    for (flags, want) in [
        (&["--nodes", "0"][..], "--nodes must be above 0"),
        (&["--threads", "0"], "--threads must be above 0"),
        (&["--chunks", "2..2"], "is empty"),
        (&["--chunks", "9..12"], "starts past the last chunk"),
        (&["--soft-nodes", "500"], "more than --nodes 400"),
        (&["--random-plies", "0"], "would repeat each other"),
        (&["--out", "--nodes"], "needs a value"),
    ] {
        let (code, log) = try_run(&dir, flags);
        assert_eq!(code, Some(2), "{flags:?}:\n{log}");
        assert!(
            log.contains(want) && log.contains("usage:"),
            "{flags:?}:\n{log}"
        );
    }
    assert!(
        !dir.exists(),
        "a rejected run must not create the output directory"
    );
}

/// Asking for more games than a few random plies can give distinct openings warns instead of
/// hanging, and still finishes.
#[test]
fn too_few_openings_warns_and_finishes() {
    let dir = scratch("openings");
    let (code, log) = try_run(
        &dir,
        &["--games", "40", "--chunk", "20", "--random-plies", "1"],
    );
    assert_eq!(code, Some(0), "{log}");
    assert!(log.contains("found no opening of their own"), "{log}");
    assert!(
        log.contains("began from an opening another game also used"),
        "{log}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// With plenty of openings (the default 8 plies) no game repeats one.
#[test]
fn default_run_has_no_repeated_openings() {
    let dir = scratch("norepeat");
    let (code, log) = try_run(&dir, &[]);
    assert_eq!(code, Some(0), "{log}");
    assert!(!log.contains("another game also used"), "{log}");
    assert!(!log.contains("no opening of their own"), "{log}");
    let _ = std::fs::remove_dir_all(&dir);
}
