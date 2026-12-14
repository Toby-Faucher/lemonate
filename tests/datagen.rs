//! The datagen binary is deterministic whatever the thread count, and resumes a stopped run
//! to the same bytes; a run over a chunk range writes exactly those chunks.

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

fn chunks(dir: &Path) -> Vec<(String, Vec<u8>)> {
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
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
