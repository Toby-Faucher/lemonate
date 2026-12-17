//! `import-lichess-evals` end to end: database lines in, shards out, and the trainer takes them
//! mixed with ordinary self-play data (in memory and with `--stream`), giving a net the engine
//! loads. The records carry no game result, so the trainer fits them on the score alone.

use lemonate::Board;
use lemonate::nnue::Network;
use lemonate::nnue::data::{ChessBoard, RECORD_SIZE, RESULT_NONE};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("lemonate-import-{}-{}", name, std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Database lines for distinct quiet positions: a white rook on a1, the kings moved around,
/// scores spread over both signs, half of them with Black to move; plus one mate, one position
/// in check and one exact repeat, which the converter drops.
fn database_lines() -> (String, usize) {
    let mut out = String::new();
    let mut n = 0;
    for bk in 58..64 {
        for wk in 1..50 {
            let mut grid = ['.'; 64];
            grid[0] = 'R';
            grid[wk] = 'K';
            grid[bk] = 'k';
            let ranks: Vec<String> = (0..8)
                .rev()
                .map(|r| grid[r * 8..r * 8 + 8].iter().collect())
                .collect();
            let mut placement = ranks.join("/");
            for k in (1..=8).rev() {
                placement = placement.replace(&".".repeat(k), &k.to_string());
            }
            let stm = if (wk + bk) % 2 == 0 { "w" } else { "b" };
            let fen = format!("{placement} {stm} - -");
            if Board::from_fen(&fen).is_err() {
                continue;
            }
            // The best move is quiet: the rook along the first rank, or a black king step to a
            // square without the white king.
            let sq = |i: usize| format!("{}{}", (b'a' + (i % 8) as u8) as char, i / 8 + 1);
            let best = if stm == "w" {
                "a1b1".to_string()
            } else {
                let to = if wk == bk - 8 { bk - 1 } else { bk - 8 };
                format!("{}{}", sq(bk), sq(to))
            };
            let cp = (wk as i64 * 37 + bk as i64 * 11) % 900 - 450;
            out += &format!(
                r#"{{"fen":"{fen}","evals":[{{"pvs":[{{"cp":{cp},"line":"{best} a2a3"}}],"knodes":100,"depth":30}}]}}"#
            );
            out.push('\n');
            n += 1;
        }
    }
    let first = out.lines().next().unwrap().to_string();
    out += &first;
    out.push('\n');
    out += r#"{"fen":"6k1/6p1/8/4K3/4NN2/8/8/8 w - -","evals":[{"pvs":[{"mate":15,"line":"e5e6"}],"knodes":1,"depth":95}]}"#;
    out.push('\n');
    out += r#"{"fen":"rnbqkbnr/ppp2ppp/8/1B1pp3/4P3/8/PPPP1PPP/RNBQK1NR b KQkq -","evals":[{"pvs":[{"cp":0,"line":"c7c6"}],"knodes":1,"depth":30}]}"#;
    out.push('\n');
    (out, n)
}

fn import(out: &Path, input: &str, extra: &[&str]) -> (bool, String, String) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_import-lichess-evals"))
        .args(["--out", out.to_str().unwrap()])
        .args(extra)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("run import-lichess-evals");
    // The importer may legitimately exit without reading its input (it refuses a directory that
    // already holds shards before it reads a line), and then the write fails with a broken pipe
    // when the child is gone before the input is all in the pipe. That is the child's answer, not
    // a failure of the helper: every caller checks the exit status, the log and the shards. Any
    // other write error is a real one.
    let wrote = child.stdin.take().unwrap().write_all(input.as_bytes());
    if let Err(e) = wrote {
        assert_eq!(
            e.kind(),
            std::io::ErrorKind::BrokenPipe,
            "writing the input: {e}"
        );
    }
    let o = child.wait_with_output().unwrap();
    (
        o.status.success(),
        String::from_utf8_lossy(&o.stdout).into_owned(),
        String::from_utf8_lossy(&o.stderr).into_owned(),
    )
}

#[test]
fn imported_positions_train_mixed_with_self_play_data() {
    let dir = scratch("mix");
    let lichess = dir.join("lichess");
    let (input, n) = database_lines();
    assert!(n > 150, "{n} positions");
    let (ok, _, log) = import(&lichess, &input, &["--shards", "4"]);
    assert!(ok, "import failed:\n{log}");
    let manifest = std::fs::read_to_string(lichess.join("manifest.txt")).unwrap();
    assert!(
        log.contains(&manifest),
        "the log ends with the manifest:\n{log}"
    );
    assert!(
        manifest.contains(&format!("# positions written: {n}\n")),
        "{manifest}"
    );
    assert!(
        manifest.contains("# skipped, mate score: 1\n"),
        "{manifest}"
    );
    assert!(
        manifest.contains("# skipped, side to move in check: 1\n"),
        "{manifest}"
    );
    assert!(
        manifest.contains("# skipped, board already written: 1\n"),
        "{manifest}"
    );
    let mut written = 0;
    for s in 0..4 {
        let bytes = std::fs::read(lichess.join(format!("shard-{s:04}.bin"))).unwrap();
        for rec in bytes.as_chunks::<RECORD_SIZE>().0 {
            let cb = ChessBoard::from_bytes(rec);
            assert_eq!(cb.validate(), Ok(()));
            assert_eq!(cb.result, RESULT_NONE);
            written += 1;
        }
    }
    assert_eq!(written, n);

    let tiny = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/trainer-tiny");
    for (name, extra) in [
        ("memory", vec!["--validation", "0.05"]),
        (
            "stream",
            vec![
                "--stream",
                "--stream-chunk",
                "64",
                "--shuffle-buffer",
                "1024",
            ],
        ),
    ] {
        let net = dir.join(format!("{name}.nnue"));
        let o = Command::new(env!("CARGO_BIN_EXE_nnue-trainer"))
            .args([
                "--data",
                tiny.to_str().unwrap(),
                "--data",
                lichess.to_str().unwrap(),
            ])
            .args(["--out", net.to_str().unwrap()])
            .args([
                "--epochs",
                "2",
                "--batch",
                "128",
                "--threads",
                "2",
                "--seed",
                "3",
            ])
            .args(&extra)
            .output()
            .expect("run nnue-trainer");
        let log = String::from_utf8_lossy(&o.stderr);
        assert!(o.status.success(), "{name}: trainer failed:\n{log}");
        assert!(
            log.contains(&format!("loaded {} positions", 1733 + n)),
            "{name}:\n{log}"
        );
        let epoch = log
            .lines()
            .rfind(|l| l.starts_with("epoch"))
            .unwrap_or_else(|| panic!("{name}: no epoch line:\n{log}"));
        assert!(!epoch.contains("NaN"), "{name}: {epoch}");
        let network = Network::from_bytes(&std::fs::read(&net).unwrap()).unwrap();
        let eval = network.evaluate(
            &Board::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").unwrap(),
        );
        assert!(eval.abs() < 10_000, "{name}: start position {eval}");
    }

    // A second import into the same directory is refused.
    let (ok, _, log) = import(&lichess, &input, &[]);
    assert!(!ok && log.contains("already holds shards"), "{log}");
    std::fs::remove_dir_all(&dir).unwrap();
}
