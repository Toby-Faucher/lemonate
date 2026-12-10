//! End-to-end test of the `relay` helper: the real relay binary driving the real engine,
//! with the bot's moves fed on stdin as a person would type them.

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

fn out_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("lemonate-relay-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

/// Runs a relay game with Lemonate as White at a fixed depth; returns stdout and the PGN.
fn relay(name: &str, input: &str) -> (String, String, PathBuf) {
    let dir = out_dir(name);
    let mut child = Command::new(env!("CARGO_BIN_EXE_relay"))
        .args(["--engine", env!("CARGO_BIN_EXE_lemonate")])
        .args([
            "--depth", "3", "--color", "white", "--bot", "Martin", "--out",
        ])
        .arg(&dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn relay");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    assert!(out.status.success(), "relay failed:\n{stdout}");
    let pgn_path = std::fs::read_dir(&dir)
        .expect("PGN folder")
        .map(|e| e.unwrap().path())
        .find(|p| p.extension().is_some_and(|x| x == "pgn"))
        .expect("a PGN file");
    let pgn = std::fs::read_to_string(&pgn_path).unwrap();
    (stdout, pgn, pgn_path)
}

#[test]
fn typo_undo_and_quit_save_a_pgn_that_replays() {
    // Rim pawn moves stay legal whatever Lemonate plays in the first moves.
    let (stdout, pgn, path) = relay("game", "a6\nNf9\nh6\nboard\nfen\nundo\nh5\nquit\n");
    assert!(stdout.contains("PLAY:   1. "), "{stdout}");
    assert!(
        stdout.contains("Not accepted: Nf9 is not a legal move here"),
        "{stdout}"
    );
    assert!(stdout.contains("Took back 2 half-move(s)"), "{stdout}");
    assert!(stdout.contains("PGN saved: "), "{stdout}");

    assert!(pgn.contains("[Event \"Lemonate vs chess.com bot\"]"));
    assert!(pgn.contains("[White \"Lemonate\"]"));
    assert!(pgn.contains("[Black \"Martin (chess.com bot)\"]"));
    assert!(pgn.contains("[Result \"*\"]"));
    // 1. <engine> a6 2. <engine> h5 3. <engine> *: h6 was taken back.
    assert!(pgn.contains(" a6 2. "), "{pgn}");
    assert!(pgn.contains(" h5 3. "), "{pgn}");
    assert!(!pgn.contains("h6"), "{pgn}");

    let check = Command::new(env!("CARGO_BIN_EXE_relay"))
        .arg("--check")
        .arg(&path)
        .output()
        .unwrap();
    assert!(check.status.success());
    assert!(String::from_utf8_lossy(&check.stdout).contains(": 5 legal plies"));
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn end_of_input_still_saves_and_a_result_can_be_given() {
    let (stdout, pgn, path) = relay("eof", "e5\nquit 0-1\n");
    assert!(stdout.contains("PGN saved: "), "{stdout}");
    assert!(pgn.contains("[Result \"0-1\"]"), "{pgn}");
    assert!(pgn.trim_end().ends_with("0-1"), "{pgn}");
    let _ = std::fs::remove_dir_all(path.parent().unwrap());

    let (_, pgn, path) = relay("eof2", "e5\n");
    assert!(pgn.contains("[Result \"*\"]"), "{pgn}");
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}
