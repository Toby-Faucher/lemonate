use lemonate::Board;

/// One labeled training position: a board plus its game result from
/// White's perspective (1.0 = White won, 0.5 = draw, 0.0 = Black won).
pub struct LabeledPosition {
    pub board: Board,
    pub result: f64,
}

/// Parses a quiet-labeled EPD dataset (zurichess-tuner format:
/// `<FEN> c9 "<result>";` per line, e.g.
/// `... w - - 0 1 c9 "1-0";`). Blank lines and lines starting with `#`
/// are skipped; lines that fail to parse are skipped with a warning
/// rather than aborting the whole load.
///
/// Returns the positions and how many data lines were skipped as unparseable.
pub fn load_dataset(path: &str) -> (Vec<LabeledPosition>, usize) {
    let contents = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("failed to read dataset {path}: {e}"));

    // One read of the whole file (above) and no per-line allocation:
    // lines are borrowed slices of `contents`. Reserve roughly one
    // slot per typical EPD line so the vector does not regrow.
    let mut positions = Vec::with_capacity(contents.len() / 72 + 1);
    let mut skipped = 0;
    for (line_no, line) in contents.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        match parse_line(line) {
            Some(pos) => positions.push(pos),
            None => {
                skipped += 1;
                eprintln!("skipping unparseable line {}: {line}", line_no + 1);
            }
        }
    }
    (positions, skipped)
}

/// Whether a loaded dataset is worth tuning `weights` weights on: an error naming the
/// problem when no line parsed, when most data lines did not (the file is probably in
/// another format, and what parsed is a stray handful), or when there are fewer positions
/// than weights (the fit would only memorise them).
pub fn check_dataset(parsed: usize, skipped: usize, weights: usize) -> Result<(), String> {
    if parsed == 0 {
        return Err("no usable positions loaded".to_string());
    }
    if skipped > parsed {
        return Err(format!(
            "only {parsed} of {} data lines parsed; is the file in the \
             `<FEN> c9 \"<result>\";` format?",
            parsed + skipped
        ));
    }
    if parsed < weights {
        return Err(format!(
            "{parsed} positions for {weights} weights; tuning needs more positions than weights"
        ));
    }
    Ok(())
}

fn parse_line(line: &str) -> Option<LabeledPosition> {
    let marker = "c9 \"";
    let marker_idx = line.find(marker)?;
    let fen = line[..marker_idx].trim();

    let after_marker = &line[marker_idx + marker.len()..];
    let end_quote = after_marker.find('"')?;
    let result_str = &after_marker[..end_quote];

    let result = match result_str {
        "1-0" => 1.0,
        "0-1" => 0.0,
        "1/2-1/2" => 0.5,
        _ => return None,
    };

    let board = Board::from_fen(fen).ok()?;
    Some(LabeledPosition { board, result })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_lines() {
        let sample = concat!(
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 c9 \"1-0\";\n",
            "8/8/8/8/8/4k3/8/4K3 w - - 0 1 c9 \"1/2-1/2\";\n",
            "8/8/8/8/8/4k3/8/4K3 b - - 0 1 c9 \"0-1\";\n",
        );
        let dir = std::env::temp_dir();
        let path = dir.join("lemonate_tuner_dataset_test_valid.epd");
        std::fs::write(&path, sample).unwrap();

        let (positions, _) = load_dataset(path.to_str().unwrap());

        std::fs::remove_file(&path).unwrap();

        assert_eq!(positions.len(), 3);
        assert_eq!(positions[0].result, 1.0);
        assert_eq!(positions[1].result, 0.5);
        assert_eq!(positions[2].result, 0.0);
    }

    #[test]
    fn skips_blank_and_comment_lines() {
        let sample = concat!(
            "\n",
            "# comment\n",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 c9 \"1-0\";\n",
        );
        let dir = std::env::temp_dir();
        let path = dir.join("lemonate_tuner_dataset_test_blanks.epd");
        std::fs::write(&path, sample).unwrap();

        let (positions, _) = load_dataset(path.to_str().unwrap());

        std::fs::remove_file(&path).unwrap();

        assert_eq!(positions.len(), 1);
    }

    #[test]
    fn a_mostly_unparseable_or_tiny_dataset_is_refused() {
        assert_eq!(
            check_dataset(0, 0, 10),
            Err("no usable positions loaded".to_string())
        );
        // Three stray lines parsed out of a file in another format.
        let err = check_dataset(3, 997, 1).unwrap_err();
        assert!(err.starts_with("only 3 of 1000 data lines parsed"), "{err}");
        // Every line parsed, but far fewer positions than weights.
        assert_eq!(
            check_dataset(5, 0, 800),
            Err(
                "5 positions for 800 weights; tuning needs more positions than weights".to_string()
            )
        );
        assert_eq!(check_dataset(1000, 10, 800), Ok(()));
    }

    #[test]
    fn counts_the_lines_it_skips() {
        let sample = concat!(
            "# comment\n",
            "not a real epd line\n",
            "8/8/8/8/8/4k3/8/4K3 w - - 0 1 [0.5]\n",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 c9 \"1-0\";\n",
        );
        let path = std::env::temp_dir().join("lemonate_tuner_dataset_test_counted.epd");
        std::fs::write(&path, sample).unwrap();

        let (positions, skipped) = load_dataset(path.to_str().unwrap());

        std::fs::remove_file(&path).unwrap();
        assert_eq!((positions.len(), skipped), (1, 2));
    }

    #[test]
    fn skips_unparseable_lines_without_panicking() {
        let sample = concat!(
            "not a real epd line\n",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 c9 \"1-0\";\n",
        );
        let dir = std::env::temp_dir();
        let path = dir.join("lemonate_tuner_dataset_test_garbage.epd");
        std::fs::write(&path, sample).unwrap();

        let (positions, _) = load_dataset(path.to_str().unwrap());

        std::fs::remove_file(&path).unwrap();

        assert_eq!(positions.len(), 1);
    }
}
