//! The game state behind the relay: moves in SAN, legality, undo, game end, FEN and PGN.
//!
//! Pure logic with no I/O, so all of it is unit-tested below.

use lemonate::uci::{move_to_uci, parse_uci_move};
use lemonate::{Board, Color, Move, MoveType, PieceType, Square};

/// How a game ended, as decided on the board.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Checkmate(Color), // the winner
    Stalemate,
    Repetition,
    FiftyMoves,
    InsufficientMaterial,
}

impl Outcome {
    pub fn result(self) -> &'static str {
        match self {
            Outcome::Checkmate(Color::White) => "1-0",
            Outcome::Checkmate(Color::Black) => "0-1",
            _ => "1/2-1/2",
        }
    }

    pub fn describe(self) -> &'static str {
        match self {
            Outcome::Checkmate(Color::White) => "Checkmate, White wins",
            Outcome::Checkmate(Color::Black) => "Checkmate, Black wins",
            Outcome::Stalemate => "Stalemate, draw",
            Outcome::Repetition => "Draw by threefold repetition",
            Outcome::FiftyMoves => "Draw by the 50-move rule",
            Outcome::InsufficientMaterial => "Draw, insufficient material",
        }
    }
}

/// A game from the starting position. Undo replays the remaining moves from the start,
/// which is plenty fast for one game and cannot leave the board out of step with the list.
pub struct Game {
    board: Board,
    moves: Vec<Move>,
    /// Position hash after each ply, index 0 is the starting position.
    hashes: Vec<u64>,
}

impl Default for Game {
    fn default() -> Self {
        Self::new()
    }
}

impl Game {
    pub fn new() -> Self {
        let board = Board::starting_position();
        let hashes = vec![board.position_hash()];
        Game {
            board,
            moves: Vec::new(),
            hashes,
        }
    }

    pub fn moves(&self) -> &[Move] {
        &self.moves
    }

    pub fn side_to_move(&self) -> Color {
        self.board.side_to_move()
    }

    /// Full move number of the move about to be played.
    pub fn fullmove(&self) -> usize {
        self.moves.len() / 2 + 1
    }

    pub fn legal_moves(&self) -> Vec<Move> {
        self.board.generate_legal_moves()
    }

    /// Plays a move that must come from [`Game::legal_moves`]; returns its SAN.
    pub fn play(&mut self, mv: Move) -> String {
        let san = to_san(&self.board, mv);
        assert!(self.board.make_move(mv), "play() given an illegal move");
        self.moves.push(mv);
        self.hashes.push(self.board.position_hash());
        san
    }

    /// Takes back up to `plies` half-moves; returns how many were taken back.
    pub fn undo(&mut self, plies: usize) -> usize {
        let n = plies.min(self.moves.len());
        let keep = self.moves.len() - n;
        let moves: Vec<Move> = self.moves[..keep].to_vec();
        *self = Game::new();
        for mv in moves {
            self.play(mv);
        }
        n
    }

    /// The UCI move list from the start, for `position startpos moves ...`.
    pub fn uci_moves(&self) -> Vec<String> {
        self.moves.iter().map(move_to_uci).collect()
    }

    pub fn san_moves(&self) -> Vec<String> {
        let mut board = Board::starting_position();
        self.moves
            .iter()
            .map(|&mv| {
                let san = to_san(&board, mv);
                board.make_move(mv);
                san
            })
            .collect()
    }

    pub fn outcome(&self) -> Option<Outcome> {
        if self.legal_moves().is_empty() {
            return Some(if self.board.is_in_check() {
                Outcome::Checkmate(self.side_to_move().opposite())
            } else {
                Outcome::Stalemate
            });
        }
        let now = *self.hashes.last().unwrap();
        if self.hashes.iter().filter(|&&h| h == now).count() >= 3 {
            return Some(Outcome::Repetition);
        }
        if self.board.is_draw_by_fifty_moves() {
            return Some(Outcome::FiftyMoves);
        }
        if self.board.is_insufficient_material() {
            return Some(Outcome::InsufficientMaterial);
        }
        None
    }

    pub fn fen(&self) -> String {
        to_fen(&self.board, self.fullmove())
    }

    /// The board as text, White at the bottom unless `flip`.
    pub fn ascii(&self, flip: bool) -> String {
        let mut out = String::new();
        let ranks: Vec<u8> = if flip {
            (0..8).collect()
        } else {
            (0..8).rev().collect()
        };
        let files: Vec<u8> = if flip {
            (0..8).rev().collect()
        } else {
            (0..8).collect()
        };
        for &r in &ranks {
            out.push_str(&format!("  {} ", r + 1));
            for &f in &files {
                let c = match self.board.piece_at(Square::from_coords(f, r)) {
                    Some(p) => piece_char(p.piece_type, p.color),
                    None => '.',
                };
                out.push(' ');
                out.push(c);
            }
            out.push('\n');
        }
        out.push_str("    ");
        for &f in &files {
            out.push(' ');
            out.push((b'a' + f) as char);
        }
        out.push('\n');
        out
    }

    /// Turns what the user typed into a legal move, or explains why not.
    pub fn parse_move(&self, input: &str) -> Result<Move, String> {
        let legal = self.legal_moves();
        let text = input.trim();
        if text.is_empty() {
            return Err("empty move".into());
        }
        // UCI (g1f3, e7e8q) first: it can never be confused with SAN.
        if looks_like_uci(text) {
            return parse_uci_move(text, &legal)
                .ok_or_else(|| format!("{text} is not a legal move here"));
        }
        let want = normalize_san(text);
        let find = |want: &str| {
            legal
                .iter()
                .copied()
                .find(|&mv| normalize_san(&to_san(&self.board, mv)) == want)
        };
        if let Some(mv) = find(&want) {
            return Ok(mv);
        }
        // "nf3" for "Nf3": a lowercase piece letter other than b (which is a pawn file).
        let mut chars = want.chars();
        if let Some(c @ ('n' | 'r' | 'q' | 'k')) = chars.next() {
            let fixed: String = std::iter::once(c.to_ascii_uppercase())
                .chain(chars)
                .collect();
            if let Some(mv) = find(&fixed) {
                return Ok(mv);
            }
        }
        Err(format!("{text} is not a legal move here"))
    }
}

/// Four or five characters of square, square and optional promotion letter.
fn looks_like_uci(s: &str) -> bool {
    let b = s.as_bytes();
    let sq = |f: u8, r: u8| (b'a'..=b'h').contains(&f) && (b'1'..=b'8').contains(&r);
    (b.len() == 4 || (b.len() == 5 && b"qrbnQRBN".contains(&b[4])))
        && sq(b[0], b[1])
        && sq(b[2], b[3])
}

/// SAN reduced to what identifies the move: no check marks, annotations, "x" or "=",
/// and zeros in castling read as the letter O.
fn normalize_san(s: &str) -> String {
    let s = s.trim().replace("e.p.", "");
    let s = s.trim_end_matches(['+', '#', '!', '?', ' ']);
    let s = if s.starts_with('0') || s.starts_with('o') {
        s.replace(['0', 'o'], "O")
    } else {
        s.to_string()
    };
    s.chars()
        .filter(|&c| c != 'x' && c != '=' && c != ':')
        .collect()
}

fn piece_letter(pt: PieceType) -> &'static str {
    match pt {
        PieceType::Pawn => "",
        PieceType::Knight => "N",
        PieceType::Bishop => "B",
        PieceType::Rook => "R",
        PieceType::Queen => "Q",
        PieceType::King => "K",
    }
}

pub fn piece_name(pt: PieceType) -> &'static str {
    match pt {
        PieceType::Pawn => "pawn",
        PieceType::Knight => "knight",
        PieceType::Bishop => "bishop",
        PieceType::Rook => "rook",
        PieceType::Queen => "queen",
        PieceType::King => "king",
    }
}

fn piece_char(pt: PieceType, color: Color) -> char {
    let c = match pt {
        PieceType::Pawn => 'p',
        PieceType::Knight => 'n',
        PieceType::Bishop => 'b',
        PieceType::Rook => 'r',
        PieceType::Queen => 'q',
        PieceType::King => 'k',
    };
    if color == Color::White {
        c.to_ascii_uppercase()
    } else {
        c
    }
}

/// Standard algebraic notation for a legal move on `board`, with + or #.
pub fn to_san(board: &Board, mv: Move) -> String {
    let mut san = String::new();
    if mv.move_type == MoveType::Castle {
        san.push_str(if mv.to.file() == 6 { "O-O" } else { "O-O-O" });
    } else {
        let pt = mv.piece.piece_type;
        let capture = mv.captured.is_some();
        if pt == PieceType::Pawn {
            if capture {
                san.push((b'a' + mv.from.file()) as char);
            }
        } else {
            san.push_str(piece_letter(pt));
            let rivals: Vec<Move> = board
                .generate_legal_moves()
                .into_iter()
                .filter(|m| m.piece.piece_type == pt && m.to == mv.to && m.from != mv.from)
                .collect();
            if !rivals.is_empty() {
                let same_file = rivals.iter().any(|m| m.from.file() == mv.from.file());
                let same_rank = rivals.iter().any(|m| m.from.rank() == mv.from.rank());
                if !same_file {
                    san.push((b'a' + mv.from.file()) as char);
                } else if !same_rank {
                    san.push((b'1' + mv.from.rank()) as char);
                } else {
                    san.push_str(&mv.from.to_algebraic());
                }
            }
        }
        if capture {
            san.push('x');
        }
        san.push_str(&mv.to.to_algebraic());
        if let MoveType::Promotion(p) = mv.move_type {
            san.push('=');
            san.push_str(piece_letter(p));
        }
    }
    let mut after = board.clone();
    after.make_move(mv);
    if after.is_in_check() {
        san.push(if after.generate_legal_moves().is_empty() {
            '#'
        } else {
            '+'
        });
    }
    san
}

fn to_fen(board: &Board, fullmove: usize) -> String {
    let mut placement = String::new();
    for r in (0..8).rev() {
        let mut empty = 0;
        for f in 0..8 {
            match board.piece_at(Square::from_coords(f, r)) {
                Some(p) => {
                    if empty > 0 {
                        placement.push_str(&empty.to_string());
                        empty = 0;
                    }
                    placement.push(piece_char(p.piece_type, p.color));
                }
                None => empty += 1,
            }
        }
        if empty > 0 {
            placement.push_str(&empty.to_string());
        }
        if r > 0 {
            placement.push('/');
        }
    }
    let side = if board.side_to_move() == Color::White {
        "w"
    } else {
        "b"
    };
    let c = board.castling_rights();
    let mut castling = String::new();
    for (on, ch) in [
        (c.white_kingside, 'K'),
        (c.white_queenside, 'Q'),
        (c.black_kingside, 'k'),
        (c.black_queenside, 'q'),
    ] {
        if on {
            castling.push(ch);
        }
    }
    if castling.is_empty() {
        castling.push('-');
    }
    let ep = board
        .en_passant_square()
        .map_or("-".to_string(), |s| s.to_algebraic());
    format!(
        "{placement} {side} {castling} {ep} {} {fullmove}",
        board.halfmove_clock()
    )
}

/// What goes into the PGN besides the moves.
pub struct PgnInfo<'a> {
    pub date: &'a str, // YYYY.MM.DD
    pub engine_color: Color,
    pub bot_name: &'a str,
    pub result: &'a str,
    pub termination: Option<&'a str>,
}

pub fn pgn(game: &Game, info: &PgnInfo) -> String {
    let bot = format!("{} (chess.com bot)", info.bot_name);
    let (white, black) = match info.engine_color {
        Color::White => ("Lemonate", bot.as_str()),
        Color::Black => (bot.as_str(), "Lemonate"),
    };
    let mut out = String::new();
    for (k, v) in [
        ("Event", "Lemonate vs chess.com bot"),
        ("Site", "chess.com, moves relayed by hand"),
        ("Date", info.date),
        ("Round", "-"),
        ("White", white),
        ("Black", black),
        ("Result", info.result),
    ] {
        out.push_str(&format!("[{k} \"{}\"]\n", pgn_escape(v)));
    }
    if let Some(t) = info.termination {
        out.push_str(&format!("[Termination \"{}\"]\n", pgn_escape(t)));
    }
    out.push('\n');

    let mut tokens = Vec::new();
    for (i, san) in game.san_moves().into_iter().enumerate() {
        if i % 2 == 0 {
            tokens.push(format!("{}.", i / 2 + 1));
        }
        tokens.push(san);
    }
    tokens.push(info.result.to_string());
    // Wrap at 80 columns as the PGN standard asks.
    let mut line = String::new();
    for t in tokens {
        if !line.is_empty() && line.len() + 1 + t.len() > 79 {
            out.push_str(&line);
            out.push('\n');
            line.clear();
        }
        if !line.is_empty() {
            line.push(' ');
        }
        line.push_str(&t);
    }
    out.push_str(&line);
    out.push('\n');
    out
}

fn pgn_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

/// Reads back the moves of a PGN written by [`pgn`] (or any simple one-game PGN without
/// comments or variations), checking every move is legal.
pub fn replay_pgn(text: &str) -> Result<Game, String> {
    let mut game = Game::new();
    let movetext: String = text
        .lines()
        .filter(|l| !l.trim_start().starts_with('['))
        .collect::<Vec<_>>()
        .join(" ");
    for tok in movetext.split_whitespace() {
        if matches!(tok, "1-0" | "0-1" | "1/2-1/2" | "*") {
            break;
        }
        let tok = tok.trim_start_matches(|c: char| c.is_ascii_digit() || c == '.');
        if tok.is_empty() {
            continue;
        }
        let mv = game.parse_move(tok)?;
        game.play(mv);
    }
    Ok(game)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn play_all(game: &mut Game, moves: &[&str]) {
        for m in moves {
            let mv = game.parse_move(m).unwrap_or_else(|e| panic!("{e}"));
            game.play(mv);
        }
    }

    #[test]
    fn san_round_trips_for_every_legal_move_in_some_positions() {
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            // castling both ways, many pieces
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            // promotions with and without capture
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            // en passant
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
            // three queens that need file, rank and full-square disambiguation
            "1k6/8/8/8/Q6Q/8/8/Q3K3 w - - 0 1",
        ];
        for fen in fens {
            let board = Board::from_fen(fen).unwrap();
            let game = Game {
                hashes: vec![board.position_hash()],
                board: board.clone(),
                moves: Vec::new(),
            };
            let legal = board.generate_legal_moves();
            let sans: Vec<String> = legal.iter().map(|&m| to_san(&board, m)).collect();
            for (mv, san) in legal.iter().zip(&sans) {
                assert_eq!(
                    sans.iter().filter(|s| *s == san).count(),
                    1,
                    "{san} twice in {fen}"
                );
                assert_eq!(game.parse_move(san).as_ref(), Ok(mv), "{san} in {fen}");
                assert_eq!(game.parse_move(&move_to_uci(mv)).as_ref(), Ok(mv));
            }
        }
    }

    #[test]
    fn san_spellings() {
        let board = Board::from_fen("1k6/8/8/8/Q6Q/8/8/Q3K3 w - - 0 1").unwrap();
        let sans: Vec<String> = board
            .generate_legal_moves()
            .into_iter()
            .map(|m| to_san(&board, m))
            .collect();
        assert!(sans.contains(&"Qa4d4".to_string()), "{sans:?}");
        assert!(
            sans.contains(&"Qhe4".to_string())
                && sans.contains(&"Qhd4".to_string())
                && sans.contains(&"Q1a3".to_string())
        );

        let board =
            Board::from_fen("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8").unwrap();
        let sans: Vec<String> = board
            .generate_legal_moves()
            .into_iter()
            .map(|m| to_san(&board, m))
            .collect();
        assert!(sans.contains(&"dxc8=Q".to_string()), "{sans:?}");
        assert!(sans.contains(&"dxc8=N".to_string()), "{sans:?}");
        assert!(sans.contains(&"O-O".to_string()), "{sans:?}");
    }

    #[test]
    fn accepts_the_ways_people_type_moves() {
        let mut game = Game::new();
        play_all(
            &mut game,
            &["e4", "e5", "nf3", "Nc6", "Bc4", "Nf6", "Ng5", "d5", "exd5"],
        );
        // check mark, no x, zeros, UCI
        for (typed, uci) in [
            ("Nxd5", "f6d5"),
            ("Nd5", "f6d5"),
            ("Nxd5!?", "f6d5"),
            ("f6d5", "f6d5"),
            ("Bc5", "f8c5"),
        ] {
            assert_eq!(
                move_to_uci(&game.parse_move(typed).unwrap()),
                uci,
                "{typed}"
            );
        }
        let mut g = Game::new();
        play_all(&mut g, &["e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5"]);
        assert_eq!(move_to_uci(&g.parse_move("0-0").unwrap()), "e1g1");
        assert_eq!(move_to_uci(&g.parse_move("O-O+").unwrap()), "e1g1");
        assert_eq!(move_to_uci(&g.parse_move("e1g1").unwrap()), "e1g1");
    }

    #[test]
    fn rejects_illegal_and_garbage_without_changing_the_game() {
        let game = Game::new();
        let fen = game.fen();
        for bad in [
            "e5", "Nf4", "Ke2", "O-O", "xyz", "e2e5", "", "e9", "Bb5", "Qh5+",
        ] {
            let want = if bad.is_empty() {
                "empty move".to_string()
            } else {
                format!("{bad} is not a legal move here")
            };
            assert_eq!(game.parse_move(bad), Err(want));
        }
        assert_eq!(game.fen(), fen);
        // "bc4" means a pawn capture, never a bishop
        let mut g = Game::new();
        play_all(&mut g, &["e4", "e5"]);
        assert_eq!(
            g.parse_move("bc4"),
            Err("bc4 is not a legal move here".to_string())
        );
    }

    #[test]
    fn undo_takes_back_moves_and_restores_the_position() {
        let mut game = Game::new();
        play_all(&mut game, &["e4", "e5", "Nf3"]);
        let fen_after_e5 =
            "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2".to_string();
        assert_eq!(game.undo(1), 1);
        assert_eq!(game.fen(), fen_after_e5);
        play_all(&mut game, &["Nf3", "Nc6"]);
        assert_eq!(game.undo(2), 2);
        assert_eq!(game.fen(), fen_after_e5);
        assert_eq!(game.undo(5), 2);
        assert_eq!(game.fen(), Game::new().fen());
        assert_eq!(game.undo(2), 0);
    }

    #[test]
    fn fen_matches_known_positions() {
        let mut game = Game::new();
        assert_eq!(
            game.fen(),
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        );
        play_all(&mut game, &["e4", "c5", "Nf3"]);
        assert!(
            game.fen()
                .starts_with("rnbqkbnr/pp1ppppp/8/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2")
        );
    }

    #[test]
    fn detects_checkmate_stalemate_and_repetition() {
        let mut game = Game::new();
        play_all(&mut game, &["f3", "e5", "g4"]);
        assert_eq!(game.outcome(), None);
        let mv = game.parse_move("Qh4").unwrap();
        assert_eq!(game.play(mv), "Qh4#");
        assert_eq!(game.outcome(), Some(Outcome::Checkmate(Color::Black)));
        assert_eq!(game.outcome().unwrap().result(), "0-1");

        let mut game = Game::new();
        play_all(
            &mut game,
            &["Nf3", "Nf6", "Ng1", "Ng8", "Nf3", "Nf6", "Ng1"],
        );
        assert_eq!(game.outcome(), None);
        play_all(&mut game, &["Ng8"]);
        assert_eq!(game.outcome(), Some(Outcome::Repetition));

        // Sam Loyd's ten-move stalemate.
        let mut game = Game::new();
        play_all(
            &mut game,
            &[
                "e3", "a5", "Qh5", "Ra6", "Qxa5", "h5", "h4", "Rah6", "Qxc7", "f6", "Qxd7+", "Kf7",
                "Qxb7", "Qd3", "Qxb8", "Qh7", "Qxc8", "Kg6", "Qe6",
            ],
        );
        assert_eq!(game.outcome(), Some(Outcome::Stalemate));
    }

    #[test]
    fn fifty_move_rule() {
        let board = Board::from_fen("7k/8/8/8/8/8/R7/K7 w - - 99 80").unwrap();
        let mut game = Game {
            hashes: vec![board.position_hash()],
            board,
            moves: Vec::new(),
        };
        assert_eq!(game.outcome(), None);
        let mv = game.parse_move("Ra3").unwrap();
        game.play(mv);
        assert_eq!(game.outcome(), Some(Outcome::FiftyMoves));
    }

    #[test]
    fn pgn_has_the_headers_and_reparses_to_the_same_game() {
        let mut game = Game::new();
        play_all(
            &mut game,
            &[
                "e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Bxc6", "dxc6", "O-O", "f6", "d4", "exd4",
                "Nxd4", "c5", "Nb3", "Qxd1", "Rxd1",
            ],
        );
        let text = pgn(
            &game,
            &PgnInfo {
                date: "2026.12.10",
                engine_color: Color::Black,
                bot_name: "Martin \"the\" bot",
                result: "*",
                termination: None,
            },
        );
        assert!(text.contains("[Event \"Lemonate vs chess.com bot\"]\n"));
        assert!(text.contains("[Date \"2026.12.10\"]\n"));
        assert!(text.contains("[White \"Martin \\\"the\\\" bot (chess.com bot)\"]\n"));
        assert!(text.contains("[Black \"Lemonate\"]\n"));
        assert!(text.contains("[Result \"*\"]\n"));
        assert!(text.contains("\n\n1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Bxc6 dxc6 5. O-O f6"));
        assert!(text.trim_end().ends_with("9. Rxd1 *"));
        assert!(text.lines().all(|l| l.len() < 80));

        let back = replay_pgn(&text).unwrap();
        assert_eq!(back.moves(), game.moves());
    }

    #[test]
    fn pgn_of_a_finished_game_carries_the_result() {
        let mut game = Game::new();
        play_all(
            &mut game,
            &["e4", "e5", "Bc4", "Nc6", "Qh5", "Nf6", "Qxf7#"],
        );
        let outcome = game.outcome().unwrap();
        let text = pgn(
            &game,
            &PgnInfo {
                date: "2026.12.10",
                engine_color: Color::White,
                bot_name: "Martin",
                result: outcome.result(),
                termination: Some(outcome.describe()),
            },
        );
        assert!(text.contains("[White \"Lemonate\"]"));
        assert!(text.contains("[Result \"1-0\"]"));
        assert!(text.trim_end().ends_with("4. Qxf7# 1-0"));
        assert_eq!(replay_pgn(&text).unwrap().moves(), game.moves());
    }

    #[test]
    fn ascii_board_flips_for_black() {
        let game = Game::new();
        let white = game.ascii(false);
        let black = game.ascii(true);
        assert!(white.starts_with("  8  r n b q k b n r"));
        assert!(white.ends_with("     a b c d e f g h\n"));
        assert!(black.starts_with("  1  R N B K Q B N R"));
        assert!(black.ends_with("     h g f e d c b a\n"));
    }
}
