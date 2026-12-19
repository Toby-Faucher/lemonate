//! Fit the `UCI_ShowWDL` model (`src/uci/wdl.rs`) on games Lemonate played.
//!
//! Reads PGN text on stdin (fastchess output with `{+1.32/13 0.426s}` move comments: the score is
//! the mover's, in pawns, before the move), replays each game, and pairs every scored move with
//! the position's material and the game's result seen from the mover. It prints the fitted
//! coefficients as Rust, and the log-likelihood on the games it fitted and on held-out games
//! (every fifth), next to a model with no material term and one that always says "draw".
//!
//!     for f in research/experiments/00{51,56,61,68}*/games.pgn.xz; do xz -dc $f; done |
//!         cargo run --release --example wdl_fit
//!
//! Mate scores and games lost on time are skipped. The games start from book positions (a FEN
//! header), so every scored move counts.
use lemonate::board::{Board, Move, MoveType};
use lemonate::types::{Color, PieceType};
use lemonate::uci::wdl::{MATERIAL_MAX, MATERIAL_MIN, Model, material};
use std::collections::HashMap;
use std::io::Read;

/// Score bucket width in centipawns.
const BUCKET: i32 = 10;
/// Scores are clamped to this many centipawns either way.
const SCORE_LIMIT: i32 = 1500;

/// Counts of [win, draw, loss] for the mover, per (score bucket, material).
type Counts = HashMap<(i32, u32), [f64; 3]>;

/// Find the legal move a SAN token names.
fn resolve(board: &Board, san: &str) -> Option<Move> {
    let san = san.trim_end_matches(['+', '#', '!', '?']);
    let moves = board.generate_legal_moves();
    if san.starts_with("O-O") {
        let file = if san == "O-O-O" { 2 } else { 6 };
        return moves
            .into_iter()
            .find(|m| m.move_type == MoveType::Castle && m.to.file() == file);
    }
    let (body, promotion) = match san.split_once('=') {
        Some((body, p)) => (
            body,
            Some(match p {
                "Q" => PieceType::Queen,
                "R" => PieceType::Rook,
                "B" => PieceType::Bishop,
                "N" => PieceType::Knight,
                _ => return None,
            }),
        ),
        None => (san, None),
    };
    let bytes = body.as_bytes();
    if bytes.len() < 2 {
        return None;
    }
    let (piece_type, rest) = match bytes[0] {
        b'N' => (PieceType::Knight, &body[1..]),
        b'B' => (PieceType::Bishop, &body[1..]),
        b'R' => (PieceType::Rook, &body[1..]),
        b'Q' => (PieceType::Queen, &body[1..]),
        b'K' => (PieceType::King, &body[1..]),
        _ => (PieceType::Pawn, body),
    };
    let rest = rest.replace('x', "");
    let rb = rest.as_bytes();
    if rb.len() < 2 {
        return None;
    }
    let (to_file, to_rank) = (
        rb[rb.len() - 2].wrapping_sub(b'a'),
        rb[rb.len() - 1].wrapping_sub(b'1'),
    );
    let hint = &rb[..rb.len() - 2];
    moves.into_iter().find(|m| {
        m.piece.piece_type == piece_type
            && m.to.file() == to_file
            && m.to.rank() == to_rank
            && m.move_type != MoveType::Castle
            && match m.move_type {
                MoveType::Promotion(p) => Some(p) == promotion,
                _ => promotion.is_none(),
            }
            && hint.iter().all(|&h| {
                if h.is_ascii_lowercase() {
                    m.from.file() == h - b'a'
                } else {
                    m.from.rank() == h.wrapping_sub(b'1')
                }
            })
    })
}

/// The score of a `{+1.32/13 0.426s}` comment in centipawns; `None` for a mate or no score.
fn comment_score(comment: &str) -> Option<i32> {
    let head = comment.split(['/', ' ', ',']).next()?;
    let pawns: f64 = head.parse().ok()?;
    Some((pawns * 100.0).round() as i32)
}

struct Game {
    start: Board,
    /// SAN token and its comment.
    moves: Vec<(String, Option<String>)>,
    /// Result for White: 1.0, 0.5, 0.0.
    result: f64,
    forfeit: bool,
}

fn parse_games(text: &str) -> Vec<Game> {
    let mut games = Vec::new();
    for chunk in text.split("[Event ").filter(|c| c.contains("[Result")) {
        let mut fen = None;
        let mut result = None;
        let mut forfeit = false;
        let mut movetext = String::new();
        // `[Event ` was the split pattern: the rest of that header line is its value.
        for line in chunk.lines().skip(1) {
            if let Some(tag) = line.strip_prefix('[') {
                let value = tag.split('"').nth(1).unwrap_or("");
                if tag.starts_with("FEN ") {
                    fen = Some(value.to_string());
                } else if tag.starts_with("Result ") {
                    result = match value {
                        "1-0" => Some(1.0),
                        "0-1" => Some(0.0),
                        "1/2-1/2" => Some(0.5),
                        _ => None,
                    };
                } else if tag.starts_with("Termination ") && value == "time forfeit" {
                    forfeit = true;
                }
            } else {
                movetext.push_str(line);
                movetext.push(' ');
            }
        }
        let (Some(result), start) = (
            result,
            match fen {
                Some(f) => Board::from_fen(&f),
                None => Ok(Board::starting_position()),
            },
        ) else {
            continue;
        };
        let Ok(start) = start else { continue };
        // Tokens outside braces are SAN; a brace comment belongs to the move before it.
        let mut moves: Vec<(String, Option<String>)> = Vec::new();
        let mut rest = movetext.as_str();
        while !rest.is_empty() {
            rest = rest.trim_start();
            if let Some(tail) = rest.strip_prefix('{') {
                let (comment, after) = tail.split_once('}').unwrap_or((tail, ""));
                if let Some(last) = moves.last_mut() {
                    last.1 = Some(comment.to_string());
                }
                rest = after;
                continue;
            }
            let end = rest.find([' ', '{']).unwrap_or(rest.len());
            let token = &rest[..end];
            rest = &rest[end..];
            let token = token.rsplit('.').next().unwrap_or(token);
            if token.is_empty() || matches!(token, "1-0" | "0-1" | "1/2-1/2" | "*") {
                continue;
            }
            moves.push((token.to_string(), None));
        }
        games.push(Game {
            start,
            moves,
            result,
            forfeit,
        });
    }
    games
}

fn game_fen(game: &Game) -> String {
    format!("game of {} moves", game.moves.len())
}

/// Add the game's scored positions to `counts`.
fn collect(game: &Game, counts: &mut Counts) {
    let mut board = game.start.clone();
    for (san, comment) in &game.moves {
        let Some(mv) = resolve(&board, san) else {
            eprintln!("cannot replay {san} in {}", game_fen(game));
            return;
        };
        if let Some(score) = comment.as_deref().and_then(comment_score) {
            let mover = board.side_to_move();
            let result = if mover == Color::White {
                game.result
            } else {
                1.0 - game.result
            };
            let slot = if result == 1.0 {
                0
            } else if result == 0.0 {
                2
            } else {
                1
            };
            let bucket = score.clamp(-SCORE_LIMIT, SCORE_LIMIT).div_euclid(BUCKET);
            let m = material(&board).clamp(MATERIAL_MIN, MATERIAL_MAX);
            counts.entry((bucket, m)).or_default()[slot] += 1.0;
        }
        board.do_move(mv);
    }
}

/// Negative log-likelihood of the counts under `model`, per position.
fn loss(model: &Model, counts: &[((i32, u32), [f64; 3])]) -> f64 {
    let mut total = 0.0;
    let mut n = 0.0;
    for &((bucket, m), c) in counts {
        let s = f64::from(bucket * BUCKET + BUCKET / 2);
        let w = model.win_chance(s, m).clamp(1e-6, 1.0);
        let l = model.win_chance(-s, m).clamp(1e-6, 1.0);
        let d = (1.0 - w - l).max(1e-6);
        total -= c[0] * w.ln() + c[1] * d.ln() + c[2] * l.ln();
        n += c[0] + c[1] + c[2];
    }
    total / n
}

fn to_params(m: &Model) -> [f64; 6] {
    [m.a[0], m.a[1], m.a[2], m.b[0], m.b[1], m.b[2]]
}

fn from_params(p: &[f64; 6]) -> Model {
    Model {
        a: [p[0], p[1], p[2]],
        b: [p[3], p[4], p[5]],
    }
}

/// Adam on a numeric gradient; `free` picks the parameters that move.
fn fit(start: [f64; 6], free: [bool; 6], counts: &[((i32, u32), [f64; 3])]) -> [f64; 6] {
    let mut p = start;
    let (mut m1, mut m2) = ([0.0; 6], [0.0; 6]);
    let (lr, b1, b2) = (0.05, 0.9, 0.999);
    for t in 1..=4000 {
        let mut g = [0.0; 6];
        for i in (0..6).filter(|&i| free[i]) {
            let h = 1e-4;
            let (mut up, mut down) = (p, p);
            up[i] += h;
            down[i] -= h;
            g[i] =
                (loss(&from_params(&up), counts) - loss(&from_params(&down), counts)) / (2.0 * h);
        }
        for i in (0..6).filter(|&i| free[i]) {
            m1[i] = b1 * m1[i] + (1.0 - b1) * g[i];
            m2[i] = b2 * m2[i] + (1.0 - b2) * g[i] * g[i];
            let (c1, c2) = (1.0 - b1.powi(t), 1.0 - b2.powi(t));
            // Parameters are in centipawns: scale the step so a and b move at a useful rate.
            p[i] -= 20.0 * lr * (m1[i] / c1) / ((m2[i] / c2).sqrt() + 1e-8);
        }
    }
    p
}

fn main() {
    let mut text = String::new();
    std::io::stdin()
        .read_to_string(&mut text)
        .expect("read stdin");
    let games = parse_games(&text);
    let (mut train, mut valid) = (Counts::new(), Counts::new());
    let mut used = 0;
    for (i, game) in games.iter().enumerate().filter(|(_, g)| !g.forfeit) {
        used += 1;
        collect(game, if i % 5 == 4 { &mut valid } else { &mut train });
    }
    let train: Vec<_> = train.into_iter().collect();
    let valid: Vec<_> = valid.into_iter().collect();
    let count =
        |v: &[((i32, u32), [f64; 3])]| v.iter().map(|(_, c)| c.iter().sum::<f64>()).sum::<f64>();
    eprintln!(
        "{} games, {used} used; {} training and {} held-out positions",
        games.len(),
        count(&train),
        count(&valid)
    );

    let start = Model {
        a: [0.0, 0.0, 40.0],
        b: [0.0, 0.0, 100.0],
    };
    let full = from_params(&fit(to_params(&start), [true; 6], &train));
    // No material term: a and b constant.
    let flat = from_params(&fit(
        to_params(&start),
        [false, false, true, false, false, true],
        &train,
    ));
    let draw_only: f64 = {
        let (mut w, mut d, mut l) = (0.0, 0.0, 0.0);
        for (_, c) in &train {
            w += c[0];
            d += c[1];
            l += c[2];
        }
        let n = w + d + l;
        -(w * (w / n).ln() + d * (d / n).ln() + l * (l / n).ln()) / n
    };
    println!("pub const MODEL: Model = Model {{");
    println!(
        "    a: [{:.4}, {:.4}, {:.4}],",
        full.a[0], full.a[1], full.a[2]
    );
    println!(
        "    b: [{:.4}, {:.4}, {:.4}],",
        full.b[0], full.b[1], full.b[2]
    );
    println!("}};");
    eprintln!("log loss per position (lower is better), training / held out:");
    eprintln!(
        "  material model   {:.4} / {:.4}",
        loss(&full, &train),
        loss(&full, &valid)
    );
    eprintln!(
        "  score only       {:.4} / {:.4}",
        loss(&flat, &train),
        loss(&flat, &valid)
    );
    eprintln!("  overall W/D/L    {draw_only:.4} (constant)");
    let sample = |s: f64, m: u32| {
        let [w, d, l] = full.wdl(s as i32, m);
        format!("{w:>4} {d:>4} {l:>4}")
    };
    eprintln!("per mille W D L:");
    for m in [78, 60, 40, 24] {
        for s in [0.0, 50.0, 150.0, 400.0] {
            eprintln!("  material {m:>2} score {s:>4}: {}", sample(s, m));
        }
    }
    // Calibration: observed vs predicted win rate in score bands (held-out).
    eprintln!("held-out calibration (observed / predicted win, draw per mille):");
    let mut bands: HashMap<i32, ([f64; 3], [f64; 3])> = HashMap::new();
    for &((bucket, m), c) in &valid {
        let s = f64::from(bucket * BUCKET + BUCKET / 2);
        let [w, d, l] = full.wdl(s as i32, m);
        let band = (s / 100.0).floor() as i32;
        let entry = bands.entry(band).or_default();
        let n = c.iter().sum::<f64>();
        for (seen, count) in entry.0.iter_mut().zip(c) {
            *seen += count;
        }
        entry.1[0] += n * f64::from(w) / 1000.0;
        entry.1[1] += n * f64::from(d) / 1000.0;
        entry.1[2] += n * f64::from(l) / 1000.0;
    }
    let mut keys: Vec<_> = bands
        .keys()
        .copied()
        .filter(|b| (-6..6).contains(b))
        .collect();
    keys.sort();
    for b in keys {
        let (o, p) = bands[&b];
        let n: f64 = o.iter().sum();
        eprintln!(
            "  {:>5}..{:<5} n={:<7} win {:>4.0}/{:<4.0} draw {:>4.0}/{:<4.0}",
            b * 100,
            b * 100 + 100,
            n,
            1000.0 * o[0] / n,
            1000.0 * p[0] / n,
            1000.0 * o[1] / n,
            1000.0 * p[1] / n
        );
    }
}
