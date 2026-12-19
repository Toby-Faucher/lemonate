//! UCI Protocol Parsing and Output Formatting
//!
//! Handles parsing UCI commands from stdin and formatting responses.

use super::wdl;
use crate::board::{Board, Move, MoveType, NO_ROOK};
use crate::search::{PvLine, ScoreBound, SearchResult, is_mate_score, mate_in};

/// Advertised `MultiPV` option range.
pub const MULTIPV_MAX: usize = 256;
use crate::types::{Color, PieceType, Square};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// Advertised `Hash` option range, in MB.
pub const HASH_MIN_MB: usize = 1;
pub const HASH_MAX_MB: usize = 4096;
pub const HASH_DEFAULT_MB: usize = 64;

/// Advertised `Move Overhead` option range, in milliseconds.
pub const OVERHEAD_MIN_MS: u64 = 0;
pub const OVERHEAD_MAX_MS: u64 = 5000;
pub const OVERHEAD_DEFAULT_MS: u64 = 10;

/// Clamp a requested `Move Overhead` to the advertised range.
pub fn clamp_overhead_ms(requested: u64) -> u64 {
    requested.clamp(OVERHEAD_MIN_MS, OVERHEAD_MAX_MS)
}

/// Clamp a requested `Hash` size to the advertised range.
pub fn clamp_hash_mb(requested: usize) -> usize {
    requested.clamp(HASH_MIN_MB, HASH_MAX_MB)
}

/// Parse a UCI integer without dropping the whole parameter on values real GUIs send:
/// a negative number (e.g. the clock of a player already flagged) becomes 0 and a value
/// too large for u64 saturates. Anything that is not an integer is `None`.
fn parse_uci_int(s: &str) -> Option<u64> {
    let (negative, digits) = match s.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, s),
    };
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if negative {
        return Some(0);
    }
    Some(digits.parse::<u64>().unwrap_or(u64::MAX))
}

/// UCI command parsed from input.
#[derive(Debug, Clone)]
pub enum UciCommand {
    /// Identify as UCI engine.
    Uci,
    /// Debug mode on/off.
    Debug(bool),
    /// Synchronize - respond with readyok.
    IsReady,
    /// Set an option.
    SetOption { name: String, value: Option<String> },
    /// Register (not implemented).
    Register,
    /// New game - clear state.
    UciNewGame,
    /// Set position.
    Position {
        fen: Option<String>,
        moves: Vec<String>,
    },
    /// Start searching.
    Go(GoParams),
    /// Stop searching.
    Stop,
    /// Ponder hit (not implemented).
    PonderHit,
    /// Quit the engine.
    Quit,
    /// Fixed-depth node-count benchmark (optional depth).
    Bench(Option<u8>),
    /// Print the tunable search constants in OpenBench's SPSA input format.
    Spsa,
    /// Unknown command.
    Unknown(String),
}

/// Parameters for the "go" command.
#[derive(Debug, Clone, Default)]
pub struct GoParams {
    /// Search moves only (not implemented).
    pub searchmoves: Vec<String>,
    /// Ponder mode.
    pub ponder: bool,
    /// White time remaining (ms).
    pub wtime: Option<u64>,
    /// Black time remaining (ms).
    pub btime: Option<u64>,
    /// White increment (ms).
    pub winc: Option<u64>,
    /// Black increment (ms).
    pub binc: Option<u64>,
    /// Moves until next time control.
    pub movestogo: Option<u32>,
    /// Search to this depth only.
    pub depth: Option<u8>,
    /// Search this many nodes only.
    pub nodes: Option<u64>,
    /// Search for mate in N moves.
    pub mate: Option<u32>,
    /// Search for exactly this time (ms).
    pub movetime: Option<u64>,
    /// Search until "stop" command.
    pub infinite: bool,
    /// Problems found while parsing (a keyword with no value, `movestogo 0`), reported to the
    /// GUI as `info string error` lines; the rest of the command is still used.
    pub errors: Vec<String>,
}

/// Parse a UCI command from a line of input.
pub fn parse_command(line: &str) -> UciCommand {
    let line = line.trim();
    let mut tokens = line.split_whitespace();

    match tokens.next() {
        Some("uci") => UciCommand::Uci,
        Some("debug") => {
            let on = tokens.next() == Some("on");
            UciCommand::Debug(on)
        }
        Some("isready") => UciCommand::IsReady,
        Some("setoption") => parse_setoption(line),
        Some("register") => UciCommand::Register,
        Some("ucinewgame") => UciCommand::UciNewGame,
        Some("position") => parse_position(&mut tokens),
        Some("go") => UciCommand::Go(parse_go(&mut tokens)),
        Some("stop") => UciCommand::Stop,
        Some("ponderhit") => UciCommand::PonderHit,
        Some("quit") => UciCommand::Quit,
        Some("bench") => UciCommand::Bench(tokens.next().and_then(|d| d.parse().ok())),
        Some("spsa") => UciCommand::Spsa,
        _ => UciCommand::Unknown(line.to_string()),
    }
}

/// Parse "setoption name <name> [value <value>]" from the whole line.
///
/// The value is cut from the original text, not rebuilt from tokens, so a path with repeated
/// spaces, or one containing the word `value`, arrives as typed.
fn parse_setoption(line: &str) -> UciCommand {
    let rest = line
        .trim_start()
        .strip_prefix("setoption")
        .unwrap_or("")
        .trim_start();
    let body = match rest.strip_prefix("name") {
        Some(b) if b.is_empty() || b.starts_with(char::is_whitespace) => b,
        _ => return UciCommand::Unknown("setoption: missing 'name'".to_string()),
    };

    // The first whole-word `value` ends the name.
    let split = body
        .split_whitespace()
        .find(|t| *t == "value")
        .map(|t| t.as_ptr() as usize - body.as_ptr() as usize);
    let (name_text, value_text) = match split {
        Some(at) => (&body[..at], Some(body[at + "value".len()..].trim())),
        None => (body, None),
    };
    let name = name_text.split_whitespace().collect::<Vec<_>>().join(" ");
    let value = value_text.filter(|v| !v.is_empty()).map(str::to_string);

    UciCommand::SetOption { name, value }
}

/// Parse "position [startpos | fen <fen>] [moves <move1> <move2> ...]".
fn parse_position<'a>(tokens: &mut impl Iterator<Item = &'a str>) -> UciCommand {
    let mut fen: Option<String> = None;
    let mut moves = Vec::new();
    let mut in_moves = false;
    let mut fen_parts = Vec::new();

    for token in tokens {
        if token == "startpos" {
            fen = None; // Use starting position.
        } else if token == "fen" {
            // Next tokens are FEN parts until "moves".
            continue;
        } else if token == "moves" {
            // If we collected FEN parts, join them.
            if !fen_parts.is_empty() {
                fen = Some(fen_parts.join(" "));
            }
            in_moves = true;
        } else if in_moves {
            moves.push(token.to_string());
        } else {
            // Collecting FEN parts.
            fen_parts.push(token);
        }
    }

    // Handle FEN without moves.
    if !fen_parts.is_empty() && fen.is_none() {
        fen = Some(fen_parts.join(" "));
    }

    UciCommand::Position { fen, moves }
}

/// Parse "go" command parameters, streaming the tokens (no collected vec).
/// A keyword takes the next token as its value unless that token is itself a keyword, so
/// `go wtime depth 5` keeps `depth 5` (and reports `wtime` as missing its value).
fn parse_go<'a>(tokens: &mut impl Iterator<Item = &'a str>) -> GoParams {
    let mut params = GoParams::default();
    let mut tokens = tokens.peekable();

    while let Some(token) = tokens.next() {
        if token == "searchmoves" {
            while tokens.peek().is_some_and(|t| !is_go_keyword(t)) {
                params.searchmoves.push(tokens.next().unwrap().to_string());
            }
            continue;
        }
        if token == "ponder" || token == "infinite" {
            params.ponder |= token == "ponder";
            params.infinite |= token == "infinite";
            continue;
        }
        if !is_go_keyword(token) {
            continue;
        }
        // Every other keyword takes a value.
        let value = match tokens.peek() {
            Some(t) if !is_go_keyword(t) => tokens.next().and_then(parse_uci_int),
            _ => {
                params.errors.push(format!("go: {token} needs a value"));
                continue;
            }
        };
        match token {
            "wtime" => params.wtime = value,
            "btime" => params.btime = value,
            "winc" => params.winc = value,
            "binc" => params.binc = value,
            "movestogo" => {
                params.movestogo = match value {
                    Some(0) => {
                        params.errors.push("go: movestogo 0 ignored".to_string());
                        None
                    }
                    v => v.map(|v| v.min(u32::MAX as u64) as u32),
                }
            }
            "depth" => params.depth = value.map(|v| v.min(u8::MAX as u64) as u8),
            "nodes" => params.nodes = value,
            "mate" => params.mate = value.map(|v| v.min(u32::MAX as u64) as u32),
            "movetime" => params.movetime = value,
            _ => {}
        }
    }

    params
}

/// Check if a token is a go command keyword.
fn is_go_keyword(token: &str) -> bool {
    matches!(
        token,
        "searchmoves"
            | "ponder"
            | "wtime"
            | "btime"
            | "winc"
            | "binc"
            | "movestogo"
            | "depth"
            | "nodes"
            | "mate"
            | "movetime"
            | "infinite"
    )
}

/// Format UCI engine identification.
pub fn format_uci_id() -> String {
    let mut output = String::new();
    output.push_str("id name Lemonate\n");
    output.push_str("id author Toby\n");
    output.push('\n');
    output.push_str(&format!(
        "option name Hash type spin default {} min {} max {}\n",
        HASH_DEFAULT_MB, HASH_MIN_MB, HASH_MAX_MB
    ));
    output.push_str("option name Threads type spin default 1 min 1 max 256\n");
    output.push_str(&format!(
        "option name Move Overhead type spin default {} min {} max {}\n",
        OVERHEAD_DEFAULT_MS, OVERHEAD_MIN_MS, OVERHEAD_MAX_MS
    ));
    output.push_str("option name Clear Hash type button\n");
    output.push_str("option name OwnBook type check default false\n");
    output.push_str("option name BookFile type string default <empty>\n");
    output.push_str("option name EvalFile type string default <empty>\n");
    output.push_str(&format!(
        "option name MultiPV type spin default 1 min 1 max {}\n",
        MULTIPV_MAX
    ));
    output.push_str("option name Ponder type check default false\n");
    output.push_str("option name UCI_ShowWDL type check default false\n");
    output.push_str("option name UCI_Chess960 type check default false\n");
    output.push_str("option name SyzygyPath type string default <empty>\n");
    output.push_str(&format!(
        "option name SyzygyProbeLimit type spin default {} min 0 max {}\n",
        crate::syzygy::PROBE_LIMIT_DEFAULT,
        crate::syzygy::PROBE_LIMIT_DEFAULT
    ));
    #[cfg(feature = "tune")]
    output.push_str(&crate::search::params::uci_options());
    output.push('\n');
    output.push_str("uciok");
    output
}

/// Append the UCI score text (`cp N` or `mate N`) to `out`.
fn write_score(out: &mut String, score: i32) {
    use std::fmt::Write as _;
    match mate_in(score) {
        Some(moves) if is_mate_score(score) => {
            let _ = write!(out, "mate {}", if score > 0 { moves } else { -moves });
        }
        _ => {
            let _ = write!(out, "cp {}", score);
        }
    }
}

/// The score of an `info` line and what is printed with it.
#[derive(Clone, Copy)]
struct Shown {
    score: i32,
    /// Set when the search failed outside its window: the score is a bound.
    bound: Option<ScoreBound>,
    /// The position's material, when `UCI_ShowWDL` is on: `wdl W D L` follows the score.
    wdl_material: Option<u32>,
}

impl Shown {
    fn new(score: i32, bound: Option<ScoreBound>) -> Self {
        Shown {
            score,
            bound,
            wdl_material: wdl_material(),
        }
    }
}

/// One `info` line: depth, score, counters, then the optional `multipv` index and the PV.
fn format_info_line(
    result: &SearchResult,
    elapsed_ms: u128,
    depth: u8,
    shown: Shown,
    multipv: Option<usize>,
    pv: &[Move],
) -> String {
    let Shown {
        score,
        bound,
        wdl_material,
    } = shown;
    use std::fmt::Write as _;
    // One allocation for the whole line (was one per field, plus two per
    // PV move for its UCI text): write straight into the result string.
    let mut info = String::with_capacity(96 + pv.len() * 6);
    let _ = write!(
        info,
        "info depth {} seldepth {} score ",
        depth, result.stats.seldepth
    );
    write_score(&mut info, score);
    if let Some(material) = wdl_material {
        let [w, d, l] = wdl::wdl(score, material);
        let _ = write!(info, " wdl {w} {d} {l}");
    }
    match bound {
        Some(ScoreBound::Lower) => info.push_str(" lowerbound"),
        Some(ScoreBound::Upper) => info.push_str(" upperbound"),
        None => {}
    }
    let _ = write!(
        info,
        " nodes {} nps {} hashfull {} time {}",
        result.stats.total_nodes(),
        result.stats.nps(elapsed_ms),
        result.stats.hashfull,
        elapsed_ms
    );
    if result.stats.tb_hits > 0 {
        let _ = write!(info, " tbhits {}", result.stats.tb_hits);
    }
    if let Some(k) = multipv {
        let _ = write!(info, " multipv {}", k);
    }
    if !pv.is_empty() {
        info.push_str(" pv");
        for mv in pv {
            info.push(' ');
            info.push_str(&move_to_uci(mv));
        }
    }
    info
}

/// The `info` line for a root search that failed outside its aspiration window: the score
/// carries `lowerbound` (fail high) or `upperbound` (fail low).
pub fn format_bound_info(result: &SearchResult, elapsed_ms: u128, bound: ScoreBound) -> String {
    format_info_line(
        result,
        elapsed_ms,
        result.depth,
        Shown::new(result.score, Some(bound)),
        None,
        &result.pv,
    )
}

/// The `info` line naming the root move being searched.
pub fn format_currmove(depth: u8, mv: &Move, number: usize) -> String {
    format!(
        "info depth {} currmove {} currmovenumber {}",
        depth,
        move_to_uci(mv),
        number
    )
}

/// Format the UCI `info` output for a search result: one line, or with `MultiPV` one line per
/// root move (`multipv 1`, `multipv 2`, ...), joined by newlines.
pub fn format_info(result: &SearchResult, elapsed_ms: u128) -> String {
    if result.lines.is_empty() {
        return format_info_line(
            result,
            elapsed_ms,
            result.depth,
            Shown::new(result.score, None),
            None,
            &result.pv,
        );
    }
    let mut out = String::new();
    for (i, l) in result.lines.iter().enumerate() {
        if i > 0 {
            out.push('\n');
        }
        out.push_str(&format_info_line(
            result,
            elapsed_ms,
            l.depth,
            Shown::new(l.score, None),
            Some(i + 1),
            &l.pv,
        ));
    }
    out
}

/// What the last streamed `info` line of a search said: enough to tell whether the final result
/// would only repeat it.
#[derive(Clone, Debug, PartialEq)]
pub struct StreamedInfo {
    pub depth: u8,
    pub score: i32,
    pub pv: Vec<Move>,
    pub lines: Vec<PvLine>,
    pub nodes: u64,
}

impl StreamedInfo {
    pub fn of(result: &SearchResult) -> Self {
        Self {
            depth: result.depth,
            score: result.score,
            pv: result.pv.clone(),
            lines: result.lines.clone(),
            nodes: result.stats.total_nodes(),
        }
    }
}

/// The `info` line to print when a search ends, just before `bestmove`, given the last line
/// streamed while it ran. None when that line already said everything. When only the node
/// count grew (the search went on into an iteration it did not finish, or helper threads
/// added theirs), a short line reports the final count without repeating depth, score and PV.
pub fn format_final_info(
    result: &SearchResult,
    elapsed_ms: u128,
    last: Option<&StreamedInfo>,
) -> Option<String> {
    match last {
        Some(last)
            if last.depth == result.depth
                && last.score == result.score
                && last.pv == result.pv
                && last.lines == result.lines =>
        {
            (result.stats.total_nodes() > last.nodes).then(|| {
                format!(
                    "info nodes {} nps {} hashfull {} time {}",
                    result.stats.total_nodes(),
                    result.stats.nps(elapsed_ms),
                    result.stats.hashfull,
                    elapsed_ms
                )
            })
        }
        _ => Some(format_info(result, elapsed_ms)),
    }
}

/// Format bestmove response, with the expected reply as `ponder` when the PV has one.
pub fn format_bestmove(mv: &Move, pv: &[Move]) -> String {
    let mut out = String::with_capacity(24);
    out.push_str("bestmove ");
    out.push_str(&move_to_uci(mv));
    if let [first, reply, ..] = pv
        && first == mv
    {
        out.push_str(" ponder ");
        out.push_str(&move_to_uci(reply));
    }
    out
}

/// The material of the position being searched while `UCI_ShowWDL` is on, in pawns
/// ([`super::wdl::material`]); [`WDL_OFF`] when it is off. Set at `go`, read by the `info`
/// formatting, so it is process-wide like [`CASTLE_NOTATION`].
static WDL_MATERIAL: AtomicU32 = AtomicU32::new(WDL_OFF);
const WDL_OFF: u32 = u32::MAX;

/// Print `wdl W D L` after every score from now on, for a position with `material`; `None`
/// stops printing it.
pub fn set_wdl_material(material: Option<u32>) {
    WDL_MATERIAL.store(material.unwrap_or(WDL_OFF), Ordering::Relaxed);
}

fn wdl_material() -> Option<u32> {
    let material = WDL_MATERIAL.load(Ordering::Relaxed);
    (material != WDL_OFF).then_some(material)
}

/// How castling moves are written, set by the UCI layer from `UCI_Chess960` and the position:
/// bit 32 is the option, the low four bytes the castling rook files `[white king side, white
/// queen side, black king side, black queen side]`. Zero (the default) is the standard
/// notation, the king's two-square step.
static CASTLE_NOTATION: AtomicU64 = AtomicU64::new(0);
const NOTATION_960: u64 = 1 << 32;

/// Write castling as Chess960 does (the king takes its own rook: `e1h1`) when `chess960`, and
/// as the king's two-square step (`e1g1`) otherwise; `board` is the position the game started
/// from, which says where the rooks stand. Read by [`move_to_uci`], [`parse_uci_move`] and
/// [`resolve_uci_move`], so it is process-wide: the engine has one game at a time.
pub fn set_castle_notation(chess960: bool, board: &Board) {
    let mut bits = if chess960 { NOTATION_960 } else { 0 };
    for (i, (color, kingside)) in [
        (Color::White, true),
        (Color::White, false),
        (Color::Black, true),
        (Color::Black, false),
    ]
    .into_iter()
    .enumerate()
    {
        let file = board.castle_rook_file(color, kingside).unwrap_or(NO_ROOK);
        bits |= u64::from(file) << (8 * i);
    }
    CASTLE_NOTATION.store(bits, Ordering::Relaxed);
}

/// Whether castling is written in the Chess960 form.
pub fn chess960_notation() -> bool {
    CASTLE_NOTATION.load(Ordering::Relaxed) & NOTATION_960 != 0
}

/// The square a move is written as going to. Castling is the king's landing square, or in
/// Chess960 notation (`notation` has [`NOTATION_960`]) the square of the rook it castles with.
fn written_to(mv: &Move, notation: u64) -> Square {
    if mv.move_type != MoveType::Castle || notation & NOTATION_960 == 0 {
        return mv.to;
    }
    let slot = 2 * usize::from(mv.piece.color == Color::Black) + usize::from(mv.to.file() != 6);
    let file = (notation >> (8 * slot)) as u8;
    if file < 8 {
        Square::from_coords(file, mv.to.rank())
    } else {
        mv.to
    }
}

/// Convert a Move to UCI notation (e.g., "e2e4", "e7e8q").
///
/// One allocation: the squares are pushed as chars instead of formatting
/// two temporary strings and then a third for the result.
pub fn move_to_uci(mv: &Move) -> String {
    move_to_uci_in(mv, CASTLE_NOTATION.load(Ordering::Relaxed))
}

/// [`move_to_uci`] with the castle notation given instead of the process-wide one.
fn move_to_uci_in(mv: &Move, notation: u64) -> String {
    fn push_square(out: &mut String, square: Square) {
        out.push((b'a' + square.file()) as char);
        out.push((b'1' + square.rank()) as char);
    }
    let is_promo = matches!(mv.move_type, MoveType::Promotion(_));
    let mut out = String::with_capacity(if is_promo { 5 } else { 4 });
    push_square(&mut out, mv.from);
    push_square(&mut out, written_to(mv, notation));
    if let MoveType::Promotion(piece_type) = mv.move_type {
        out.push(match piece_type {
            PieceType::Queen => 'q',
            PieceType::Rook => 'r',
            PieceType::Bishop => 'b',
            PieceType::Knight => 'n',
            _ => 'q',
        });
    }
    out
}

/// The squares and promotion piece named by a UCI move string.
///
/// Case-insensitive and allocation-free: letters are folded to lowercase
/// byte by byte instead of lowercasing the whole string (which allocated).
/// Files must be a-h and ranks 1-8; anything else is `None`, never a panic.
/// A fifth byte that is not q/r/b/n (any non-promotion suffix, or a
/// multibyte character) reads as "no promotion", exactly as the
/// lowercasing version read it.
fn parse_uci_squares(s: &str) -> Option<(Square, Square, Option<PieceType>)> {
    let bytes = s.trim().as_bytes();
    if bytes.len() < 4 {
        return None;
    }
    fn file(c: u8) -> Option<u8> {
        let c = c.to_ascii_lowercase();
        if (b'a'..=b'h').contains(&c) {
            Some(c - b'a')
        } else {
            None
        }
    }
    fn rank(c: u8) -> Option<u8> {
        if (b'1'..=b'8').contains(&c) {
            Some(c - b'1')
        } else {
            None
        }
    }
    let from = Square::from_coords(file(bytes[0])?, rank(bytes[1])?);
    let to = Square::from_coords(file(bytes[2])?, rank(bytes[3])?);
    let promotion = if bytes.len() >= 5 {
        match bytes[4].to_ascii_lowercase() {
            b'q' => Some(PieceType::Queen),
            b'r' => Some(PieceType::Rook),
            b'b' => Some(PieceType::Bishop),
            b'n' => Some(PieceType::Knight),
            _ => None,
        }
    } else {
        None
    };
    Some((from, to, promotion))
}

/// Parse a UCI move string and find the matching legal move.
///
/// Returns None if the move string is invalid or not legal.
pub fn parse_uci_move(s: &str, legal_moves: &[Move]) -> Option<Move> {
    let (from, to, promotion) = parse_uci_squares(s)?;
    let notation = CASTLE_NOTATION.load(Ordering::Relaxed);

    // Find matching legal move.
    legal_moves
        .iter()
        .find(|m| {
            m.from == from
                && written_to(m, notation) == to
                && match (&m.move_type, promotion) {
                    (MoveType::Promotion(p1), Some(p2)) => p1 == &p2,
                    (MoveType::Promotion(_), None) => false,
                    (_, Some(_)) => false,
                    _ => true,
                }
        })
        .copied()
}

/// Resolve a UCI move string against `board` directly, without generating
/// every legal move: build the one candidate move the string names (piece,
/// captured piece and type from the board, castling and en passant in their
/// generated form) and ask the board whether exactly that move is legal,
/// which only generates the moving piece's moves into `scratch`.
///
/// Returns the same move as [`parse_uci_move`] against the board's legal
/// moves (the tests check this exhaustively over square pairs on castling,
/// en passant and promotion positions), or `None` if the string is invalid
/// or the move is not legal. A promotion suffix on a non-promotion move
/// (or its absence on a promotion move) never resolves, as before.
pub fn resolve_uci_move(board: &mut Board, s: &str, scratch: &mut Vec<Move>) -> Option<Move> {
    resolve_uci_move_in(board, s, scratch, chess960_notation())
}

/// [`resolve_uci_move`] with the notation given: in Chess960 notation (`chess960`) castling is
/// the king moving onto its own rook, in the standard one the king's two-square step.
fn resolve_uci_move_in(
    board: &mut Board,
    s: &str,
    scratch: &mut Vec<Move>,
    chess960: bool,
) -> Option<Move> {
    let (from, mut to, promotion) = parse_uci_squares(s)?;
    let piece = board.piece_at(from)?;

    // UCI castling is the king's two-square move, or in Chess960 notation the king taking its
    // own rook, which names the king's landing square for the generated castle move (that
    // carries no captured piece). A promotion suffix takes precedence, so e.g. "e1g1q" does
    // not resolve, matching parse_uci_move.
    let castle = promotion.is_none()
        && piece.piece_type == PieceType::King
        && from.rank() == to.rank()
        && if chess960 {
            board
                .piece_at(to)
                .is_some_and(|p| p.piece_type == PieceType::Rook && p.color == piece.color)
        } else {
            from.file() == 4 && (to.file() == 6 || to.file() == 2)
        };
    if castle && chess960 {
        to = Square::from_coords(if to.file() > from.file() { 6 } else { 2 }, to.rank());
    }
    let en_passant = promotion.is_none()
        && !castle
        && piece.piece_type == PieceType::Pawn
        && board.en_passant_square() == Some(to);

    let (move_type, captured) = if let Some(p) = promotion {
        (MoveType::Promotion(p), board.piece_at(to))
    } else if castle {
        (MoveType::Castle, None)
    } else if en_passant {
        // The captured pawn stands beside the origin, on the destination file.
        (
            MoveType::EnPassant,
            board.piece_at(Square::from_coords(to.file(), from.rank())),
        )
    } else if let Some(captured) = board.piece_at(to) {
        (MoveType::Capture, Some(captured))
    } else {
        (MoveType::Normal, None)
    };

    let mv = Move {
        from,
        to,
        move_type,
        piece,
        captured,
    };
    board.is_legal_generated(mv, scratch).then_some(mv)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn result_at(depth: u8, score: i32, nodes: u64, qnodes: u64) -> SearchResult {
        let mut r = SearchResult {
            depth,
            score,
            ..SearchResult::default()
        };
        r.stats.nodes = nodes;
        r.stats.qnodes = qnodes;
        r
    }

    #[test]
    fn bound_lines_put_the_bound_word_after_the_score() {
        let line = format_bound_info(&result_at(7, 35, 10, 0), 4000, ScoreBound::Lower);
        assert!(
            line.starts_with("info depth 7 seldepth 0 score cp 35 lowerbound nodes 10 "),
            "{line}"
        );
        let mate = SearchResult {
            depth: 9,
            score: crate::search::MATE_SCORE - 5,
            ..SearchResult::default()
        };
        let line = format_bound_info(&mate, 4000, ScoreBound::Upper);
        assert!(line.contains(" score mate 3 upperbound nodes "), "{line}");
        // Normal lines carry no bound word.
        let line = format_info(&result_at(7, 35, 10, 0), 4000);
        assert!(!line.contains("bound"), "{line}");
    }

    fn shown(score: i32, bound: Option<ScoreBound>, wdl_material: Option<u32>) -> Shown {
        Shown {
            score,
            bound,
            wdl_material,
        }
    }

    #[test]
    fn wdl_goes_after_the_score_and_before_the_bound() {
        let result = result_at(7, 35, 10, 0);
        let line = format_info_line(&result, 4000, 7, shown(35, None, Some(60)), None, &[]);
        let [w, d, l] = wdl::wdl(35, 60);
        assert!(
            line.starts_with(&format!(
                "info depth 7 seldepth 0 score cp 35 wdl {w} {d} {l} nodes 10 "
            )),
            "{line}"
        );
        let line = format_info_line(
            &result,
            4000,
            7,
            shown(35, Some(ScoreBound::Lower), Some(60)),
            None,
            &[],
        );
        assert!(
            line.contains(&format!("score cp 35 wdl {w} {d} {l} lowerbound nodes ")),
            "{line}"
        );
        // A mate is a sure win or loss; MultiPV lines carry their own.
        let mate = crate::search::MATE_SCORE - 5;
        let line = format_info_line(&result, 4000, 9, shown(mate, None, Some(40)), Some(2), &[]);
        assert!(line.contains(" score mate 3 wdl 1000 0 0 nodes "), "{line}");
        assert!(line.contains(" multipv 2"), "{line}");
        let line = format_info_line(&result, 4000, 9, shown(-mate, None, Some(40)), None, &[]);
        assert!(line.contains(" wdl 0 0 1000 "), "{line}");
        // Off: the line is the one it always was.
        let line = format_info_line(&result, 4000, 7, shown(35, None, None), None, &[]);
        assert!(!line.contains("wdl"), "{line}");
    }

    #[test]
    fn currmove_line_names_the_move_and_its_number() {
        let board = Board::starting_position();
        let mv = parse_uci_move("g1f3", &board.generate_legal_moves()).unwrap();
        assert_eq!(
            format_currmove(12, &mv, 3),
            "info depth 12 currmove g1f3 currmovenumber 3"
        );
    }

    #[test]
    fn info_nodes_include_quiescence() {
        let line = format_info(&result_at(5, 10, 300, 700), 1000);
        assert!(line.contains(" nodes 1000 "), "{line}");
        assert!(line.contains(" nps 1000 "), "{line}");
    }

    #[test]
    fn final_info_is_not_a_copy_of_the_last_streamed_line() {
        let r = result_at(7, 25, 100, 50);
        let streamed = StreamedInfo::of(&r);
        assert_eq!(format_final_info(&r, 40, Some(&streamed)), None);
    }

    #[test]
    fn final_info_reports_nodes_spent_after_the_last_streamed_line() {
        let streamed = StreamedInfo::of(&result_at(7, 25, 100, 50));
        let line = format_final_info(&result_at(7, 25, 400, 100), 100, Some(&streamed)).unwrap();
        assert_eq!(line, "info nodes 500 nps 5000 hashfull 0 time 100");
    }

    #[test]
    fn final_info_is_full_when_it_differs_or_nothing_was_streamed() {
        let r = result_at(8, 30, 100, 50);
        let older = StreamedInfo::of(&result_at(7, 25, 90, 40));
        assert_eq!(
            format_final_info(&r, 40, Some(&older)),
            Some(format_info(&r, 40))
        );
        assert_eq!(format_final_info(&r, 40, None), Some(format_info(&r, 40)));
    }

    #[test]
    fn bestmove_names_the_pv_reply_as_ponder_move() {
        use crate::Board;
        let board = Board::starting_position();
        let legal = board.generate_legal_moves();
        let e4 = parse_uci_move("e2e4", &legal).unwrap();
        let mut after = board.clone();
        after.make_move(e4);
        let e5 = parse_uci_move("e7e5", &after.generate_legal_moves()).unwrap();
        assert_eq!(format_bestmove(&e4, &[e4, e5]), "bestmove e2e4 ponder e7e5");
        assert_eq!(format_bestmove(&e4, &[e4]), "bestmove e2e4");
        assert_eq!(format_bestmove(&e4, &[]), "bestmove e2e4");
        // A PV that does not start with the move played says nothing about the reply.
        assert_eq!(format_bestmove(&e5, &[e4, e5]), "bestmove e7e5");
    }

    #[test]
    fn multipv_info_has_one_line_per_root_move() {
        let mut r = result_at(9, 40, 100, 0);
        r.lines = vec![
            crate::search::PvLine {
                depth: 9,
                score: 40,
                pv: vec![],
            },
            crate::search::PvLine {
                depth: 8,
                score: -15,
                pv: vec![],
            },
        ];
        let text = format_info(&r, 10);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 2, "{text}");
        assert!(
            lines[0].starts_with("info depth 9 ")
                && lines[0].contains(" score cp 40 ")
                && lines[0].ends_with(" multipv 1"),
            "{text}"
        );
        assert!(
            lines[1].starts_with("info depth 8 ")
                && lines[1].contains(" score cp -15 ")
                && lines[1].ends_with(" multipv 2"),
            "{text}"
        );
    }

    #[test]
    fn parse_uci_int_tolerates_negative_and_overflow() {
        assert_eq!(parse_uci_int("42"), Some(42));
        assert_eq!(parse_uci_int("-5"), Some(0));
        assert_eq!(parse_uci_int("99999999999999999999999"), Some(u64::MAX));
        assert_eq!(parse_uci_int(""), None);
        assert_eq!(parse_uci_int("-"), None);
        assert_eq!(parse_uci_int("12ms"), None);
        assert_eq!(parse_uci_int("+3"), None);
    }

    #[test]
    fn go_with_negative_clock_keeps_the_time_control() {
        match parse_command("go wtime -5 btime -120 winc -1") {
            UciCommand::Go(p) => {
                assert_eq!((p.wtime, p.btime, p.winc), (Some(0), Some(0), Some(0)));
                assert!(!p.infinite);
            }
            _ => panic!("expected Go"),
        }
    }

    #[test]
    fn go_depth_saturates_instead_of_being_dropped() {
        match parse_command("go depth 300") {
            UciCommand::Go(p) => assert_eq!(p.depth, Some(u8::MAX)),
            _ => panic!("expected Go"),
        }
    }

    #[test]
    fn move_overhead_is_clamped_to_the_advertised_range() {
        assert_eq!(clamp_overhead_ms(0), 0);
        assert_eq!(clamp_overhead_ms(99_999), OVERHEAD_MAX_MS);
        assert_eq!(clamp_overhead_ms(25), 25);
    }

    #[test]
    fn the_uci_reply_advertises_overhead_and_clear_hash() {
        let id = format_uci_id();
        assert!(
            id.contains("option name Move Overhead type spin default 10 min 0 max 5000"),
            "{id}"
        );
        assert!(id.contains("option name Clear Hash type button"), "{id}");
    }

    #[test]
    fn info_lines_carry_hashfull() {
        let mut result = crate::search::SearchResult {
            depth: 5,
            ..Default::default()
        };
        result.stats.hashfull = 123;
        let line = format_info(&result, 50);
        assert!(line.contains(" hashfull 123 time 50"), "{line}");
    }

    #[test]
    fn hash_is_clamped_to_the_advertised_range() {
        assert_eq!(clamp_hash_mb(0), HASH_MIN_MB);
        assert_eq!(clamp_hash_mb(100_000_000), HASH_MAX_MB);
        assert_eq!(clamp_hash_mb(128), 128);
    }

    #[test]
    fn test_parse_uci() {
        match parse_command("uci") {
            UciCommand::Uci => {}
            _ => panic!("Expected Uci command"),
        }
    }

    #[test]
    fn test_parse_isready() {
        match parse_command("isready") {
            UciCommand::IsReady => {}
            _ => panic!("Expected IsReady command"),
        }
    }

    #[test]
    fn test_parse_position_startpos() {
        match parse_command("position startpos") {
            UciCommand::Position { fen, moves } => {
                assert!(fen.is_none());
                assert!(moves.is_empty());
            }
            _ => panic!("Expected Position command"),
        }
    }

    #[test]
    fn test_parse_position_startpos_moves() {
        match parse_command("position startpos moves e2e4 e7e5") {
            UciCommand::Position { fen, moves } => {
                assert!(fen.is_none());
                assert_eq!(moves, vec!["e2e4", "e7e5"]);
            }
            _ => panic!("Expected Position command"),
        }
    }

    #[test]
    fn test_parse_position_fen() {
        match parse_command(
            "position fen rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
        ) {
            UciCommand::Position { fen, moves } => {
                assert_eq!(
                    fen,
                    Some("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1".to_string())
                );
                assert!(moves.is_empty());
            }
            _ => panic!("Expected Position command"),
        }
    }

    fn go(line: &str) -> GoParams {
        match parse_command(line) {
            UciCommand::Go(params) => params,
            _ => panic!("expected go"),
        }
    }

    #[test]
    fn a_keyword_is_never_taken_as_another_keywords_value() {
        let p = go("go wtime depth 5");
        assert_eq!((p.wtime, p.depth), (None, Some(5)));
        assert_eq!(p.errors, vec!["go: wtime needs a value".to_string()]);
        let p = go("go movetime");
        assert_eq!(p.movetime, None);
        assert_eq!(p.errors.len(), 1);
        let p = go("go wtime 1000 btime 900 winc 10 binc 10 movestogo 20 infinite");
        assert_eq!(
            (p.wtime, p.btime, p.winc, p.binc, p.movestogo),
            (Some(1000), Some(900), Some(10), Some(10), Some(20))
        );
        assert!(p.infinite && p.errors.is_empty());
    }

    #[test]
    fn movestogo_zero_is_dropped_and_reported() {
        let p = go("go movestogo 0 wtime 1000 btime 1000");
        assert_eq!((p.movestogo, p.wtime), (None, Some(1000)));
        assert_eq!(p.errors, vec!["go: movestogo 0 ignored".to_string()]);
    }

    #[test]
    fn negative_values_still_read_as_zero() {
        let p = go("go wtime -5 btime -5 winc -1");
        assert_eq!((p.wtime, p.btime, p.winc), (Some(0), Some(0), Some(0)));
        assert!(p.errors.is_empty());
    }

    #[test]
    fn test_parse_go_depth() {
        match parse_command("go depth 10") {
            UciCommand::Go(params) => {
                assert_eq!(params.depth, Some(10));
                assert!(!params.infinite);
            }
            _ => panic!("Expected Go command"),
        }
    }

    #[test]
    fn test_parse_go_time() {
        match parse_command("go wtime 300000 btime 300000 winc 2000 binc 2000") {
            UciCommand::Go(params) => {
                assert_eq!(params.wtime, Some(300000));
                assert_eq!(params.btime, Some(300000));
                assert_eq!(params.winc, Some(2000));
                assert_eq!(params.binc, Some(2000));
            }
            _ => panic!("Expected Go command"),
        }
    }

    #[test]
    fn test_parse_go_infinite() {
        match parse_command("go infinite") {
            UciCommand::Go(params) => {
                assert!(params.infinite);
            }
            _ => panic!("Expected Go command"),
        }
    }

    #[test]
    fn test_parse_setoption() {
        match parse_command("setoption name Hash value 128") {
            UciCommand::SetOption { name, value } => {
                assert_eq!(name, "Hash");
                assert_eq!(value, Some("128".to_string()));
            }
            _ => panic!("Expected SetOption command"),
        }
    }

    #[test]
    fn test_parse_setoption_keeps_value_text_verbatim() {
        match parse_command("setoption name BookFile value /my  books/value  one.bin") {
            UciCommand::SetOption { name, value } => {
                assert_eq!(name, "BookFile");
                assert_eq!(value.as_deref(), Some("/my  books/value  one.bin"));
            }
            _ => panic!("Expected SetOption command"),
        }
        match parse_command("setoption name Move   Overhead value 50") {
            UciCommand::SetOption { name, value } => {
                assert_eq!(name, "Move Overhead");
                assert_eq!(value.as_deref(), Some("50"));
            }
            _ => panic!("Expected SetOption command"),
        }
        match parse_command("setoption name Clear Hash") {
            UciCommand::SetOption { name, value } => {
                assert_eq!((name.as_str(), value), ("Clear Hash", None));
            }
            _ => panic!("Expected SetOption command"),
        }
        assert!(matches!(
            parse_command("setoption nameless"),
            UciCommand::Unknown(_)
        ));
    }

    #[test]
    fn test_format_uci_id() {
        let id = format_uci_id();
        assert!(id.contains("id name Lemonate"));
        assert!(id.contains("id author Toby"));
        assert!(id.contains("uciok"));
    }

    #[test]
    fn test_format_uci_id_advertises_threads() {
        let id = format_uci_id();
        assert!(
            id.contains("option name Threads type spin default 1 min 1 max 256"),
            "UCI id must advertise the Threads option, got:\n{}",
            id
        );
        // Pre-existing options keep their exact format.
        assert!(id.contains("option name Hash type spin default 64 min 1 max 4096"));
    }

    #[test]
    fn test_parse_uci_move_malformed_no_panic() {
        use crate::Board;
        let board = Board::starting_position();
        let legal = board.generate_legal_moves();

        // Rank 0 / digit files previously caused arithmetic underflow.
        for bad in ["e0e4", "e9e4", "1111", "xxxx", "e2", "", "i2i4", "e2e9"] {
            assert!(
                parse_uci_move(bad, &legal).is_none(),
                "{:?} should not parse",
                bad
            );
        }

        assert!(parse_uci_move("e2e4", &legal).is_some());
    }

    #[test]
    fn resolve_uci_move_matches_parse_uci_move_everywhere() {
        // Every from/to pair, with no suffix, a promotion suffix, and a junk
        // suffix, on positions exercising castling, en passant and
        // promotions: resolving against the board must give exactly the
        // move parse_uci_move finds in the legal list (or both None).
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", // castling both sides
            "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
            "4k3/8/8/3Pp3/8/8/8/4K3 w - e6 0 1", // en passant d5e6
            "1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1",  // promotions a7a8, a7b8
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        ];
        let squares: Vec<String> = (0..64u8)
            .map(|i| format!("{}{}", (b'a' + i % 8) as char, (b'1' + i / 8) as char))
            .collect();
        let mut scratch = Vec::new();
        for fen in fens {
            let mut board = Board::from_fen(fen).unwrap();
            let legal = board.generate_legal_moves();
            for from in &squares {
                for to in &squares {
                    for suffix in ["", "q", "x", "Q"] {
                        let s = format!("{from}{to}{suffix}");
                        assert_eq!(
                            resolve_uci_move(&mut board, &s, &mut scratch),
                            parse_uci_move(&s, &legal),
                            "{s} on {fen}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn chess960_notation_writes_castling_as_the_king_taking_its_rook() {
        // King d1, rooks a1 and g1: castling lands the king on c1 or g1.
        let board = Board::from_fen("3k4/8/8/8/8/8/8/R2K2R1 w GA - 0 1").unwrap();
        let castles: Vec<Move> = board
            .generate_legal_moves()
            .into_iter()
            .filter(|m| m.move_type == MoveType::Castle)
            .collect();
        assert_eq!(castles.len(), 2);
        let mut chess960 = NOTATION_960;
        for (i, (color, kingside)) in [
            (Color::White, true),
            (Color::White, false),
            (Color::Black, true),
            (Color::Black, false),
        ]
        .into_iter()
        .enumerate()
        {
            let file = board.castle_rook_file(color, kingside).unwrap_or(NO_ROOK);
            chess960 |= u64::from(file) << (8 * i);
        }
        let written = |notation| {
            let mut v: Vec<String> = castles
                .iter()
                .map(|m| move_to_uci_in(m, notation))
                .collect();
            v.sort();
            v
        };
        assert_eq!(written(0), ["d1c1", "d1g1"]);
        assert_eq!(written(chess960), ["d1a1", "d1g1"]);
        // The king's ordinary step to c1 is not castling and is written as it is.
        let step = board
            .generate_legal_moves()
            .into_iter()
            .find(|m| m.move_type == MoveType::Normal && move_to_uci_in(m, 0) == "d1c1")
            .unwrap();
        assert_eq!(move_to_uci_in(&step, chess960), "d1c1");
    }

    #[test]
    fn chess960_resolution_reads_the_king_taking_its_rook() {
        let mut board = Board::from_fen("3k4/8/8/8/8/8/8/R2K2R1 w GA - 0 1").unwrap();
        let mut scratch = Vec::new();
        let queen_side = resolve_uci_move_in(&mut board, "d1a1", &mut scratch, true).unwrap();
        assert_eq!(queen_side.move_type, MoveType::Castle);
        assert_eq!(move_to_uci_in(&queen_side, 0), "d1c1");
        let king_side = resolve_uci_move_in(&mut board, "d1g1", &mut scratch, true).unwrap();
        assert_eq!(
            (king_side.move_type, king_side.to.file()),
            (MoveType::Castle, 6)
        );
        // The king's step to c1 is an ordinary move; the standard two-square form is not castling
        // here (the king is on d1, not e1).
        let step = resolve_uci_move_in(&mut board, "d1c1", &mut scratch, true).unwrap();
        assert_eq!(step.move_type, MoveType::Normal);
        assert_eq!(
            resolve_uci_move_in(&mut board, "d1f1", &mut scratch, false),
            None
        );
        // In the standard notation, castling is not the king taking the rook.
        assert_eq!(
            resolve_uci_move_in(&mut board, "d1a1", &mut scratch, false),
            None
        );
        assert_eq!(
            resolve_uci_move_in(&mut board, "d1g1", &mut scratch, false),
            None
        );
    }

    #[test]
    fn uci_moves_are_case_insensitive_without_allocating() {
        let mut board = Board::starting_position();
        let mut scratch = Vec::new();
        let e4 = resolve_uci_move(&mut board, "E2E4", &mut scratch).unwrap();
        assert_eq!(move_to_uci(&e4), "e2e4");
        // Trusted whitespace around the move is accepted, as before.
        assert_eq!(
            resolve_uci_move(&mut board, "  e2e4\t", &mut scratch),
            Some(e4)
        );
        assert_eq!(resolve_uci_move(&mut board, "e2e", &mut scratch), None);
    }
}
