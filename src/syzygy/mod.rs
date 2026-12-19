//! Syzygy endgame tablebase probing (WDL and DTZ), std only.
//!
//! The file format code ([`table`]) and the probing logic below are a port of Fathom's
//! `tbprobe.c` (MIT; copyright Ronald de Man, basil00 and Jon Dart; licence text in
//! `src/syzygy/LICENSE-Fathom`). Move generation, make/unmake and legality come from
//! lemonate's own board. Files are memory-mapped through a small `extern "C"` shim
//! ([`mmap`]).
//!
//! Values are from the side to move's point of view:
//! - WDL: `-2` loss, `-1` loss that the 50-move rule saves (blessed loss), `0` draw, `1` win
//!   that the 50-move rule spoils (cursed win), `2` win.
//! - DTZ: plies to the next capture or pawn move with best play (the 50-move counter at 0),
//!   signed like WDL; above 100 in absolute value for cursed wins and blessed losses. As in
//!   every Syzygy prober, a value can be one ply too large (see [`Tablebase::probe_dtz`]).

mod mmap;
mod table;
mod tables;

use std::cell::RefCell;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::path::{Path, PathBuf};

use crate::board::{Board, Move, MoveType};
use crate::types::castling::CastlingRights;
use crate::types::{Color, PieceType};
use table::{Indices, Kind, Layout, Lookup, Side, Table};

/// Default and largest UCI `SyzygyProbeLimit`: probe positions with up to this many pieces.
pub const PROBE_LIMIT_DEFAULT: u32 = 7;

/// What the search needs to probe: the tables and the piece limit (UCI `SyzygyProbeLimit`).
#[derive(Clone)]
pub struct SyzygyConfig {
    pub tablebase: std::sync::Arc<Tablebase>,
    pub probe_limit: u32,
}

impl SyzygyConfig {
    /// Most pieces (kings included) a position may have to be probed.
    pub fn max_pieces(&self) -> u32 {
        self.probe_limit.min(self.tablebase.max_pieces())
    }
}

impl std::fmt::Debug for SyzygyConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SyzygyConfig")
            .field("tables", &self.tablebase.wdl_count())
            .field("probe_limit", &self.probe_limit)
            .finish()
    }
}

/// WDL value to the DTZ value of a position whose best move zeroes the 50-move counter.
const WDL_TO_DTZ: [i32; 5] = [-1, -101, 0, 101, 1];

/// The non-king piece types in file-name order.
const NAME_ORDER: [(char, PieceType); 5] = [
    ('Q', PieceType::Queen),
    ('R', PieceType::Rook),
    ('B', PieceType::Bishop),
    ('N', PieceType::Knight),
    ('P', PieceType::Pawn),
];

/// Largest tables looked for on disk.
const MAX_LOADED_PIECES: usize = 6;

/// Material signature: 4 bits per (colour, non-king piece type).
fn material_key(counts: &[[u8; 5]; 2]) -> u64 {
    let mut key = 0u64;
    for (c, side) in counts.iter().enumerate() {
        for (pt, &n) in side.iter().enumerate() {
            key |= (n as u64) << (4 * (c * 5 + pt));
        }
    }
    key
}

fn board_counts(board: &Board) -> [[u8; 5]; 2] {
    let mut counts = [[0u8; 5]; 2];
    for (c, color) in [Color::White, Color::Black].into_iter().enumerate() {
        for (i, pt) in [
            PieceType::Pawn,
            PieceType::Knight,
            PieceType::Bishop,
            PieceType::Rook,
            PieceType::Queen,
        ]
        .into_iter()
        .enumerate()
        {
            counts[c][i] = board.piece_bitboard(color, pt).count_pieces() as u8;
        }
    }
    counts
}

/// Identity hasher for material keys (already well spread, and never attacker-chosen).
#[derive(Default)]
struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0.wrapping_mul(0x9E37_79B9_7F4A_7C15)
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 << 8) | b as u64;
        }
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = n;
    }
}

/// One material combination: its WDL table and, if present, its DTZ table.
struct Entry {
    layout: Layout,
    /// Material key with the name's first side as white.
    key: u64,
    symmetric: bool,
    wdl: Table,
    dtz: Option<Table>,
}

/// A set of loaded Syzygy tables. Probing is read-only and safe from any number of threads.
pub struct Tablebase {
    entries: Vec<Entry>,
    by_key: HashMap<u64, usize, BuildHasherDefault<KeyHasher>>,
    indices: Box<Indices>,
    max_pieces: u32,
    dtz_count: usize,
}

thread_local! {
    /// Move lists for the recursive probes, reused so probing in search does not allocate.
    static MOVE_BUFS: RefCell<Vec<Vec<Move>>> = const { RefCell::new(Vec::new()) };
}

fn take_buf() -> Vec<Move> {
    MOVE_BUFS
        .with(|b| b.borrow_mut().pop())
        .unwrap_or_else(|| Vec::with_capacity(64))
}

fn give_buf(mut buf: Vec<Move>) {
    buf.clear();
    MOVE_BUFS.with(|b| b.borrow_mut().push(buf));
}

/// Legal moves of `board` into a pooled buffer.
fn legal_moves(board: &mut Board) -> Vec<Move> {
    let mut buf = take_buf();
    board.generate_legal_moves_into(&mut buf);
    buf
}

/// Legal captures (including capturing promotions and en passant) into a pooled buffer.
fn legal_captures(board: &mut Board) -> Vec<Move> {
    let mut buf = take_buf();
    board.generate_legal_tacticals_into(&mut buf);
    buf.retain(|m| m.captured.is_some());
    buf
}

fn is_mate(board: &mut Board) -> bool {
    if !board.is_in_check() {
        return false;
    }
    let moves = legal_moves(board);
    let mate = moves.is_empty();
    give_buf(moves);
    mate
}

/// Every name `K<white>vK<black>` with up to `max` pieces, white's half at least black's.
fn candidate_names(max: usize) -> Vec<String> {
    fn multisets(n: usize, from: usize, cur: &mut String, out: &mut Vec<String>) {
        if n == 0 {
            out.push(cur.clone());
            return;
        }
        for (i, &(c, _)) in NAME_ORDER.iter().enumerate().skip(from) {
            cur.push(c);
            multisets(n - 1, i, cur, out);
            cur.pop();
        }
    }
    let mut sides: Vec<Vec<String>> = Vec::new();
    for n in 0..=max - 2 {
        let mut out = Vec::new();
        multisets(n, 0, &mut String::new(), &mut out);
        sides.push(out);
    }
    let mut names = Vec::new();
    for w in 1..=max - 2 {
        for b in 0..=w.min(max - 2 - w) {
            for ws in &sides[w] {
                for bs in &sides[b] {
                    // Equal piece counts: the stronger side (Q, R, B, N, P order) comes first.
                    if w == b && order_key(ws) > order_key(bs) {
                        continue;
                    }
                    names.push(format!("K{ws}vK{bs}"));
                }
            }
        }
    }
    names
}

fn order_key(side: &str) -> Vec<usize> {
    side.chars()
        .map(|c| NAME_ORDER.iter().position(|(n, _)| *n == c).unwrap_or(0))
        .collect()
}

fn parse_name(name: &str) -> Option<[[u8; 5]; 2]> {
    let (w, b) = name.split_once('v')?;
    let mut counts = [[0u8; 5]; 2];
    for (side, part) in [w, b].into_iter().enumerate() {
        for ch in part.chars().skip(1) {
            let pt = NAME_ORDER.iter().find(|(c, _)| *c == ch)?.1;
            counts[side][pt as usize] += 1;
        }
    }
    Some(counts)
}

fn find_file(dirs: &[PathBuf], name: &str, ext: &str) -> Option<PathBuf> {
    dirs.iter()
        .map(|d| d.join(format!("{name}.{ext}")))
        .find(|p| p.is_file())
}

impl Tablebase {
    /// Load every table found in `paths`: directories separated by `:` (`;` on Windows), as
    /// UCI `SyzygyPath` gives them. Missing directories and unreadable files are skipped;
    /// [`Tablebase::wdl_count`] tells how many tables loaded.
    pub fn open(paths: &str) -> Self {
        let sep = if cfg!(windows) { ';' } else { ':' };
        let dirs: Vec<PathBuf> = paths
            .split(sep)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .filter(|p| p.is_dir())
            .collect();
        let mut tb = Self {
            entries: Vec::new(),
            by_key: HashMap::default(),
            indices: Indices::new(),
            max_pieces: 0,
            dtz_count: 0,
        };
        if dirs.is_empty() {
            return tb;
        }
        for name in candidate_names(MAX_LOADED_PIECES) {
            if let Some(wdl) = find_file(&dirs, &name, "rtbw") {
                let dtz = find_file(&dirs, &name, "rtbz");
                tb.add(&name, &wdl, dtz.as_deref());
            }
        }
        tb
    }

    fn add(&mut self, name: &str, wdl_path: &Path, dtz_path: Option<&Path>) {
        let Some(counts) = parse_name(name) else {
            return;
        };
        let key = material_key(&counts);
        let mirrored = material_key(&[counts[1], counts[0]]);
        if self.by_key.contains_key(&key) {
            return;
        }
        let num = 2 + counts.iter().flatten().map(|&n| n as usize).sum::<usize>();
        let (wp, bp) = (counts[0][0], counts[1][0]);
        let has_pawns = wp + bp > 0;
        let mut pawns = [wp, bp];
        if bp > 0 && (wp == 0 || wp > bp) {
            pawns.swap(0, 1);
        }
        // Unique pieces: the two kings plus every piece type a side has exactly one of.
        let unique = 2 + counts.iter().flatten().filter(|&&n| n == 1).count();
        let layout = Layout {
            num,
            has_pawns,
            kk_enc: !has_pawns && unique == 2,
            pawns,
        };
        let Some(wdl) = Table::open(wdl_path, Kind::Wdl, &layout, &self.indices) else {
            return;
        };
        let dtz = dtz_path.and_then(|p| Table::open(p, Kind::Dtz, &layout, &self.indices));
        self.dtz_count += dtz.is_some() as usize;
        self.max_pieces = self.max_pieces.max(num as u32);
        let index = self.entries.len();
        self.entries.push(Entry {
            layout,
            key,
            symmetric: key == mirrored,
            wdl,
            dtz,
        });
        self.by_key.insert(key, index);
        self.by_key.insert(mirrored, index);
    }

    /// Number of WDL tables loaded.
    pub fn wdl_count(&self) -> usize {
        self.entries.len()
    }

    /// Number of DTZ tables loaded.
    pub fn dtz_count(&self) -> usize {
        self.dtz_count
    }

    /// Pieces (kings included) in the largest loaded table; 0 when none loaded.
    pub fn max_pieces(&self) -> u32 {
        self.max_pieces
    }

    /// Whether `board` can be probed: few enough pieces and no castling rights.
    pub fn covers(&self, board: &Board) -> bool {
        board.all_pieces().count_pieces() <= self.max_pieces
            && board.castling_rights() == CastlingRights::none()
    }

    /// Look the position up in its table, ignoring en passant (`probe_table`).
    fn probe_table(&self, board: &Board, kind: Kind, wdl: i32) -> Option<Lookup> {
        let counts = board_counts(board);
        let key = material_key(&counts);
        if key == 0 {
            // KvK: no file, always a draw.
            return Some(Lookup::Value(0));
        }
        let entry = &self.entries[*self.by_key.get(&key)?];
        let white = board.side_to_move() == Color::White;
        let (flip, bside) = if entry.symmetric {
            (!white, false)
        } else {
            let flip = key != entry.key;
            (flip, white == flip)
        };
        let table = match kind {
            Kind::Wdl => &entry.wdl,
            Kind::Dtz => entry.dtz.as_ref()?,
        };
        let squares_of = |code: u8, mirror: usize, out: &mut [usize]| -> usize {
            let color = if code & 8 == 0 {
                Color::White
            } else {
                Color::Black
            };
            let pt = match code & 7 {
                1 => PieceType::Pawn,
                2 => PieceType::Knight,
                3 => PieceType::Bishop,
                4 => PieceType::Rook,
                5 => PieceType::Queen,
                _ => PieceType::King,
            };
            let mut n = 0;
            for sq in board.piece_bitboard(color, pt) {
                if n < out.len() {
                    out[n] = sq.index() ^ mirror;
                }
                n += 1;
            }
            n
        };
        table.probe(
            &self.indices,
            &entry.layout,
            Side {
                flip,
                bside,
                symmetric: entry.symmetric,
            },
            wdl,
            &squares_of,
        )
    }

    fn probe_wdl_table(&self, board: &Board) -> Option<i32> {
        match self.probe_table(board, Kind::Wdl, 0)? {
            Lookup::Value(v) => Some(v),
            Lookup::OtherSide => None,
        }
    }

    /// Alpha-beta over captures only (`probe_ab`); the position has no en passant square.
    fn probe_ab(&self, board: &mut Board, mut alpha: i32, beta: i32) -> Option<i32> {
        let caps = legal_captures(board);
        let mut result = None;
        let mut cut = false;
        for &mv in &caps {
            let undo = board.do_move(mv);
            let v = self.probe_ab(board, -beta, -alpha).map(|v| -v);
            board.undo_move(mv, undo);
            let Some(v) = v else {
                give_buf(caps);
                return None;
            };
            if v > alpha {
                if v >= beta {
                    result = Some(v);
                    cut = true;
                    break;
                }
                alpha = v;
            }
        }
        give_buf(caps);
        if cut {
            return result;
        }
        let v = self.probe_wdl_table(board)?;
        Some(alpha.max(v))
    }

    /// WDL with captures resolved (`probe_wdl`). The flag is true when the value comes from a
    /// capture (or is a win reached by one), which [`Tablebase::dtz_inner`] needs.
    fn wdl_inner(&self, board: &mut Board) -> Option<(i32, bool)> {
        let caps = legal_captures(board);
        let mut best_cap = -3;
        let mut best_ep = -3;
        for &mv in &caps {
            let undo = board.do_move(mv);
            let v = self.probe_ab(board, -2, -best_cap).map(|v| -v);
            board.undo_move(mv, undo);
            let Some(v) = v else {
                give_buf(caps);
                return None;
            };
            if v > best_cap {
                if v == 2 {
                    give_buf(caps);
                    return Some((2, true));
                }
                if mv.move_type != MoveType::EnPassant {
                    best_cap = v;
                } else if v > best_ep {
                    best_ep = v;
                }
            }
        }
        give_buf(caps);

        let v = self.probe_wdl_table(board)?;

        if best_ep > best_cap {
            if best_ep > v {
                return Some((best_ep, true));
            }
            best_cap = best_ep;
        }
        if best_cap >= v {
            return Some((best_cap, best_cap > 0));
        }
        // The table's value assumes no en passant: if en passant is the only legal move the
        // table sees a stalemate (0) where the capture decides.
        if best_ep > -3 && v == 0 {
            let moves = legal_moves(board);
            let only_ep = moves.iter().all(|m| m.move_type == MoveType::EnPassant);
            give_buf(moves);
            if only_ep && !board.is_in_check() {
                return Some((best_ep, true));
            }
        }
        Some((v, false))
    }

    /// DTZ (`probe_dtz`).
    fn dtz_inner(&self, board: &mut Board) -> Option<i32> {
        let (wdl, by_capture) = self.wdl_inner(board)?;
        if wdl == 0 {
            return Some(0);
        }
        if by_capture {
            return Some(WDL_TO_DTZ[(wdl + 2) as usize]);
        }

        let moves = legal_moves(board);
        let result = self.dtz_with_moves(board, wdl, &moves);
        give_buf(moves);
        result
    }

    fn dtz_with_moves(&self, board: &mut Board, wdl: i32, moves: &[Move]) -> Option<i32> {
        // A win with a winning pawn move: DTZ 1 (or 101).
        if wdl > 0 {
            for &mv in moves {
                if mv.piece.piece_type != PieceType::Pawn || mv.captured.is_some() {
                    continue;
                }
                let undo = board.do_move(mv);
                let v = self.wdl_inner(board).map(|(v, _)| -v);
                board.undo_move(mv, undo);
                if v? == wdl {
                    return Some(WDL_TO_DTZ[(wdl + 2) as usize]);
                }
            }
        }

        match self.probe_table(board, Kind::Dtz, wdl)? {
            Lookup::Value(dtz) => {
                let base = WDL_TO_DTZ[(wdl + 2) as usize];
                return Some(base + if wdl > 0 { dtz } else { -dtz });
            }
            Lookup::OtherSide => {}
        }

        // The table holds only the other side to move: one ply of search.
        let mut best = if wdl > 0 {
            i32::MAX
        } else {
            WDL_TO_DTZ[(wdl + 2) as usize]
        };
        for &mv in moves {
            if mv.captured.is_some() || mv.piece.piece_type == PieceType::Pawn {
                continue;
            }
            let undo = board.do_move(mv);
            let v = self.dtz_inner(board).map(|v| -v);
            let mate = v == Some(1) && is_mate(board);
            board.undo_move(mv, undo);
            let v = v?;
            if mate {
                best = 1;
            } else if wdl > 0 {
                if v > 0 && v + 1 < best {
                    best = v + 1;
                }
            } else if v - 1 < best {
                best = v - 1;
            }
        }
        Some(best)
    }

    /// WDL of `board` (side to move's view, `-2..=2`), or `None` when the position has
    /// castling rights, too many pieces, or a needed table is missing. The 50-move counter
    /// is taken as 0.
    pub fn probe_wdl(&self, board: &mut Board) -> Option<i32> {
        if !self.covers(board) {
            return None;
        }
        self.wdl_inner(board).map(|(v, _)| v)
    }

    /// DTZ of `board` (side to move's view), or `None` as for [`Tablebase::probe_wdl`] or when
    /// a DTZ table is missing. 0 for a draw, -1 when checkmated.
    ///
    /// As in every Syzygy prober, `n` can mean `n + 1` plies (same sign); only tables where
    /// it matters for the 50-move rule are exact. So a win is certain when
    /// `dtz + halfmove clock <= 99`.
    pub fn probe_dtz(&self, board: &mut Board) -> Option<i32> {
        if !self.covers(board) {
            return None;
        }
        self.dtz_inner(board)
    }

    /// Rank the legal root moves by DTZ (`root_probe_dtz`), counting the 50-move rule from
    /// `board`'s halfmove clock: higher is better. Winning moves that keep the win within the
    /// 50-move rule share rank 1000 unless `has_repeated` (then the shortest DTZ ranks
    /// highest); losing moves that cannot be saved share -1000. `None` if any probe fails.
    pub fn rank_root_moves_dtz(
        &self,
        board: &mut Board,
        has_repeated: bool,
    ) -> Option<Vec<(Move, i32)>> {
        if !self.covers(board) {
            return None;
        }
        let cnt50 = board.halfmove_clock() as i32;
        let moves = legal_moves(board);
        let mut ranked = Vec::with_capacity(moves.len());
        for &mv in &moves {
            let undo = board.do_move(mv);
            let v = if board.halfmove_clock() == 0 {
                self.wdl_inner(board)
                    .map(|(v, _)| WDL_TO_DTZ[(2 - v) as usize])
            } else {
                self.dtz_inner(board).map(|v| {
                    let v = -v;
                    v + v.signum()
                })
            };
            let v = v.map(|v| if v == 2 && is_mate(board) { 1 } else { v });
            board.undo_move(mv, undo);
            let Some(v) = v else {
                give_buf(moves);
                return None;
            };
            let rank = if v > 0 {
                if v + cnt50 <= 99 && !has_repeated {
                    1000
                } else {
                    1000 - (v + cnt50)
                }
            } else if v < 0 {
                if -v * 2 + cnt50 < 100 {
                    -1000
                } else {
                    -1000 + (-v + cnt50)
                }
            } else {
                0
            };
            ranked.push((mv, rank));
        }
        give_buf(moves);
        Some(ranked)
    }

    /// Rank the legal root moves by WDL alone (`root_probe_wdl`), for when DTZ tables are
    /// missing: 1000 win, 899 cursed win, 0 draw, -899 blessed loss, -1000 loss.
    pub fn rank_root_moves_wdl(&self, board: &mut Board) -> Option<Vec<(Move, i32)>> {
        const WDL_TO_RANK: [i32; 5] = [-1000, -899, 0, 899, 1000];
        if !self.covers(board) {
            return None;
        }
        let moves = legal_moves(board);
        let mut ranked = Vec::with_capacity(moves.len());
        for &mv in &moves {
            let undo = board.do_move(mv);
            let v = self.wdl_inner(board).map(|(v, _)| -v);
            board.undo_move(mv, undo);
            let Some(v) = v else {
                give_buf(moves);
                return None;
            };
            ranked.push((mv, WDL_TO_RANK[(v + 2) as usize]));
        }
        give_buf(moves);
        Some(ranked)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn candidate_names_cover_three_to_five_pieces() {
        let names = candidate_names(5);
        // The 3-4-5 Syzygy set has 145 WDL tables (KvK has no file).
        assert_eq!(names.len(), 145);
        for n in [
            "KQvK", "KPvK", "KRvKN", "KQRvK", "KPPvKP", "KBNvK", "KRPvKR",
        ] {
            assert!(names.iter().any(|x| x == n), "{n} missing");
        }
    }

    #[test]
    fn material_keys_tell_the_colours_apart() {
        let kqvkr = parse_name("KQvKR").unwrap();
        let mirrored = [kqvkr[1], kqvkr[0]];
        assert_ne!(material_key(&kqvkr), material_key(&mirrored));
        let sym = parse_name("KRvKR").unwrap();
        assert_eq!(material_key(&sym), material_key(&[sym[1], sym[0]]));
    }

    #[test]
    fn an_empty_path_loads_nothing() {
        let tb = Tablebase::open("");
        assert_eq!(tb.wdl_count(), 0);
        assert_eq!(tb.max_pieces(), 0);
        let mut board = Board::from_fen("8/8/8/8/8/2k5/8/K6Q w - - 0 1").unwrap();
        assert_eq!(tb.probe_wdl(&mut board), None);
    }
}
