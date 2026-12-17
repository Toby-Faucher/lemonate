//! Opening Book Support
//!
//! This module provides Polyglot (.bin) opening book support for the Lemonate
//! chess engine. Polyglot is the de facto standard format for chess opening books,
//! providing access to a large ecosystem of pre-built books.
//!
//! # Usage
//!
//! ```ignore
//! use lemonate::book::{BookManager, polyglot_hash};
//!
//! let mut manager = BookManager::new();
//! manager.load("path/to/book.bin")?;
//!
//! // Probe for a book move
//! if let Some(mv) = manager.probe(&board) {
//!     println!("Book move: {:?}", mv);
//! }
//! ```

mod polyglot_hash;

pub use polyglot_hash::polyglot_hash;

use crate::board::{Board, Move, MoveType};
use crate::types::{Color, Piece, PieceType, Square};
use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

/// A single entry from a Polyglot opening book.
///
/// `#[repr(C)]` pins the field order, so a loaded file can be read straight
/// into a `Vec<BookEntry>` and byte-swapped in place (see [`BookManager::load`]).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BookEntry {
    /// Polyglot Zobrist hash of the position
    pub key: u64,
    /// Encoded move (Polyglot format)
    pub raw_move: u16,
    /// Move weight (higher = more frequently played)
    pub weight: u16,
    /// Learn data (usually unused)
    pub learn: u32,
}

/// Move selection strategy when multiple book moves exist.
#[derive(Clone, Copy, Debug, Default)]
pub enum BookMoveSelection {
    /// Select randomly weighted by move weight (default)
    #[default]
    WeightedRandom,
    /// Always select the move with highest weight
    Best,
    /// Select uniformly at random among all book moves
    UniformRandom,
}

/// Manager for Polyglot opening books.
pub struct BookManager {
    /// Sorted list of book entries (sorted by key for binary search)
    entries: Vec<BookEntry>,
    /// Move selection strategy
    pub selection: BookMoveSelection,
}

impl Default for BookManager {
    fn default() -> Self {
        Self::new()
    }
}

impl BookManager {
    /// Create a new empty BookManager.
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            selection: BookMoveSelection::default(),
        }
    }

    /// Largest book accepted, in bytes (4M entries). The file is read whole, so a mistyped path
    /// to a huge file must not exhaust memory.
    pub const MAX_BOOK_BYTES: u64 = 64 * 1024 * 1024;

    /// Load a Polyglot opening book from the given path.
    pub fn load<P: AsRef<Path>>(&mut self, path: P) -> io::Result<()> {
        let mut file = File::open(path)?;
        let len = file.metadata()?.len();
        if len > Self::MAX_BOOK_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("file is {len} bytes; the limit is {}", Self::MAX_BOOK_BYTES),
            ));
        }
        if len % 16 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "size {len} is not a multiple of 16 bytes (truncated or not a Polyglot book)"
                ),
            ));
        }
        // Read the file straight into the entries vec (one allocation, no
        // intermediate byte buffer and no per-entry copy), then swap each
        // big-endian field to native order in place. On a big-endian target
        // the file order already is native order.
        let n = (len / 16) as usize;
        // Zero-filled first: a `&mut [u8]` over uninitialised memory is undefined behaviour,
        // whatever the reader does with it. The memset is cheap next to the read.
        let mut entries = vec![
            BookEntry {
                key: 0,
                raw_move: 0,
                weight: 0,
                learn: 0
            };
            n
        ];
        // SAFETY: the vec holds `n` initialised BookEntry values, `n * 16 == len` bytes, with
        // no padding (`#[repr(C)]`, 8+2+2+4 = 16 bytes, asserted below), and every bit pattern
        // is a valid BookEntry (all fields are integers), so viewing them as bytes and writing
        // any bytes into them is sound.
        const _: () = assert!(std::mem::size_of::<BookEntry>() == 16);
        let bytes: &mut [u8] = unsafe {
            std::slice::from_raw_parts_mut(entries.as_mut_ptr() as *mut u8, len as usize)
        };
        file.read_exact(bytes)?;
        #[cfg(target_endian = "little")]
        for e in &mut entries {
            e.key = e.key.swap_bytes();
            e.raw_move = e.raw_move.swap_bytes();
            e.weight = e.weight.swap_bytes();
            e.learn = e.learn.swap_bytes();
        }

        // Sort by key for binary search. Books in the wild are already
        // sorted; only pay for the sort when they are not. The stable sort
        // keeps the file order among entries that share a key, as before.
        if !entries.windows(2).all(|w| w[0].key <= w[1].key) {
            entries.sort_by_key(|e| e.key);
        }
        self.entries = entries;

        Ok(())
    }

    /// Returns true if a book is loaded and has entries.
    pub fn is_loaded(&self) -> bool {
        !self.entries.is_empty()
    }

    /// Returns the number of entries in the loaded book.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns true if no book is loaded.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The entries matching `board`'s position, as a slice of the loaded
    /// book (entries for one position are contiguous after sorting). No
    /// allocation: the common probe paths work on this directly.
    fn matching_entries(&self, board: &Board) -> &[BookEntry] {
        if self.entries.is_empty() {
            return &[];
        }
        let key = polyglot_hash(board);
        // First entry with this key, then the (short) run of equal keys.
        let start = self.entries.partition_point(|e| e.key < key);
        let mut end = start;
        while end < self.entries.len() && self.entries[end].key == key {
            end += 1;
        }
        &self.entries[start..end]
    }

    /// Find all book entries matching the given position.
    pub fn probe_entries(&self, board: &Board) -> Vec<BookEntry> {
        self.matching_entries(board).to_vec()
    }

    /// Probe the book and return a move if found.
    ///
    /// The move is selected based on the current `selection` strategy.
    /// Returns `None` if no book move is found for the position.
    pub fn probe(&self, board: &Board) -> Option<Move> {
        let entries = self.matching_entries(board);
        if entries.is_empty() {
            return None;
        }

        let entry = match self.selection {
            BookMoveSelection::Best => entries.iter().max_by_key(|e| e.weight).copied(),
            BookMoveSelection::WeightedRandom => weighted_random_select(entries),
            BookMoveSelection::UniformRandom => uniform_random_select(entries),
        }?;

        decode_polyglot_move(entry.raw_move, board)
    }

    /// Probe and return all book moves with their weights.
    pub fn probe_all(&self, board: &Board) -> Vec<(Move, u16)> {
        let entries = self.matching_entries(board);
        let mut moves = Vec::with_capacity(entries.len());

        for &entry in entries {
            if let Some(mv) = decode_polyglot_move(entry.raw_move, board) {
                moves.push((mv, entry.weight));
            }
        }

        // Sort by weight descending
        moves.sort_by_key(|&(_, weight)| std::cmp::Reverse(weight));
        moves
    }
}

/// Decode a Polyglot move encoding into a Move.
///
/// Polyglot move encoding:
/// - bits 0-2: to file
/// - bits 3-5: to rank
/// - bits 6-8: from file
/// - bits 9-11: from rank
/// - bits 12-14: promotion piece (0=none, 1=knight, 2=bishop, 3=rook, 4=queen)
fn decode_polyglot_move(raw: u16, board: &Board) -> Option<Move> {
    let to_file = (raw & 0x7) as u8;
    let to_rank = ((raw >> 3) & 0x7) as u8;
    let from_file = ((raw >> 6) & 0x7) as u8;
    let from_rank = ((raw >> 9) & 0x7) as u8;
    let promotion = ((raw >> 12) & 0x7) as u8;

    let from = Square::from_coords(from_file, from_rank);
    let to = Square::from_coords(to_file, to_rank);

    // Get the piece that's moving
    let piece = board.piece_at(from)?;
    let mut captured = board.piece_at(to);

    // Handle special case: Polyglot encodes castling as king captures rook
    // We need to detect this and convert to standard castling notation
    if piece.piece_type == PieceType::King {
        // Check if this looks like castling (king moving to rook square)
        let is_castling = match (board.side_to_move(), from_file, to_file) {
            // White castling: e1 to a1 (queenside) or e1 to h1 (kingside)
            (Color::White, 4, 0) if from_rank == 0 => true, // Queenside
            (Color::White, 4, 7) if from_rank == 0 => true, // Kingside
            // Black castling: e8 to a8 (queenside) or e8 to h8 (kingside)
            (Color::Black, 4, 0) if from_rank == 7 => true, // Queenside
            (Color::Black, 4, 7) if from_rank == 7 => true, // Kingside
            _ => false,
        };

        if is_castling {
            // Convert to standard castling notation (king moves 2 squares)
            let castle_to = if to_file == 0 {
                // Queenside: king goes to c-file
                Square::from_coords(2, from_rank)
            } else {
                // Kingside: king goes to g-file
                Square::from_coords(6, from_rank)
            };

            return Some(Move {
                from,
                to: castle_to,
                move_type: MoveType::Castle,
                piece,
                captured: None,
            });
        }
    }

    // Determine move type
    let move_type = if promotion > 0 {
        let promo_piece = match promotion {
            1 => PieceType::Knight,
            2 => PieceType::Bishop,
            3 => PieceType::Rook,
            4 => PieceType::Queen,
            _ => return None,
        };
        MoveType::Promotion(promo_piece)
    } else if piece.piece_type == PieceType::Pawn && board.en_passant_square() == Some(to) {
        // The captured pawn is beside the target square, not on it.
        captured = Some(Piece {
            piece_type: PieceType::Pawn,
            color: piece.color.opposite(),
        });
        MoveType::EnPassant
    } else if captured.is_some() {
        MoveType::Capture
    } else {
        MoveType::Normal
    };

    Some(Move {
        from,
        to,
        move_type,
        piece,
        captured,
    })
}

/// Select a random entry weighted by move weight.
fn weighted_random_select(entries: &[BookEntry]) -> Option<BookEntry> {
    if entries.is_empty() {
        return None;
    }

    let total_weight: u32 = entries.iter().map(|e| e.weight as u32).sum();
    if total_weight == 0 {
        // If all weights are 0, fall back to uniform random
        return uniform_random_select(entries);
    }

    // Simple PRNG using current time
    let seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64;
    let random = (seed ^ (seed >> 33)).wrapping_mul(0xff51afd7ed558ccd);
    let threshold = (random % total_weight as u64) as u32;

    let mut cumulative = 0u32;
    for entry in entries {
        cumulative += entry.weight as u32;
        if cumulative > threshold {
            return Some(*entry);
        }
    }

    Some(entries[entries.len() - 1])
}

/// Select a random entry uniformly.
fn uniform_random_select(entries: &[BookEntry]) -> Option<BookEntry> {
    if entries.is_empty() {
        return None;
    }

    let seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64;
    let random = (seed ^ (seed >> 33)).wrapping_mul(0xff51afd7ed558ccd);
    let idx = (random as usize) % entries.len();

    Some(entries[idx])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Path to the test opening book. `/bins` is git-ignored, so the file is absent on a
    /// fresh clone; the tests that need it skip instead of failing.
    const TEST_BOOK_PATH: &str = "bins/Perfect2021.bin";

    /// True when the book file is present; otherwise prints a skip notice.
    fn book_present() -> bool {
        let present = std::path::Path::new(TEST_BOOK_PATH).exists();
        if !present {
            eprintln!(
                "skipping: {} not found (git-ignored test data)",
                TEST_BOOK_PATH
            );
        }
        present
    }

    #[test]
    fn test_load_perfect2021_book() {
        if !book_present() {
            return;
        }
        let mut manager = BookManager::new();
        let result = manager.load(TEST_BOOK_PATH);
        assert!(result.is_ok(), "Failed to load book: {:?}", result.err());
        assert!(manager.is_loaded());
        assert!(!manager.is_empty());
        println!("Loaded {} book entries", manager.len());
    }

    #[test]
    fn test_probe_starting_position() {
        if !book_present() {
            return;
        }
        let mut manager = BookManager::new();
        manager.load(TEST_BOOK_PATH).expect("Failed to load book");

        let board = Board::starting_position();
        let entries = manager.probe_entries(&board);

        // The starting position should have multiple book moves
        assert!(!entries.is_empty(), "No book entries for starting position");
        println!("Found {} book entries for starting position", entries.len());

        // Get all moves with weights
        let moves = manager.probe_all(&board);
        assert!(!moves.is_empty());

        for (mv, weight) in &moves {
            println!(
                "  {}{} (weight: {})",
                mv.from.to_algebraic(),
                mv.to.to_algebraic(),
                weight
            );
        }
    }

    #[test]
    fn test_probe_after_e4() {
        if !book_present() {
            return;
        }
        let mut manager = BookManager::new();
        manager.load(TEST_BOOK_PATH).expect("Failed to load book");

        // Position after 1. e4
        let board =
            Board::from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1").unwrap();
        let moves = manager.probe_all(&board);

        assert!(!moves.is_empty(), "No book entries after 1. e4");
        println!("Book moves after 1. e4:");
        for (mv, weight) in &moves {
            println!(
                "  {}{} (weight: {})",
                mv.from.to_algebraic(),
                mv.to.to_algebraic(),
                weight
            );
        }
    }

    #[test]
    fn test_book_move_selection_best() {
        if !book_present() {
            return;
        }
        let mut manager = BookManager::new();
        manager.load(TEST_BOOK_PATH).expect("Failed to load book");
        manager.selection = BookMoveSelection::Best;

        let board = Board::starting_position();
        let mv = manager.probe(&board);
        assert!(
            mv.is_some(),
            "Should find a book move for starting position"
        );

        // When using Best selection, we should get the highest weight move
        let all_moves = manager.probe_all(&board);
        if let Some(best_move) = mv {
            // The best move should match the first in probe_all (which is sorted by weight)
            assert_eq!(best_move.from, all_moves[0].0.from);
            assert_eq!(best_move.to, all_moves[0].0.to);
        }
    }

    #[test]
    fn test_decode_polyglot_move_e2e4() {
        // e2e4: from e2 (file=4, rank=1), to e4 (file=4, rank=3)
        // raw = (0 << 12) | (1 << 9) | (4 << 6) | (3 << 3) | 4
        //     = 0 | 512 | 256 | 24 | 4 = 796
        let raw = 796u16;
        let board = Board::starting_position();
        let mv = decode_polyglot_move(raw, &board).unwrap();

        assert_eq!(mv.from.file(), 4); // e-file
        assert_eq!(mv.from.rank(), 1); // rank 2
        assert_eq!(mv.to.file(), 4); // e-file
        assert_eq!(mv.to.rank(), 3); // rank 4
        assert_eq!(mv.piece.piece_type, PieceType::Pawn);
    }

    #[test]
    fn test_decode_polyglot_move_d2d4() {
        // d2d4: from d2 (file=3, rank=1), to d4 (file=3, rank=3)
        // raw = (0 << 12) | (1 << 9) | (3 << 6) | (3 << 3) | 3
        //     = 0 | 512 | 192 | 24 | 3 = 731
        let raw = 731u16;
        let board = Board::starting_position();
        let mv = decode_polyglot_move(raw, &board).unwrap();

        assert_eq!(mv.from.file(), 3); // d-file
        assert_eq!(mv.from.rank(), 1); // rank 2
        assert_eq!(mv.to.file(), 3); // d-file
        assert_eq!(mv.to.rank(), 3); // rank 4
    }

    #[test]
    fn decoded_en_passant_removes_the_captured_pawn() {
        // e5xf6 en passant: from e5 (index 36) to f6 (index 45).
        let mut board =
            Board::from_fen("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3")
                .unwrap();
        let mv = decode_polyglot_move(poly_move(36, 45), &board).unwrap();
        assert_eq!(mv.move_type, MoveType::EnPassant);
        assert_eq!(
            mv.captured,
            Some(Piece {
                piece_type: PieceType::Pawn,
                color: Color::Black
            })
        );

        assert!(board.make_move(mv));
        let f5 = Square::from_coords(5, 4);
        assert_eq!(board.piece_at(f5), None, "the captured pawn stayed on f5");
        let after = Board::from_fen("rnbqkbnr/ppp1p1pp/5P2/3p4/8/8/PPPP1PPP/RNBQKBNR b KQkq - 0 3")
            .unwrap();
        assert_eq!(board.position_hash(), after.position_hash());
    }

    #[test]
    fn test_book_manager_new() {
        let manager = BookManager::new();
        assert!(manager.is_empty());
        assert_eq!(manager.len(), 0);
    }

    #[test]
    fn test_book_entry_decode() {
        // Test that raw bytes decode correctly
        let bytes: [u8; 16] = [
            0x46, 0x3B, 0x96, 0x18, 0x16, 0x91, 0xFC, 0x9C, // key (starting position)
            0x03, 0x1C, // move (e2e4 = 796)
            0x00, 0x64, // weight = 100
            0x00, 0x00, 0x00, 0x00, // learn = 0
        ];

        let entry = BookEntry {
            key: u64::from_be_bytes(bytes[0..8].try_into().unwrap()),
            raw_move: u16::from_be_bytes(bytes[8..10].try_into().unwrap()),
            weight: u16::from_be_bytes(bytes[10..12].try_into().unwrap()),
            learn: u32::from_be_bytes(bytes[12..16].try_into().unwrap()),
        };

        assert_eq!(entry.key, 0x463B96181691FC9C);
        assert_eq!(entry.raw_move, 796);
        assert_eq!(entry.weight, 100);
    }

    /// Write a small synthetic Polyglot book with known entries for the
    /// starting position and the position after 1. e4, in the given order.
    fn write_synthetic_book(path: &Path, order: &[(u64, u16, u16)]) {
        use std::io::Write;
        let mut f = std::fs::File::create(path).unwrap();
        for &(key, mv, w) in order {
            f.write_all(&key.to_be_bytes()).unwrap();
            f.write_all(&mv.to_be_bytes()).unwrap();
            f.write_all(&w.to_be_bytes()).unwrap();
            f.write_all(&0u32.to_be_bytes()).unwrap();
        }
    }

    fn poly_move(from: u16, to: u16) -> u16 {
        let (ff, fr) = (from % 8, from / 8);
        let (tf, tr) = (to % 8, to / 8);
        (fr << 9) | (ff << 6) | (tr << 3) | tf
    }

    #[test]
    fn sorted_and_shuffled_books_probe_identically() {
        // Same entries, one file sorted by key (as real books are) and one
        // shuffled: probing either must give the same moves and weights.
        let start = 0x463B_9618_1691_FC9Cu64;
        let after_e4 = 0x823C_9B50_FD11_4196u64;
        // (key, raw move, weight): e2e4/d2d4 from startpos, e7e5 after e4,
        // plus filler keys either side so the hits are not at the edges.
        let mut entries = vec![
            (0x0000_0000_0000_0001u64, poly_move(0, 8), 7u16),
            (start, poly_move(12, 28), 100),   // e2e4
            (start, poly_move(11, 27), 50),    // d2d4
            (start, poly_move(6, 21), 30),     // g1f3
            (after_e4, poly_move(52, 36), 80), // e7e5
            (0xFFFF_FFFF_FFFF_FFFFu64, poly_move(0, 8), 9),
        ];
        let sorted_path =
            std::env::temp_dir().join(format!("lemonate-book-sorted-{}.bin", std::process::id()));
        let shuffled_path =
            std::env::temp_dir().join(format!("lemonate-book-shuffled-{}.bin", std::process::id()));
        let mut shuffled = entries.clone();
        shuffled.reverse();
        entries.sort_by_key(|e| e.0);
        write_synthetic_book(&sorted_path, &entries);
        write_synthetic_book(&shuffled_path, &shuffled);

        let probe_all = |path: &Path| -> Vec<(String, u16)> {
            let mut m = BookManager::new();
            m.selection = BookMoveSelection::Best;
            m.load(path).unwrap();
            assert_eq!(m.len(), 6);
            let at_start: Vec<(String, u16)> = m
                .probe_all(&Board::starting_position())
                .iter()
                .map(|(mv, w)| {
                    (
                        format!("{}{}", mv.from.to_algebraic(), mv.to.to_algebraic()),
                        *w,
                    )
                })
                .collect();
            let after =
                Board::from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1")
                    .unwrap();
            let after_e4_moves: Vec<(String, u16)> = m
                .probe_all(&after)
                .iter()
                .map(|(mv, w)| {
                    (
                        format!("{}{}", mv.from.to_algebraic(), mv.to.to_algebraic()),
                        *w,
                    )
                })
                .collect();
            let best = m.probe(&Board::starting_position()).unwrap();
            let missing = Board::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
            assert!(m.probe_entries(&missing).is_empty());
            assert_eq!(best.from.to_algebraic(), "e2");
            assert_eq!(best.to.to_algebraic(), "e4");
            at_start.into_iter().chain(after_e4_moves).collect()
        };

        let expected = vec![
            ("e2e4".to_string(), 100),
            ("d2d4".to_string(), 50),
            ("g1f3".to_string(), 30),
            ("e7e5".to_string(), 80),
        ];
        assert_eq!(probe_all(&sorted_path), expected);
        assert_eq!(probe_all(&shuffled_path), expected);
        std::fs::remove_file(&sorted_path).ok();
        std::fs::remove_file(&shuffled_path).ok();
    }

    #[test]
    fn test_load_rejects_truncated_book() {
        let path =
            std::env::temp_dir().join(format!("lemonate-truncated-{}.bin", std::process::id()));
        std::fs::write(&path, [0u8; 40]).unwrap();
        let mut manager = BookManager::new();
        let err = manager
            .load(&path)
            .expect_err("40 bytes is not a whole number of entries");
        std::fs::remove_file(&path).ok();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(!manager.is_loaded());
    }
}
