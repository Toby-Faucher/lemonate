//! Transposition Table
//!
//! A hash table storing previously searched positions to avoid redundant work.
//! Uses Zobrist hashing for position identification.
//!
//! # Implementation Notes
//! - Entry size should be power of 2 for efficient indexing
//! - Use depth-preferred replacement with age tracking
//! - Handle hash collisions via verification
//! - The table shared by Lazy SMP threads ([`SharedTT`]) is lockless: each slot is two atomic
//!   words checked against each other, so a torn write reads as a miss (see the comment above
//!   `AGE_BITS`)

use crate::board::{Board, Move, MoveType};
use crate::types::{Piece, PieceType, Square};

use super::MATE_SCORE;
use super::large_buffer::LargeBuffer;

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

/// Default table size in megabytes.
pub const DEFAULT_TABLE_SIZE_MB: usize = 64;

/// Minimum table size in entries.
const MIN_TABLE_SIZE: usize = 1024;

/// Bytes per entry when sizing the private table: the entry count the old unpacked
/// 24-byte entry produced. The packed slot is 16 bytes, so the footprint is two
/// thirds of the nominal `Hash` size, but keeping the count (and with it the index
/// mask) unchanged keeps the searched tree identical.
const PRIVATE_ENTRY_BYTES: usize = 24;

/// Threshold for considering a score as a mate score.
const MATE_THRESHOLD: i32 = MATE_SCORE - 256;

/// `TranspositionEntry::eval` when no static eval is stored (in check, or out of `i16` range).
const EVAL_NONE: i16 = i16::MIN;

/// Pack a static eval for an entry; `None` and values outside `i16` are stored as unknown.
#[inline]
fn pack_eval(eval: Option<i32>) -> i16 {
    match eval {
        Some(e) if e > EVAL_NONE as i32 && e <= i16::MAX as i32 => e as i16,
        _ => EVAL_NONE,
    }
}

/// Largest power of two not above `n` (n >= 1). `next_power_of_two() >> 1` used to stand in for
/// it, which halves `n` when it is already a power of two: the shared table's 16-byte entries
/// made a power-of-two `Hash` use half its memory.
#[inline]
fn floor_power_of_two(n: usize) -> usize {
    1 << (usize::BITS - 1 - n.leading_zeros())
}

/// Prefetch the cache line holding `p` for reading. A no-op where there is no
/// known instruction for it; the probe that follows simply waits as before.
#[inline]
fn prefetch_ptr<T>(p: &T) {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE is part of the x86-64 baseline, so the intrinsic is available, and a
        // prefetch is only a hint: it never faults and never changes memory. `p` is a live
        // reference anyway.
        unsafe {
            std::arch::x86_64::_mm_prefetch(
                p as *const T as *const i8,
                std::arch::x86_64::_MM_HINT_T0,
            );
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = p;
    }
}

/// Entry types indicating the nature of the stored score.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntryType {
    /// Score is exact (PV node, full window search).
    Exact,
    /// Score is a lower bound (failed high, beta cutoff).
    LowerBound,
    /// Score is an upper bound (failed low, alpha not improved).
    UpperBound,
}

/// A single entry in the transposition table.
#[derive(Clone, Copy, Debug)]
pub struct TranspositionEntry {
    /// Zobrist hash for collision detection.
    pub hash: u64,
    /// The evaluated score.
    pub score: i32,
    /// Depth at which this position was searched.
    pub depth: u8,
    /// Type of score bound.
    pub entry_type: EntryType,
    /// Best move found from this position.
    pub best_move: Option<Move>,
    /// Age counter for replacement decisions.
    pub age: u8,
    /// The position was on the principal variation when stored, or was stored by a fail-low
    /// child of such a node (Stockfish's `ttPv`). Read by LMR, which reduces these less.
    pub is_pv: bool,
    /// Static eval of the position (side to move's view), `EVAL_NONE` if unknown. It sits in
    /// what was padding, so the entry stays 24 bytes and the table keeps its entry count.
    eval: i16,
}

impl TranspositionEntry {
    /// Create a new transposition entry.
    pub fn new(
        hash: u64,
        score: i32,
        depth: u8,
        entry_type: EntryType,
        best_move: Option<Move>,
        age: u8,
    ) -> Self {
        Self {
            hash,
            score,
            depth,
            entry_type,
            best_move,
            age,
            is_pv: false,
            eval: EVAL_NONE,
        }
    }

    /// The static eval stored with this entry, if any. The eval depends only on the position,
    /// so it is valid whatever depth or bound the entry has.
    #[inline]
    pub fn static_eval(&self) -> Option<i32> {
        (self.eval != EVAL_NONE).then_some(self.eval as i32)
    }

    /// Check if this entry is empty/invalid.
    #[inline]
    pub fn is_empty(&self) -> bool {
        // An entry with hash 0 and depth 0 is considered empty.
        // This works because a real position is extremely unlikely to hash to 0.
        self.hash == 0 && self.depth == 0
    }

    /// Check if the stored score can be used for the given alpha-beta bounds at `ply`.
    ///
    /// The stored score is converted to the root-relative score at `ply` first (mate scores
    /// are stored relative to the position), then compared with the root-relative window.
    /// Returns `Some(score)`, already converted, if the entry provides a cutoff.
    #[inline]
    pub fn get_score(&self, alpha: i32, beta: i32, ply: u8) -> Option<i32> {
        let score = TranspositionTable::adjust_score_for_retrieval(self.score, ply);
        let cuts = match self.entry_type {
            EntryType::Exact => true,
            EntryType::LowerBound => score >= beta,
            EntryType::UpperBound => score <= alpha,
        };
        cuts.then_some(score)
    }
}

impl Default for TranspositionEntry {
    fn default() -> Self {
        Self {
            hash: 0,
            score: 0,
            depth: 0,
            entry_type: EntryType::Exact,
            best_move: None,
            age: 0,
            is_pv: false,
            eval: EVAL_NONE,
        }
    }
}

/// One packed private slot: `key = hash ^ data`, the same 16-byte form the shared
/// table uses (see the layout table above `AGE_BITS`), but plain words instead of
/// atomics. Four slots share a cache line and none straddles one.
#[derive(Clone, Copy, Default)]
struct CompactEntry {
    key: u64,
    data: u64,
}

impl CompactEntry {
    #[inline]
    fn load(&self) -> Packed {
        Packed {
            hash: self.key ^ self.data,
            data: self.data,
        }
    }

    #[inline]
    fn save(&mut self, hash: u64, data: u64) {
        self.data = data;
        self.key = hash ^ data;
    }
}

/// The transposition table storing searched positions.
pub struct TranspositionTable {
    /// The hash table entries.
    entries: LargeBuffer<CompactEntry>,
    /// Number of entries (must be power of 2).
    size: usize,
    /// Mask for efficient index calculation (size - 1).
    mask: usize,
    /// Current search age for replacement decisions.
    current_age: u8,
}

impl TranspositionTable {
    /// Create a new transposition table with the given size in MB.
    pub fn new(size_mb: usize) -> Self {
        let bytes = size_mb.saturating_mul(1024 * 1024);
        let num_entries = (bytes / PRIVATE_ENTRY_BYTES).max(MIN_TABLE_SIZE);

        // Round down to power of 2 for efficient masking.
        let size = floor_power_of_two(num_entries);
        let size = size.max(MIN_TABLE_SIZE);

        Self {
            entries: LargeBuffer::new(size, CompactEntry::default),
            size,
            mask: size - 1,
            current_age: 0,
        }
    }

    /// Clear all entries in the table.
    pub fn clear(&mut self) {
        for entry in self.entries.iter_mut() {
            *entry = CompactEntry::default();
        }
        self.current_age = 0;
    }

    /// Increment the age counter for a new search.
    ///
    /// Call this at the start of each new search from root.
    pub fn new_search(&mut self) {
        self.current_age = self.current_age.wrapping_add(1);
    }

    /// Get the index for a given hash.
    #[inline]
    fn index(&self, hash: u64) -> usize {
        (hash as usize) & self.mask
    }

    /// Probe the table for an entry matching the given hash (`board` is that position,
    /// used to rebuild the packed hash move, as in [`SharedTT::probe`]).
    ///
    /// Returns `Some(entry)` if found and hash matches, `None` otherwise.
    #[inline]
    pub fn probe(&self, hash: u64, board: &Board) -> Option<TranspositionEntry> {
        let slot = self.entries[self.index(hash)].load();
        (slot.hash == hash && !slot.is_empty()).then(|| slot.unpack(board))
    }

    /// Prefetch the slot `hash` maps to, so its cache line arrives while the caller
    /// finishes making the move that produced `hash`.
    #[inline]
    pub fn prefetch(&self, hash: u64) {
        prefetch_ptr(&self.entries[self.index(hash)]);
    }

    /// Store a new entry in the table, not marked as a PV position (see [`Self::store_pv`]).
    pub fn store(
        &mut self,
        hash: u64,
        score: i32,
        depth: u8,
        entry_type: EntryType,
        best_move: Option<Move>,
        eval: Option<i32>,
    ) {
        self.store_pv(hash, score, depth, entry_type, best_move, eval, false);
    }

    /// Store a new entry in the table, with its PV flag (`TranspositionEntry::is_pv`).
    ///
    /// Uses depth-preferred replacement with age consideration:
    /// - Always replace if entry is empty
    /// - Always replace if entry is from a previous search (different age)
    /// - Replace if new depth >= existing depth
    /// - Replace if same position (hash matches)
    // The entry's fields; a struct would only rename them.
    #[allow(clippy::too_many_arguments)]
    pub fn store_pv(
        &mut self,
        hash: u64,
        score: i32,
        depth: u8,
        entry_type: EntryType,
        best_move: Option<Move>,
        eval: Option<i32>,
        pv: bool,
    ) {
        let index = self.index(hash);
        let slot = &mut self.entries[index];
        let existing = slot.load();
        let current_age = self.current_age & AGE_MASK;

        // Determine if we should replace the existing entry.
        // Key insight: We must handle hash collisions (different positions mapping
        // to same index) differently from same-position updates.
        // - Different position (collision): always replace to store our position
        // - Same position: only replace if new depth >= existing depth
        //   (prevents shallow aspiration re-searches from overwriting deeper results)
        let should_replace = existing.is_empty()
            || existing.hash != hash  // Different position (hash collision), must replace
            || existing.age() != current_age  // Old entry from previous search
            || depth >= existing.depth(); // Same position, new search is at least as deep

        if should_replace {
            // Preserve best move from existing entry if we don't have one
            // and it's the same position.
            let same = existing.hash == hash;
            let packed_move = match pack_move(best_move) {
                0 if same => existing.move_bits(),
                packed => packed,
            };
            let eval = existing.keep_eval(hash, eval);
            slot.save(
                hash,
                pack_data(score, depth, entry_type, packed_move, current_age, eval, pv),
            );
        }
    }

    /// Store a quiescence result (depth 0) without evicting search results.
    ///
    /// Quiescence nodes vastly outnumber interior nodes. With the table's "always replace on a
    /// collision" rule they would wipe out the deeper entries the main search relies on, so a
    /// quiescence entry only takes a slot that is empty, stale, or itself depth 0.
    pub fn store_qs(&mut self, hash: u64, score: i32, entry_type: EntryType, eval: Option<i32>) {
        let index = self.index(hash);
        let slot = &mut self.entries[index];
        let existing = slot.load();
        let current_age = self.current_age & AGE_MASK;
        let should_replace =
            existing.is_empty() || existing.age() != current_age || existing.depth() == 0;
        if should_replace {
            let same = existing.hash == hash;
            let packed_move = if same { existing.move_bits() } else { 0 };
            let eval = existing.keep_eval(hash, eval);
            // Quiescence never decides the PV flag; it keeps the position's own (Stockfish's
            // `pvHit`).
            let pv = same && existing.is_pv();
            slot.save(
                hash,
                pack_data(score, 0, entry_type, packed_move, current_age, eval, pv),
            );
        }
    }

    /// Adjust mate scores for storage.
    ///
    /// Mate scores are stored as "mate in N plies from this position"
    /// rather than "mate in N plies from root". This ensures the score
    /// is valid regardless of how we reached this position.
    ///
    /// If we found "mate in 5 from root" at ply 3, we store "mate in 2 from here".
    #[inline]
    pub fn adjust_score_for_storage(score: i32, ply: u8) -> i32 {
        if score > MATE_THRESHOLD {
            // Positive mate score: we're winning.
            // Add ply to convert from root distance to position distance.
            score + ply as i32
        } else if score < -MATE_THRESHOLD {
            // Negative mate score: we're losing.
            // Subtract ply to convert from root distance to position distance.
            score - ply as i32
        } else {
            score
        }
    }

    /// Adjust mate scores after retrieval.
    ///
    /// Convert from "mate in N from this position" back to
    /// "mate in N from root" for the current search.
    #[inline]
    pub fn adjust_score_for_retrieval(score: i32, ply: u8) -> i32 {
        if score > MATE_THRESHOLD {
            // Positive mate score: we're winning.
            // Subtract ply to convert from position distance to root distance.
            score - ply as i32
        } else if score < -MATE_THRESHOLD {
            // Negative mate score: we're losing.
            // Add ply to convert from position distance to root distance.
            score + ply as i32
        } else {
            score
        }
    }

    /// Get the hash table usage percentage (0-1000, permille).
    ///
    /// Samples the first 1000 entries to estimate fill rate.
    pub fn hashfull(&self) -> u16 {
        let sample_size = 1000.min(self.size);
        let filled = self.entries[..sample_size]
            .iter()
            .filter(|e| {
                let p = e.load();
                !p.is_empty() && p.age() == (self.current_age & AGE_MASK)
            })
            .count();

        ((filled * 1000) / sample_size) as u16
    }

    /// Resize the table to a new size in MB.
    ///
    /// This clears all existing entries.
    pub fn resize(&mut self, size_mb: usize) {
        let bytes = size_mb.saturating_mul(1024 * 1024);
        let num_entries = (bytes / PRIVATE_ENTRY_BYTES).max(MIN_TABLE_SIZE);

        // Round down to power of 2.
        let size = floor_power_of_two(num_entries);
        let size = size.max(MIN_TABLE_SIZE);

        // Free the old table first: both at once could need twice the memory.
        self.entries = LargeBuffer::new(1, CompactEntry::default);
        self.entries = LargeBuffer::new(size, CompactEntry::default);
        self.size = size;
        self.mask = size - 1;
        self.current_age = 0;
    }

    /// Get the number of entries in the table.
    pub fn len(&self) -> usize {
        self.size
    }

    /// Check if the table is empty (no entries stored).
    pub fn is_empty(&self) -> bool {
        self.entries.iter().all(|e| e.load().is_empty())
    }

    /// Get the current age counter.
    pub fn age(&self) -> u8 {
        self.current_age
    }
}

impl Default for TranspositionTable {
    fn default() -> Self {
        Self::new(DEFAULT_TABLE_SIZE_MB)
    }
}

// ---------------------------------------------------------------------------------------------
// Shared table for Lazy SMP: lockless hashing (Hyatt & Mann).
//
// A slot is two `AtomicU64`s: `data` holds the whole entry packed into 64 bits and `key` holds
// `hash ^ data`. Both are read and written with `Relaxed` loads and stores, so there is no data
// race and no writer ever waits. Two writers (or a writer and a reader) on the same slot can
// interleave and leave or see `key` from one entry and `data` from another; then `key ^ data` is
// neither entry's hash, the probe misses, and the next store simply overwrites the slot. A torn
// entry is never returned: `key ^ data == hash` with `data` from entry B and `key` from entry A
// needs `hash_A ^ data_A ^ data_B == hash`, which for the same position means `data_A == data_B`
// (no tear at all) and for another position is a 64-bit hash collision, the same risk every
// probe already takes.
//
// Packed `data` layout (bit 0 is the least significant):
//
// | bits  | field      | notes                                                         |
// |-------|------------|---------------------------------------------------------------|
// | 0-13  | best move  | from (6) | to (6) | promotion piece (2); 0 = none             |
// | 14-15 | bound      | `EntryType`                                                   |
// | 16-23 | depth      | `u8`                                                          |
// | 24-28 | age        | the table's age counts modulo 32                              |
// | 29    | PV         | `TranspositionEntry::is_pv` (Stockfish's `ttPv`)              |
// | 30-47 | score      | 18-bit two's complement: holds +-131071, scores stay < 102000 |
// | 48-63 | static eval| `i16`, `EVAL_NONE` when unknown                               |
//
// The move keeps only its squares and promotion piece; the rest of `Move` (moving piece,
// captured piece, move type) is read back from the board at probe time, as the position the
// entry belongs to is the one being probed. The table is sized by this 16-byte slot, which for a
// power-of-two `Hash` gives the same entry count as the private table's 24-byte entries.
// ---------------------------------------------------------------------------------------------

/// Bits of the shared table's age; the age counter wraps at `1 << AGE_BITS`.
const AGE_BITS: u32 = 5;
const AGE_MASK: u8 = (1 << AGE_BITS) - 1;

const MOVE_SHIFT: u32 = 0;
const BOUND_SHIFT: u32 = 14;
const DEPTH_SHIFT: u32 = 16;
const AGE_SHIFT: u32 = 24;
const PV_SHIFT: u32 = 29;
const SCORE_SHIFT: u32 = 30;
const _: () = assert!(AGE_SHIFT + AGE_BITS <= PV_SHIFT && PV_SHIFT < SCORE_SHIFT);
const SCORE_BITS: u32 = 18;
const EVAL_SHIFT: u32 = 48;

/// Largest score magnitude the packed entry holds.
const PACKED_SCORE_MAX: i32 = (1 << (SCORE_BITS - 1)) - 1;

const _: () = assert!(super::INFINITY + super::MAX_DEPTH as i32 <= PACKED_SCORE_MAX);

/// 14-bit move: from | to << 6 | promotion piece << 12 (knight 0 .. queen 3). 0 means none
/// (no move goes from a1 to a1).
#[inline]
fn pack_move(mv: Option<Move>) -> u64 {
    let Some(mv) = mv else { return 0 };
    let promo = match mv.move_type {
        MoveType::Promotion(PieceType::Bishop) => 1,
        MoveType::Promotion(PieceType::Rook) => 2,
        MoveType::Promotion(PieceType::Queen) => 3,
        _ => 0,
    };
    mv.from.index() as u64 | (mv.to.index() as u64) << 6 | promo << 12
}

/// Rebuild a full [`Move`] from its 14-bit form on the board it was stored for. Returns `None`
/// when no piece stands on the from-square (possible only after a hash collision).
#[inline]
fn unpack_move(bits: u64, board: &Board) -> Option<Move> {
    if bits == 0 {
        return None;
    }
    let from = Square::from_index((bits & 63) as usize);
    let to = Square::from_index((bits >> 6 & 63) as usize);
    let piece = board.piece_at(from)?;
    let mut captured = board.piece_at(to);
    let move_type = match piece.piece_type {
        PieceType::Pawn if to.rank() == 0 || to.rank() == 7 => {
            MoveType::Promotion(match bits >> 12 & 3 {
                0 => PieceType::Knight,
                1 => PieceType::Bishop,
                2 => PieceType::Rook,
                _ => PieceType::Queen,
            })
        }
        PieceType::Pawn if captured.is_none() && from.file() != to.file() => {
            captured = Some(Piece {
                piece_type: PieceType::Pawn,
                color: piece.color.opposite(),
            });
            MoveType::EnPassant
        }
        PieceType::King if from.file().abs_diff(to.file()) == 2 => MoveType::Castle,
        _ if captured.is_some() => MoveType::Capture,
        _ => MoveType::Normal,
    };
    Some(Move {
        from,
        to,
        move_type,
        piece,
        captured,
    })
}

#[inline]
fn pack_bound(entry_type: EntryType) -> u64 {
    match entry_type {
        EntryType::Exact => 0,
        EntryType::LowerBound => 1,
        EntryType::UpperBound => 2,
    }
}

#[inline]
fn unpack_bound(bits: u64) -> EntryType {
    match bits & 3 {
        1 => EntryType::LowerBound,
        2 => EntryType::UpperBound,
        _ => EntryType::Exact,
    }
}

/// Pack everything but the hash into one word (see the layout table above).
#[inline]
fn pack_data(
    score: i32,
    depth: u8,
    entry_type: EntryType,
    best_move: u64,
    age: u8,
    eval: i16,
    pv: bool,
) -> u64 {
    debug_assert!(
        score.abs() <= PACKED_SCORE_MAX,
        "TT score {score} out of range"
    );
    let score =
        score.clamp(-PACKED_SCORE_MAX, PACKED_SCORE_MAX) as u32 as u64 & ((1 << SCORE_BITS) - 1);
    best_move << MOVE_SHIFT
        | pack_bound(entry_type) << BOUND_SHIFT
        | (depth as u64) << DEPTH_SHIFT
        | ((age & AGE_MASK) as u64) << AGE_SHIFT
        | (pv as u64) << PV_SHIFT
        | score << SCORE_SHIFT
        | (eval as u16 as u64) << EVAL_SHIFT
}

/// One packed entry as read from a slot: the hash it claims plus its data word.
#[derive(Clone, Copy)]
struct Packed {
    hash: u64,
    data: u64,
}

impl Packed {
    #[inline]
    fn move_bits(self) -> u64 {
        self.data >> MOVE_SHIFT & 0x3FFF
    }
    #[inline]
    fn depth(self) -> u8 {
        (self.data >> DEPTH_SHIFT) as u8
    }
    #[inline]
    fn age(self) -> u8 {
        (self.data >> AGE_SHIFT) as u8 & AGE_MASK
    }
    #[inline]
    fn score(self) -> i32 {
        // Sign-extend the 18-bit field.
        ((self.data >> SCORE_SHIFT << (64 - SCORE_BITS)) as i64 >> (64 - SCORE_BITS)) as i32
    }
    #[inline]
    fn is_pv(self) -> bool {
        self.data >> PV_SHIFT & 1 != 0
    }
    #[inline]
    fn eval(self) -> i16 {
        (self.data >> EVAL_SHIFT) as u16 as i16
    }
    #[inline]
    fn is_empty(self) -> bool {
        self.hash == 0 && self.depth() == 0
    }
    /// The eval to store for `hash`: the new one, else this entry's when it is the same position
    /// (used by both tables).
    #[inline]
    fn keep_eval(self, hash: u64, eval: Option<i32>) -> i16 {
        match pack_eval(eval) {
            EVAL_NONE if self.hash == hash => self.eval(),
            packed => packed,
        }
    }
    #[inline]
    fn unpack(self, board: &Board) -> TranspositionEntry {
        TranspositionEntry {
            hash: self.hash,
            score: self.score(),
            depth: self.depth(),
            entry_type: unpack_bound(self.data >> BOUND_SHIFT),
            best_move: unpack_move(self.move_bits(), board),
            age: self.age(),
            is_pv: self.is_pv(),
            eval: self.eval(),
        }
    }
}

/// One slot of the shared table: two atomics, `key = hash ^ data`.
struct SharedEntry {
    key: AtomicU64,
    data: AtomicU64,
}

impl SharedEntry {
    fn new() -> Self {
        Self {
            key: AtomicU64::new(0),
            data: AtomicU64::new(0),
        }
    }

    /// Read the slot. The returned hash is `key ^ data`; after a torn read it matches no
    /// position that is probed for (see the section comment).
    #[inline]
    fn load(&self) -> Packed {
        let data = self.data.load(Ordering::Relaxed);
        let key = self.key.load(Ordering::Relaxed);
        Packed {
            hash: key ^ data,
            data,
        }
    }

    #[inline]
    fn save(&self, hash: u64, data: u64) {
        self.data.store(data, Ordering::Relaxed);
        self.key.store(hash ^ data, Ordering::Relaxed);
    }
}

/// Thread-safe transposition table for Lazy SMP search.
///
/// Replacement policy matches [`TranspositionTable`]; storage is a lockless 16-byte slot (see
/// the comment above `AGE_BITS`), so probes never wait and never see a torn entry. A store
/// reads the slot, decides, and writes without holding anything: when two workers store to the
/// same slot at once, one wins or the slot is left unreadable until the next store, both of
/// which only cost a little search work. The table size is fixed at construction; resizing
/// means building a new table (done while no search is running).
pub struct SharedTT {
    entries: LargeBuffer<SharedEntry>,
    mask: usize,
    /// Search age, counted modulo `1 << AGE_BITS`.
    age: AtomicU8,
}

impl SharedTT {
    /// Create a new shared table with the given size in MB.
    pub fn new(size_mb: usize) -> Self {
        let entry_size = std::mem::size_of::<SharedEntry>();
        let bytes = size_mb.saturating_mul(1024 * 1024);
        let num_entries = (bytes / entry_size).max(MIN_TABLE_SIZE);

        // Round down to power of 2 for efficient masking (same as
        // `TranspositionTable::new`).
        let size = floor_power_of_two(num_entries);
        let size = size.max(MIN_TABLE_SIZE);

        Self {
            entries: LargeBuffer::new(size, SharedEntry::new),
            mask: size - 1,
            age: AtomicU8::new(0),
        }
    }

    /// Clear all entries (call when no search is running).
    pub fn clear(&self) {
        for entry in self.entries.iter() {
            entry.save(0, 0);
        }
        self.age.store(0, Ordering::Relaxed);
    }

    /// Increment the age counter for a new search.
    ///
    /// Call exactly once per search (by the coordinator), not once per
    /// worker, so shared replacement behaves like the single-threaded
    /// table. Workers are spawned after this call, which orders it before
    /// their loads.
    pub fn new_search(&self) {
        self.age
            .update(Ordering::Relaxed, Ordering::Relaxed, |age| {
                age.wrapping_add(1) & AGE_MASK
            });
    }

    /// Get the index for a given hash.
    #[inline]
    fn index(&self, hash: u64) -> usize {
        (hash as usize) & self.mask
    }

    /// Prefetch the slot `hash` maps to (see [`TranspositionTable::prefetch`]).
    #[inline]
    pub fn prefetch(&self, hash: u64) {
        prefetch_ptr(&self.entries[self.index(hash)]);
    }

    /// Probe the table for `board`'s position (`hash` is its position hash), returning an owned
    /// copy of the entry on a full hash match. Never returns torn data.
    #[inline(never)]
    pub fn probe(&self, hash: u64, board: &Board) -> Option<TranspositionEntry> {
        let slot = self.entries[self.index(hash)].load();
        (slot.hash == hash && !slot.is_empty()).then(|| slot.unpack(board))
    }

    /// Store a new entry, not marked as a PV position (see [`Self::store_pv`]).
    pub fn store(
        &self,
        hash: u64,
        score: i32,
        depth: u8,
        entry_type: EntryType,
        best_move: Option<Move>,
        eval: Option<i32>,
    ) {
        self.store_pv(hash, score, depth, entry_type, best_move, eval, false);
    }

    /// Store a new entry with its PV flag, using the same depth-preferred replacement
    /// with age consideration as [`TranspositionTable::store_pv`].
    // The entry's fields; a struct would only rename them.
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    pub fn store_pv(
        &self,
        hash: u64,
        score: i32,
        depth: u8,
        entry_type: EntryType,
        best_move: Option<Move>,
        eval: Option<i32>,
        pv: bool,
    ) {
        let slot = &self.entries[self.index(hash)];
        let current_age = self.age.load(Ordering::Relaxed);
        let existing = slot.load();

        let should_replace = existing.is_empty()
            || existing.hash != hash
            || existing.age() != current_age
            || depth >= existing.depth();

        if should_replace {
            let same = existing.hash == hash;
            let best_move = match pack_move(best_move) {
                0 if same => existing.move_bits(),
                packed => packed,
            };
            let eval = existing.keep_eval(hash, eval);
            slot.save(
                hash,
                pack_data(score, depth, entry_type, best_move, current_age, eval, pv),
            );
        }
    }

    /// Quiescence counterpart of [`TranspositionTable::store_qs`].
    #[inline(never)]
    pub fn store_qs(&self, hash: u64, score: i32, entry_type: EntryType, eval: Option<i32>) {
        let slot = &self.entries[self.index(hash)];
        let current_age = self.age.load(Ordering::Relaxed);
        let existing = slot.load();
        let should_replace =
            existing.is_empty() || existing.age() != current_age || existing.depth() == 0;
        if should_replace {
            let same = existing.hash == hash;
            let best_move = if same { existing.move_bits() } else { 0 };
            let eval = existing.keep_eval(hash, eval);
            let pv = same && existing.is_pv();
            slot.save(
                hash,
                pack_data(score, 0, entry_type, best_move, current_age, eval, pv),
            );
        }
    }

    /// Get the hash table usage permille (0-1000), sampling the first
    /// 1000 entries like [`TranspositionTable::hashfull`].
    pub fn hashfull(&self) -> u16 {
        let current_age = self.age.load(Ordering::Relaxed);
        let sample_size = 1000.min(self.entries.len());
        let filled = self.entries[..sample_size]
            .iter()
            .filter(|e| {
                let entry = e.load();
                !entry.is_empty() && entry.age() == current_age
            })
            .count();

        ((filled * 1000) / sample_size) as u16
    }

    /// Get the number of entries in the table.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Check if the table is empty (no entries stored).
    pub fn is_empty(&self) -> bool {
        self.entries.iter().all(|e| e.load().is_empty())
    }

    /// Get the current age counter (modulo `1 << AGE_BITS`).
    pub fn age(&self) -> u8 {
        self.age.load(Ordering::Relaxed)
    }
}

impl Default for SharedTT {
    fn default() -> Self {
        Self::new(DEFAULT_TABLE_SIZE_MB)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Color;
    use std::sync::LazyLock;

    /// Board the shared-table tests probe with: the test move e2e4 decodes on it.
    static START: LazyLock<Board> = LazyLock::new(Board::starting_position);

    fn make_test_move() -> Move {
        Move {
            from: Square::from_algebraic("e2").unwrap(),
            to: Square::from_algebraic("e4").unwrap(),
            move_type: MoveType::Normal,
            piece: Piece {
                piece_type: PieceType::Pawn,
                color: Color::White,
            },
            captured: None,
        }
    }

    #[test]
    fn test_table_creation() {
        let tt = TranspositionTable::new(1);
        assert!(tt.len() >= MIN_TABLE_SIZE);
        assert!(tt.len().is_power_of_two());
        assert!(tt.is_empty());
    }

    #[test]
    fn tables_use_the_largest_power_of_two_that_fits_the_hash() {
        assert_eq!(floor_power_of_two(1), 1);
        assert_eq!(floor_power_of_two(4096), 4096);
        assert_eq!(floor_power_of_two(4097), 4096);
        // 16-byte shared slots: a power-of-two Hash is used in full.
        assert_eq!(SharedTT::new(64).len(), 64 * 1024 * 1024 / 16);
        // 24-byte private entries: the largest power of two that fits (as before).
        assert_eq!(TranspositionTable::new(64).len(), 2 * 1024 * 1024);
    }

    #[test]
    fn test_table_size_power_of_two() {
        for size_mb in [1, 2, 4, 8, 16, 32, 64] {
            let tt = TranspositionTable::new(size_mb);
            assert!(
                tt.len().is_power_of_two(),
                "Size {} should be power of 2",
                tt.len()
            );
        }
    }

    #[test]
    fn test_store_and_probe() {
        let mut tt = TranspositionTable::new(1);

        let hash: u64 = 0x123456789ABCDEF0;
        let mv = make_test_move();

        tt.store(hash, 100, 5, EntryType::Exact, Some(mv), None);

        let entry = tt.probe(hash, &START).expect("Entry should exist");
        assert_eq!(entry.hash, hash);
        assert_eq!(entry.score, 100);
        assert_eq!(entry.depth, 5);
        assert_eq!(entry.entry_type, EntryType::Exact);
        assert!(entry.best_move.is_some());
    }

    #[test]
    fn test_probe_miss() {
        let mut tt = TranspositionTable::new(1);

        let hash1: u64 = 0x123456789ABCDEF0;
        let hash2: u64 = 0xFEDCBA9876543210;

        tt.store(hash1, 100, 5, EntryType::Exact, None, None);

        // Probing a different hash should return None.
        assert!(tt.probe(hash2, &START).is_none());
    }

    #[test]
    fn test_replacement_policy_depth() {
        let mut tt = TranspositionTable::new(1);

        let hash: u64 = 0x123456789ABCDEF0;

        // Store at depth 3.
        tt.store(hash, 100, 3, EntryType::Exact, None, None);
        assert_eq!(tt.probe(hash, &START).unwrap().depth, 3);

        // Try to store at depth 2 - should NOT replace (lower depth, same position).
        // This prevents shallow aspiration re-searches from overwriting deeper results.
        tt.store(hash, 200, 2, EntryType::Exact, None, None);
        assert_eq!(tt.probe(hash, &START).unwrap().score, 100); // Original score preserved
        assert_eq!(tt.probe(hash, &START).unwrap().depth, 3); // Original depth preserved

        // Store at depth 5 - should replace (higher depth).
        tt.store(hash, 300, 5, EntryType::Exact, None, None);
        assert_eq!(tt.probe(hash, &START).unwrap().score, 300);
        assert_eq!(tt.probe(hash, &START).unwrap().depth, 5);
    }

    #[test]
    fn test_replacement_policy_age() {
        let mut tt = TranspositionTable::new(1);

        let hash: u64 = 0x123456789ABCDEF0;

        // Store entry in current search.
        tt.store(hash, 100, 10, EntryType::Exact, None, None);

        // Start a new search (increment age).
        tt.new_search();

        // Store at lower depth - should replace because entry is old.
        tt.store(hash, 200, 3, EntryType::Exact, None, None);
        assert_eq!(tt.probe(hash, &START).unwrap().score, 200);
    }

    #[test]
    fn test_hash_collision_handling() {
        let mut tt = TranspositionTable::new(1);

        let hash1: u64 = 0x123456789ABCDEF0;
        tt.store(hash1, 100, 5, EntryType::Exact, None, None);

        // Probing with hash1 returns the entry stored under hash1.
        let entry = tt.probe(hash1, &START).unwrap();
        assert_eq!(entry.hash, hash1);
        assert_eq!(entry.score, 100);
    }

    #[test]
    fn test_store_qs_does_not_evict_deeper_entries() {
        let mut tt = TranspositionTable::new(1);
        let deep: u64 = 0x1234_5678_9ABC_DEF0;
        // Same slot (the mask only looks at the low bits), different position.
        let other: u64 = deep ^ ((tt.len() as u64) << 8);
        assert_eq!(tt.index(deep), tt.index(other));

        tt.store(deep, 100, 6, EntryType::Exact, None, None);
        tt.store_qs(other, 7, EntryType::Exact, None);
        let kept = tt
            .probe(deep, &START)
            .expect("deep entry must survive a quiescence store");
        assert_eq!((kept.score, kept.depth), (100, 6));
        assert!(tt.probe(other, &START).is_none());
    }

    #[test]
    fn test_store_qs_replaces_empty_stale_and_shallow_slots() {
        let mut tt = TranspositionTable::new(1);
        let a: u64 = 0x1234_5678_9ABC_DEF0;
        let b: u64 = a ^ ((tt.len() as u64) << 8);

        tt.store_qs(a, 5, EntryType::Exact, None); // empty slot
        assert_eq!(tt.probe(a, &START).unwrap().depth, 0);
        tt.store_qs(b, 9, EntryType::UpperBound, None); // slot holds a depth-0 entry
        assert_eq!(tt.probe(b, &START).unwrap().score, 9);

        tt.store(a, 100, 6, EntryType::Exact, None, None); // deep entry, then a new search starts
        tt.new_search();
        tt.store_qs(b, 11, EntryType::Exact, None); // stale entries may be taken over
        assert_eq!(tt.probe(b, &START).unwrap().score, 11);
    }

    #[test]
    fn test_store_qs_keeps_the_existing_best_move_for_the_same_position() {
        let mut tt = TranspositionTable::new(1);
        let h: u64 = 0xABCD_EF01_2345_6789;
        let mv = make_test_move();
        tt.store(h, 40, 0, EntryType::Exact, Some(mv), None);
        tt.store_qs(h, 55, EntryType::Exact, None);
        let e = tt.probe(h, &START).unwrap();
        assert_eq!(e.score, 55);
        assert_eq!(e.best_move, Some(mv));
    }

    #[test]
    fn test_mate_score_adjustment() {
        // Mate in 5 from root, currently at ply 2.
        let mate_score = MATE_SCORE - 5;
        let ply = 2u8;

        // Storage: convert to "mate in 3 from this position".
        let stored = TranspositionTable::adjust_score_for_storage(mate_score, ply);
        assert_eq!(stored, MATE_SCORE - 5 + 2); // MATE_SCORE - 3

        // Retrieval: convert back to "mate in 5 from root".
        let retrieved = TranspositionTable::adjust_score_for_retrieval(stored, ply);
        assert_eq!(retrieved, mate_score);
    }

    #[test]
    fn test_mate_score_adjustment_negative() {
        // Getting mated in 5 from root, currently at ply 2.
        let mate_score = -(MATE_SCORE - 5);
        let ply = 2u8;

        // Storage: convert to "mated in 3 from this position".
        let stored = TranspositionTable::adjust_score_for_storage(mate_score, ply);
        assert_eq!(stored, -(MATE_SCORE - 5) - 2); // -(MATE_SCORE - 3)

        // Retrieval: convert back to "mated in 5 from root".
        let retrieved = TranspositionTable::adjust_score_for_retrieval(stored, ply);
        assert_eq!(retrieved, mate_score);
    }

    #[test]
    fn test_non_mate_score_unchanged() {
        let score = 150; // Normal centipawn score.
        let ply = 5u8;

        let stored = TranspositionTable::adjust_score_for_storage(score, ply);
        assert_eq!(stored, score);

        let retrieved = TranspositionTable::adjust_score_for_retrieval(stored, ply);
        assert_eq!(retrieved, score);
    }

    #[test]
    fn test_entry_get_score() {
        // Exact score - always returns the score.
        let entry = TranspositionEntry::new(1, 100, 5, EntryType::Exact, None, 0);
        assert_eq!(entry.get_score(-1000, 1000, 0), Some(100));
        assert_eq!(entry.get_score(200, 300, 0), Some(100));

        // Lower bound (fail high): score >= beta means we can cutoff.
        let entry = TranspositionEntry::new(1, 100, 5, EntryType::LowerBound, None, 0);
        assert_eq!(entry.get_score(-1000, 150, 0), None); // score < beta, no cutoff
        assert_eq!(entry.get_score(-1000, 100, 0), Some(100)); // score == beta, cutoff
        assert_eq!(entry.get_score(-1000, 80, 0), Some(100)); // score > beta, cutoff

        // Upper bound (fail low): score <= alpha means we can cutoff.
        let entry = TranspositionEntry::new(1, 100, 5, EntryType::UpperBound, None, 0);
        assert_eq!(entry.get_score(50, 1000, 0), None); // score > alpha, no cutoff
        assert_eq!(entry.get_score(100, 1000, 0), Some(100)); // score == alpha, cutoff
        assert_eq!(entry.get_score(120, 1000, 0), Some(100)); // score < alpha, cutoff
    }

    #[test]
    fn mate_bounds_are_compared_at_the_probing_ply() {
        // Stored: mate in 3 plies from this position, as a lower bound. Probed at ply 6 it is
        // mate in 9 from the root (99991): no cut against beta 99992, though the stored 99997
        // is above it.
        let entry = TranspositionEntry::new(1, 99_997, 5, EntryType::LowerBound, None, 0);
        assert_eq!(entry.get_score(99_991, 99_992, 6), None);
        assert_eq!(entry.get_score(99_990, 99_991, 6), Some(99_991));
        // Losing side: stored -99997 is -99991 at ply 6, above alpha -99992: no cut.
        let entry = TranspositionEntry::new(1, -99_997, 5, EntryType::UpperBound, None, 0);
        assert_eq!(entry.get_score(-99_992, -99_991, 6), None);
        assert_eq!(entry.get_score(-99_991, -99_990, 6), Some(-99_991));
    }

    #[test]
    fn test_clear() {
        let mut tt = TranspositionTable::new(1);

        tt.store(0x123, 100, 5, EntryType::Exact, None, None);
        tt.store(0x456, 200, 3, EntryType::Exact, None, None);
        tt.new_search();

        assert!(!tt.is_empty());

        tt.clear();

        assert!(tt.is_empty());
        assert_eq!(tt.age(), 0);
        assert!(tt.probe(0x123, &START).is_none());
        assert!(tt.probe(0x456, &START).is_none());
    }

    #[test]
    fn test_resize() {
        let mut tt = TranspositionTable::new(1);
        let original_size = tt.len();

        tt.store(0x123, 100, 5, EntryType::Exact, None, None);

        tt.resize(2);

        assert!(tt.len() > original_size);
        assert!(tt.is_empty()); // Resize clears entries.
        assert!(tt.probe(0x123, &START).is_none());
    }

    #[test]
    fn test_hashfull() {
        let mut tt = TranspositionTable::new(1);

        assert_eq!(tt.hashfull(), 0);

        // Store some entries.
        for i in 0..100u64 {
            tt.store(i * 12345, i as i32, 5, EntryType::Exact, None, None);
        }

        let fullness = tt.hashfull();
        assert!(fullness > 0, "Table should have some entries");
    }

    #[test]
    fn test_preserve_best_move() {
        let mut tt = TranspositionTable::new(1);
        let hash: u64 = 0x123456789ABCDEF0;
        let mv = make_test_move();

        // Store with a best move.
        tt.store(hash, 100, 5, EntryType::Exact, Some(mv), None);

        // Update same position without a best move - should preserve existing.
        tt.store(hash, 150, 6, EntryType::Exact, None, None);

        let entry = tt.probe(hash, &START).unwrap();
        assert!(entry.best_move.is_some());
        assert_eq!(entry.score, 150);
    }

    #[test]
    fn test_shared_tt_single_thread_matches_local() {
        // Same stores through the shared table must give the same visible
        // results as the single-threaded table.
        let shared = SharedTT::new(1);
        let mut local = TranspositionTable::new(1);
        let mv = make_test_move();

        let stores = [
            (0x123456789ABCDEF0u64, 100, 5, EntryType::Exact, Some(mv)),
            (0x123456789ABCDEF0u64, 200, 2, EntryType::Exact, None), // shallower: kept
            (0xFEDCBA9876543210u64, -50, 3, EntryType::LowerBound, None),
            (
                0x0BADF00DDEADBEEFu64,
                300,
                8,
                EntryType::UpperBound,
                Some(mv),
            ),
        ];
        for (hash, score, depth, ty, bm) in stores {
            local.store(hash, score, depth, ty, bm, None);
            shared.store(hash, score, depth, ty, bm, None);
        }

        for (hash, _, _, _, _) in stores {
            match (local.probe(hash, &START), shared.probe(hash, &START)) {
                (Some(l), Some(s)) => {
                    assert_eq!(l.hash, s.hash);
                    assert_eq!(l.score, s.score);
                    assert_eq!(l.depth, s.depth);
                    assert_eq!(l.entry_type, s.entry_type);
                    assert_eq!(l.best_move, s.best_move);
                }
                (None, None) => {}
                (l, s) => panic!("probe mismatch for {:x}: {:?} vs {:?}", hash, l, s),
            }
        }
        assert!(shared.probe(0xDEADDEADDEADDEAD, &START).is_none());
    }

    /// Tiny xorshift so the stress tests need no dependency and replay the same way.
    fn xorshift(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    /// Stress test for torn entries. Threads store and probe a handful of positions that all
    /// share two slots, each store being one of eight variants whose every field is derived from
    /// (position, variant). A probe that returns an entry mixing two stores (another position's
    /// fields, or another variant's) fails the consistency check below.
    #[test]
    fn test_shared_tt_concurrent_never_returns_a_torn_entry() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicUsize;

        const POSITIONS: u64 = 6;
        const VARIANTS: u64 = 8;
        let (threads, iters) = if cfg!(miri) { (3, 300) } else { (8, 200_000) };

        let shared = Arc::new(SharedTT::new(1));
        // Same two slots (low bits), distinct positions (high bits).
        let hash = |k: u64| (k + 1) << 40 | 0x5A00 | (k & 1);
        let moves: Vec<Move> = START
            .generate_legal_moves()
            .into_iter()
            .take(VARIANTS as usize)
            .collect();
        let score = |k: u64, v: u64| {
            (k as i32 * 1000 + v as i32) * if v.is_multiple_of(2) { 1 } else { -1 }
        };
        let eval = |k: u64, v: u64| -(k as i32 * 100 + v as i32 * 7);
        let bound = |v: u64| {
            [
                EntryType::Exact,
                EntryType::LowerBound,
                EntryType::UpperBound,
            ][v as usize % 3]
        };
        let hits = Arc::new(AtomicUsize::new(0));

        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let (tt, hits, moves) = (Arc::clone(&shared), Arc::clone(&hits), moves.clone());
                std::thread::spawn(move || {
                    let mut rng =
                        0x9E37_79B9_7F4A_7C15u64 ^ ((t as u64 + 1) * 0x1234_5678_9ABC_DEF1);
                    for _ in 0..iters {
                        let r = xorshift(&mut rng);
                        let k = r % POSITIONS;
                        if r >> 8 & 1 == 0 {
                            let v = (r >> 16) % VARIANTS;
                            let mv = Some(moves[v as usize]);
                            tt.store(
                                hash(k),
                                score(k, v),
                                v as u8,
                                bound(v),
                                mv,
                                Some(eval(k, v)),
                            );
                        } else if let Some(e) = tt.probe(hash(k), &START) {
                            let v = e.depth as u64;
                            assert!(v < VARIANTS, "depth {v} was never stored");
                            assert_eq!(e.hash, hash(k));
                            assert_eq!(e.score, score(k, v), "score of {k}/{v}");
                            assert_eq!(e.entry_type, bound(v), "bound of {k}/{v}");
                            assert_eq!(e.best_move, Some(moves[v as usize]), "move of {k}/{v}");
                            assert_eq!(e.static_eval(), Some(eval(k, v)), "eval of {k}/{v}");
                            assert_eq!(e.age, 0);
                            hits.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().expect("worker panicked");
        }
        // The test only means something if probes did hit.
        assert!(
            hits.load(Ordering::Relaxed) > iters / 10,
            "too few hits: {hits:?}"
        );
    }

    #[test]
    fn test_shared_tt_concurrent_distinct_hashes() {
        use std::sync::Arc;

        // Distinct hashes hammered from many threads: every probe must
        // return either a miss or the exact entry for that hash — never a
        // mix of two positions.
        let iters = if cfg!(miri) { 100 } else { 2000u64 };
        let shared = Arc::new(SharedTT::new(4));
        let mut handles = Vec::new();
        for t in 0..if cfg!(miri) { 2 } else { 8u64 } {
            let tt = Arc::clone(&shared);
            handles.push(std::thread::spawn(move || {
                for i in 0..iters {
                    let hash = (t << 56) ^ (i.wrapping_mul(0x9E3779B97F4A7C15)) ^ 0x100;
                    assert_ne!(hash, 0);
                    let score = ((hash ^ (hash >> 32)) % 100_000) as i32 - 50_000;
                    tt.store(hash, score, (i % 16) as u8, EntryType::Exact, None, None);
                    if let Some(entry) = tt.probe(hash, &START) {
                        // Either our entry survived or a colliding position
                        // replaced it (probe verifies the full hash, so a
                        // hit always belongs to `hash`).
                        assert_eq!(entry.hash, hash);
                        if entry.depth == (i % 16) as u8 {
                            assert_eq!(entry.score, score);
                        }
                    }
                    // Unrelated probes must never return a wrong entry.
                    let other = hash ^ ((tt.len() as u64) << 3) ^ 0xFF;
                    if let Some(entry) = tt.probe(other, &START) {
                        assert_eq!(entry.hash, other);
                    }
                }
            }));
        }
        for h in handles {
            h.join().expect("worker panicked");
        }
        // Table still fully usable afterwards.
        shared.store(0xABCD, 42, 4, EntryType::Exact, None, None);
        assert_eq!(shared.probe(0xABCD, &START).unwrap().score, 42);
    }

    #[test]
    fn test_shared_tt_packing_round_trips_every_field() {
        let shared = SharedTT::new(1);
        let mv = make_test_move();
        let limit = super::super::INFINITY + super::super::MAX_DEPTH as i32;
        let mut h = 0x0123_4567_89AB_CDEFu64;
        for score in [
            0,
            1,
            -1,
            100,
            -32_768,
            32_767,
            MATE_SCORE - 3,
            -(MATE_SCORE - 3),
            limit,
            -limit,
        ] {
            for depth in [0u8, 1, 63, 128, 255] {
                for ty in [
                    EntryType::Exact,
                    EntryType::LowerBound,
                    EntryType::UpperBound,
                ] {
                    for eval in [
                        None,
                        Some(0),
                        Some(-1),
                        Some(i16::MAX as i32),
                        Some(i16::MIN as i32 + 1),
                    ] {
                        for best in [None, Some(mv)] {
                            h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
                            shared.store(h, score, depth, ty, best, eval);
                            let e = shared.probe(h, &START).expect("stored entry");
                            assert_eq!(
                                (
                                    e.hash,
                                    e.score,
                                    e.depth,
                                    e.entry_type,
                                    e.best_move,
                                    e.static_eval()
                                ),
                                (h, score, depth, ty, best, eval)
                            );
                        }
                    }
                }
            }
        }
    }

    /// The PV flag takes bit 29, freed by the 5-bit age: it round-trips in both tables next to
    /// every other field at their extremes (the oldest age, the most negative score), a plain
    /// `store` clears it, and a quiescence store over a depth-0 entry keeps the position's own
    /// flag.
    #[test]
    fn pv_flag_round_trips_without_touching_the_other_fields() {
        let mv = make_test_move();
        let mut tt = TranspositionTable::new(1);
        let shared = SharedTT::new(1);
        for _ in 0..AGE_MASK {
            tt.new_search();
            shared.new_search();
        }
        let score = -PACKED_SCORE_MAX;
        for (i, pv) in [true, false, true].into_iter().enumerate() {
            let h = 0x1234_5678_9ABC_DEF0u64 ^ i as u64;
            tt.store_pv(h, score, 255, EntryType::UpperBound, Some(mv), Some(-1), pv);
            shared.store_pv(h, score, 255, EntryType::UpperBound, Some(mv), Some(-1), pv);
            for e in [tt.probe(h, &START), shared.probe(h, &START)] {
                let e = e.expect("stored entry");
                assert_eq!(
                    (e.is_pv, e.score, e.depth, e.entry_type, e.age),
                    (pv, score, 255, EntryType::UpperBound, AGE_MASK)
                );
                assert_eq!((e.best_move, e.static_eval()), (Some(mv), Some(-1)));
            }
        }

        let h = 0x0BAD_F00D_DEAD_BEEFu64;
        tt.store_pv(h, 10, 0, EntryType::Exact, None, None, true);
        tt.store_qs(h, 20, EntryType::LowerBound, None);
        let e = tt.probe(h, &START).unwrap();
        assert_eq!((e.is_pv, e.score), (true, 20), "qsearch kept the flag");
        tt.store(h, 30, 5, EntryType::Exact, None, None);
        assert!(
            !tt.probe(h, &START).unwrap().is_pv,
            "a plain store clears it"
        );

        shared.store_pv(h, 10, 0, EntryType::Exact, None, None, true);
        shared.store_qs(h, 20, EntryType::LowerBound, None);
        let e = shared.probe(h, &START).unwrap();
        assert_eq!((e.is_pv, e.score), (true, 20), "qsearch kept the flag");
        // A quiescence store over another position does not inherit its flag.
        let other = h ^ 0x10_0000;
        assert_eq!(shared.index(other), shared.index(h));
        shared.store_qs(other, 5, EntryType::Exact, None);
        assert!(!shared.probe(other, &START).unwrap().is_pv);
    }

    #[test]
    fn test_shared_tt_age_wraps_with_the_packed_field() {
        let shared = SharedTT::new(1);
        let h = 0x0BAD_F00D_DEAD_BEEFu64;
        for _ in 0..(1u32 << AGE_BITS) + 5 {
            shared.new_search();
            shared.store(h, 1, 1, EntryType::Exact, None, None);
            assert_eq!(shared.probe(h, &START).unwrap().age, shared.age());
            assert!(shared.hashfull() > 0 || shared.len() > 1000);
        }
        assert_eq!(shared.age(), 5);
    }

    /// Every legal move of positions full of special moves (castling both ways, en passant,
    /// promotions with and without capture) survives the 14-bit form exactly.
    #[test]
    fn test_shared_tt_move_round_trips_through_the_board() {
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
            "4k3/1P6/8/8/8/8/6p1/4K2R b K - 0 1",
            "1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1",
        ];
        let mut checked = 0;
        for fen in fens {
            let mut board = Board::from_fen(fen).unwrap();
            let mut rng = 0xDEAD_BEEF_u64 ^ fen.len() as u64;
            // The position itself, then a short random walk from it.
            for _ in 0..40 {
                let legal = board.generate_legal_moves();
                if legal.is_empty() {
                    break;
                }
                for &mv in &legal {
                    assert_eq!(unpack_move(pack_move(Some(mv)), &board), Some(mv), "{fen}");
                    checked += 1;
                }
                board.make_move(legal[(xorshift(&mut rng) % legal.len() as u64) as usize]);
            }
        }
        assert!(checked > 1000);
        assert_eq!(pack_move(None), 0);
        assert_eq!(unpack_move(0, &START), None);
    }

    #[test]
    fn shared_entry_is_two_atomic_words() {
        // 16 bytes: four slots per cache line, ready for buckets.
        assert_eq!(std::mem::size_of::<SharedEntry>(), 16);
    }

    #[test]
    fn test_shared_tt_age_and_clear() {
        let shared = SharedTT::new(1);
        let hash: u64 = 0x123456789ABCDEF0;

        shared.store(hash, 100, 10, EntryType::Exact, None, None);
        shared.new_search();
        assert_eq!(shared.age(), 1);
        // Old entry replaced regardless of depth after an age bump.
        shared.store(hash, 200, 3, EntryType::Exact, None, None);
        assert_eq!(shared.probe(hash, &START).unwrap().score, 200);

        assert!(!shared.is_empty());
        shared.clear();
        assert!(shared.is_empty());
        assert_eq!(shared.age(), 0);
        assert!(shared.probe(hash, &START).is_none());
    }

    #[test]
    fn static_eval_fits_in_the_padding() {
        // The packed private slot is 16 bytes; the entry count is still sized as the
        // old 24-byte entry's, so the search tree at a given Hash size is unchanged.
        assert_eq!(std::mem::size_of::<CompactEntry>(), 16);
        assert_eq!(PRIVATE_ENTRY_BYTES, 24);
    }

    #[test]
    fn static_eval_is_stored_and_kept_for_the_same_position() {
        let mut tt = TranspositionTable::new(1);
        let shared = SharedTT::new(1);
        let (h, other) = (
            0x1234_5678_9ABC_DEF0u64,
            0x1234_5678_9ABC_DEF0u64 + (1 << 40),
        );

        tt.store(h, 10, 3, EntryType::Exact, None, Some(-57));
        shared.store(h, 10, 3, EntryType::Exact, None, Some(-57));
        assert_eq!(tt.probe(h, &START).unwrap().static_eval(), Some(-57));
        assert_eq!(shared.probe(h, &START).unwrap().static_eval(), Some(-57));

        // A later store of the same position without an eval (in check) keeps it.
        tt.store(h, 20, 4, EntryType::Exact, None, None);
        shared.store(h, 20, 4, EntryType::Exact, None, None);
        tt.store_qs(h, 30, EntryType::Exact, None);
        shared.store_qs(h, 30, EntryType::Exact, None);
        assert_eq!(tt.probe(h, &START).unwrap().static_eval(), Some(-57));
        assert_eq!(shared.probe(h, &START).unwrap().static_eval(), Some(-57));

        // Another position taking the slot does not inherit it.
        tt.store(other, 0, 9, EntryType::Exact, None, None);
        shared.store(other, 0, 9, EntryType::Exact, None, None);
        assert_eq!(tt.probe(other, &START).unwrap().static_eval(), None);
        assert_eq!(shared.probe(other, &START).unwrap().static_eval(), None);

        // Values outside i16 are not stored rather than truncated.
        tt.store(h, 0, 9, EntryType::Exact, None, Some(40_000));
        assert_eq!(tt.probe(h, &START).unwrap().static_eval(), None);
        tt.store(h, 0, 9, EntryType::Exact, None, Some(i16::MIN as i32));
        assert_eq!(tt.probe(h, &START).unwrap().static_eval(), None);
        tt.store(h, 0, 9, EntryType::Exact, None, Some(i16::MAX as i32));
        assert_eq!(
            tt.probe(h, &START).unwrap().static_eval(),
            Some(i16::MAX as i32)
        );
    }
}
