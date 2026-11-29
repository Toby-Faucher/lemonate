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

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

/// Default table size in megabytes.
pub const DEFAULT_TABLE_SIZE_MB: usize = 64;

/// Minimum table size in entries.
const MIN_TABLE_SIZE: usize = 1024;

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

    /// Check if the stored score can be used for the given alpha-beta bounds.
    ///
    /// Returns `Some(score)` if the entry provides a cutoff, `None` otherwise.
    #[inline]
    pub fn get_score(&self, alpha: i32, beta: i32) -> Option<i32> {
        match self.entry_type {
            EntryType::Exact => Some(self.score),
            EntryType::LowerBound => {
                if self.score >= beta {
                    Some(self.score)
                } else {
                    None
                }
            }
            EntryType::UpperBound => {
                if self.score <= alpha {
                    Some(self.score)
                } else {
                    None
                }
            }
        }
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
            eval: EVAL_NONE,
        }
    }
}

/// The single-threaded transposition table: the same bucketed table as [`SharedTT`], owned by
/// one search. Relaxed atomics compile to plain loads and stores, so it costs nothing to share
/// the code, and both searches see exactly the same replacement and packing.
pub struct TranspositionTable {
    table: SharedTT,
}

impl TranspositionTable {
    /// Create a new transposition table with the given size in MB.
    pub fn new(size_mb: usize) -> Self {
        Self { table: SharedTT::new(size_mb) }
    }

    /// Clear all entries in the table.
    pub fn clear(&mut self) {
        self.table.clear();
    }

    /// Increment the age counter for a new search.
    ///
    /// Call this at the start of each new search from root.
    pub fn new_search(&mut self) {
        self.table.new_search();
    }

    /// Probe for `board`'s position (`hash` is its position hash). See [`SharedTT::probe`].
    #[inline]
    pub fn probe(&self, hash: u64, board: &Board) -> Option<TranspositionEntry> {
        self.table.probe(hash, board)
    }

    /// Store a search result. See [`SharedTT::store`].
    #[inline]
    pub fn store(
        &mut self,
        hash: u64,
        score: i32,
        depth: u8,
        entry_type: EntryType,
        best_move: Option<Move>,
        eval: Option<i32>,
    ) {
        self.table.store(hash, score, depth, entry_type, best_move, eval);
    }

    /// Store a quiescence result. See [`SharedTT::store_qs`].
    #[inline]
    pub fn store_qs(&mut self, hash: u64, score: i32, entry_type: EntryType, eval: Option<i32>) {
        self.table.store_qs(hash, score, entry_type, eval);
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

    /// Get the hash table usage permille (0-1000).
    pub fn hashfull(&self) -> u16 {
        self.table.hashfull()
    }

    /// Resize the table to a new size in MB. This clears all existing entries.
    pub fn resize(&mut self, size_mb: usize) {
        // Free the old table first: both at once could need twice the memory.
        self.table = SharedTT::new(0);
        self.table = SharedTT::new(size_mb);
    }

    /// Get the number of entries (slots) in the table.
    pub fn len(&self) -> usize {
        self.table.len()
    }

    /// Check if the table is empty (no entries stored).
    pub fn is_empty(&self) -> bool {
        self.table.is_empty()
    }

    /// Get the current age counter (modulo `1 << AGE_BITS`).
    pub fn age(&self) -> u8 {
        self.table.age()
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
// | 24-29 | age        | the table's age counts modulo 64                              |
// | 30-47 | score      | 18-bit two's complement: holds +-131071, scores stay < 102000 |
// | 48-63 | static eval| `i16`, `EVAL_NONE` when unknown                               |
//
// The move keeps only its squares and promotion piece; the rest of `Move` (moving piece,
// captured piece, move type) is read back from the board at probe time, as the position the
// entry belongs to is the one being probed. The table is sized by this 16-byte slot, which for a
// power-of-two `Hash` gives the same entry count as the private table's 24-byte entries.
// ---------------------------------------------------------------------------------------------

/// Bits of the shared table's age; the age counter wraps at `1 << AGE_BITS`.
const AGE_BITS: u32 = 6;
const AGE_MASK: u8 = (1 << AGE_BITS) - 1;

const MOVE_SHIFT: u32 = 0;
const BOUND_SHIFT: u32 = 14;
const DEPTH_SHIFT: u32 = 16;
const AGE_SHIFT: u32 = 24;
const SCORE_SHIFT: u32 = 30;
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
        PieceType::Pawn if to.rank() == 0 || to.rank() == 7 => MoveType::Promotion(match bits >> 12 & 3 {
            0 => PieceType::Knight,
            1 => PieceType::Bishop,
            2 => PieceType::Rook,
            _ => PieceType::Queen,
        }),
        PieceType::Pawn if captured.is_none() && from.file() != to.file() => {
            captured = Some(Piece { piece_type: PieceType::Pawn, color: piece.color.opposite() });
            MoveType::EnPassant
        }
        PieceType::King if from.file().abs_diff(to.file()) == 2 => MoveType::Castle,
        _ if captured.is_some() => MoveType::Capture,
        _ => MoveType::Normal,
    };
    Some(Move { from, to, move_type, piece, captured })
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
) -> u64 {
    debug_assert!(score.abs() <= PACKED_SCORE_MAX, "TT score {score} out of range");
    let score = score.clamp(-PACKED_SCORE_MAX, PACKED_SCORE_MAX) as u32 as u64
        & ((1 << SCORE_BITS) - 1);
    best_move << MOVE_SHIFT
        | pack_bound(entry_type) << BOUND_SHIFT
        | (depth as u64) << DEPTH_SHIFT
        | ((age & AGE_MASK) as u64) << AGE_SHIFT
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
    fn eval(self) -> i16 {
        (self.data >> EVAL_SHIFT) as u16 as i16
    }
    #[inline]
    fn is_empty(self) -> bool {
        self.hash == 0 && self.depth() == 0
    }
    /// The eval to store for `hash`: the new one, else this entry's when it is the same position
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
        Self { key: AtomicU64::new(0), data: AtomicU64::new(0) }
    }

    /// Read the slot. The returned hash is `key ^ data`; after a torn read it matches no
    /// position that is probed for (see the section comment).
    #[inline]
    fn load(&self) -> Packed {
        let data = self.data.load(Ordering::Relaxed);
        let key = self.key.load(Ordering::Relaxed);
        Packed { hash: key ^ data, data }
    }

    #[inline]
    fn save(&self, hash: u64, data: u64) {
        self.data.store(data, Ordering::Relaxed);
        self.key.store(hash ^ data, Ordering::Relaxed);
    }
}

/// Slots per bucket: four 16-byte slots fill one 64-byte cache line.
pub const BUCKET_SLOTS: usize = 4;

/// One cache line of slots. A position may sit in any slot of the bucket its hash selects, so
/// a probe reads one line and a store chooses which of four entries to give up.
#[repr(C, align(64))]
struct Bucket {
    slots: [SharedEntry; BUCKET_SLOTS],
}

impl Bucket {
    fn new() -> Self {
        Self { slots: std::array::from_fn(|_| SharedEntry::new()) }
    }
}

/// How much a slot is worth keeping: its depth, minus 8 plies per search it is old. The slot
/// with the lowest worth in a bucket is the one replaced (empty slots are worth the least).
#[inline]
fn worth(entry: Packed, current_age: u8) -> i32 {
    if entry.is_empty() {
        return i32::MIN;
    }
    let age_distance = current_age.wrapping_sub(entry.age()) & AGE_MASK;
    entry.depth() as i32 - 8 * age_distance as i32
}

/// Thread-safe transposition table for Lazy SMP search, also the storage of the
/// single-threaded [`TranspositionTable`].
///
/// The table is an array of 64-byte buckets of [`BUCKET_SLOTS`] lockless 16-byte slots (see the
/// comment above `AGE_BITS`), so probes never wait and never see a torn entry. A store reads
/// the bucket, decides, and writes one slot without holding anything: when two workers store
/// to the same bucket at once, one wins or a slot is left unreadable until the next store, both
/// of which only cost a little search work. The table size is fixed at construction; resizing
/// means building a new table (done while no search is running).
pub struct SharedTT {
    buckets: Box<[Bucket]>,
    mask: usize,
    /// Search age, counted modulo `1 << AGE_BITS`.
    age: AtomicU8,
}

impl SharedTT {
    /// Create a new table for a `Hash` of `size_mb` MB. The slot count is what it was before
    /// buckets: the largest power of two below `size_mb` MB / 16 bytes, which for a
    /// power-of-two `Hash` is half of it. Using the whole `Hash` is a separate change.
    pub fn new(size_mb: usize) -> Self {
        let bytes = size_mb.saturating_mul(1024 * 1024);
        let slots = (bytes / std::mem::size_of::<SharedEntry>()).max(MIN_TABLE_SIZE);
        let slots = (slots.next_power_of_two() >> 1).max(MIN_TABLE_SIZE);
        let buckets = slots / BUCKET_SLOTS;
        Self {
            buckets: (0..buckets).map(|_| Bucket::new()).collect(),
            mask: buckets - 1,
            age: AtomicU8::new(0),
        }
    }

    /// Clear all entries (call when no search is running).
    pub fn clear(&self) {
        for bucket in self.buckets.iter() {
            for slot in &bucket.slots {
                slot.save(0, 0);
            }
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
            .update(Ordering::Relaxed, Ordering::Relaxed, |age| age.wrapping_add(1) & AGE_MASK);
    }

    /// The bucket for `hash`.
    #[inline]
    fn bucket(&self, hash: u64) -> &Bucket {
        &self.buckets[(hash as usize) & self.mask]
    }

    /// Probe the table for `board`'s position (`hash` is its position hash), returning an owned
    /// copy of the entry on a full hash match. Never returns torn data.
    #[inline(never)]
    pub fn probe(&self, hash: u64, board: &Board) -> Option<TranspositionEntry> {
        self.bucket(hash)
            .slots
            .iter()
            .map(SharedEntry::load)
            .find(|slot| slot.hash == hash && !slot.is_empty())
            .map(|slot| slot.unpack(board))
    }

    /// The slot to write for `hash`, and what it holds now: the slot already holding this
    /// position if there is one, otherwise the one least worth keeping.
    #[inline]
    fn slot_for(&self, hash: u64, current_age: u8) -> (&SharedEntry, Packed) {
        let bucket = self.bucket(hash);
        let mut victim = (&bucket.slots[0], bucket.slots[0].load());
        let mut victim_worth = i32::MAX;
        for slot in &bucket.slots {
            let entry = slot.load();
            if entry.hash == hash && !entry.is_empty() {
                return (slot, entry);
            }
            let w = worth(entry, current_age);
            if w < victim_worth {
                victim = (slot, entry);
                victim_worth = w;
            }
        }
        victim
    }

    /// Store a search result.
    ///
    /// The same position is overwritten unless the stored result is from this search and
    /// deeper (so shallow aspiration re-searches don't overwrite deeper results). Otherwise the
    /// least valuable slot of the bucket is replaced (see `worth`).
    #[inline(never)]
    pub fn store(
        &self,
        hash: u64,
        score: i32,
        depth: u8,
        entry_type: EntryType,
        best_move: Option<Move>,
        eval: Option<i32>,
    ) {
        let current_age = self.age.load(Ordering::Relaxed);
        let (slot, existing) = self.slot_for(hash, current_age);
        let same = existing.hash == hash && !existing.is_empty();

        if !same || existing.age() != current_age || depth >= existing.depth() {
            // Keep the best move from the existing entry for the same position if we have none.
            let best_move = match pack_move(best_move) {
                0 if same => existing.move_bits(),
                packed => packed,
            };
            let eval = existing.keep_eval(hash, eval);
            slot.save(hash, pack_data(score, depth, entry_type, best_move, current_age, eval));
        }
    }

    /// Store a quiescence result (depth 0) without evicting search results.
    ///
    /// Quiescence nodes vastly outnumber interior nodes, so a quiescence entry only takes a
    /// slot that is empty, stale, or itself depth 0, and never pushes a deeper entry of this
    /// search out of the bucket.
    #[inline(never)]
    pub fn store_qs(&self, hash: u64, score: i32, entry_type: EntryType, eval: Option<i32>) {
        let current_age = self.age.load(Ordering::Relaxed);
        let (slot, existing) = self.slot_for(hash, current_age);
        if existing.is_empty() || existing.age() != current_age || existing.depth() == 0 {
            let same = existing.hash == hash && !existing.is_empty();
            let best_move = if same { existing.move_bits() } else { 0 };
            let eval = existing.keep_eval(hash, eval);
            slot.save(hash, pack_data(score, 0, entry_type, best_move, current_age, eval));
        }
    }

    /// Get the hash table usage permille (0-1000): entries of this search among the first
    /// 1000 slots.
    pub fn hashfull(&self) -> u16 {
        let current_age = self.age.load(Ordering::Relaxed);
        let slots = self.buckets.iter().flat_map(|b| b.slots.iter()).take(1000);
        let (mut sampled, mut filled) = (0usize, 0usize);
        for slot in slots {
            let entry = slot.load();
            sampled += 1;
            filled += usize::from(!entry.is_empty() && entry.age() == current_age);
        }
        ((filled * 1000) / sampled) as u16
    }

    /// Get the number of entries (slots) in the table.
    pub fn len(&self) -> usize {
        self.buckets.len() * BUCKET_SLOTS
    }

    /// Check if the table is empty (no entries stored).
    pub fn is_empty(&self) -> bool {
        self.buckets.iter().flat_map(|b| b.slots.iter()).all(|e| e.load().is_empty())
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
        assert_eq!(tt.probe(hash, &START).unwrap().depth, 3);   // Original depth preserved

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

    /// The `k`-th position that shares `base`'s bucket: only bits above the bucket mask differ.
    fn same_bucket(tt: &TranspositionTable, base: u64, k: u64) -> u64 {
        base ^ ((k * tt.len() as u64) << 8)
    }

    #[test]
    fn a_bucket_holds_four_colliding_positions() {
        let mut tt = TranspositionTable::new(1);
        let base: u64 = 0x1234_5678_9ABC_DEF0;
        for k in 0..BUCKET_SLOTS as u64 {
            tt.store(same_bucket(&tt, base, k), k as i32, 5, EntryType::Exact, None, None);
        }
        for k in 0..BUCKET_SLOTS as u64 {
            assert_eq!(tt.probe(same_bucket(&tt, base, k), &START).map(|e| e.score), Some(k as i32));
        }
    }

    #[test]
    fn a_full_bucket_gives_up_its_shallowest_entry() {
        let mut tt = TranspositionTable::new(1);
        let base: u64 = 0x1234_5678_9ABC_DEF0;
        for (k, depth) in [(0, 9), (1, 3), (2, 7), (3, 5)] {
            tt.store(same_bucket(&tt, base, k), 0, depth, EntryType::Exact, None, None);
        }
        tt.store(same_bucket(&tt, base, 4), 0, 1, EntryType::Exact, None, None);
        assert!(tt.probe(same_bucket(&tt, base, 1), &START).is_none(), "depth 3 should go");
        for k in [0, 2, 3, 4] {
            assert!(tt.probe(same_bucket(&tt, base, k), &START).is_some(), "position {k} lost");
        }
    }

    #[test]
    fn old_entries_go_before_shallow_new_ones() {
        let mut tt = TranspositionTable::new(1);
        let base: u64 = 0x1234_5678_9ABC_DEF0;
        tt.store(same_bucket(&tt, base, 0), 0, 6, EntryType::Exact, None, None);
        tt.new_search();
        for k in 1..BUCKET_SLOTS as u64 {
            tt.store(same_bucket(&tt, base, k), 0, 2, EntryType::Exact, None, None);
        }
        // The depth-6 entry is one search old: worth 6 - 8 = -2, below the fresh depth-2 ones.
        tt.store(same_bucket(&tt, base, 9), 0, 1, EntryType::Exact, None, None);
        assert!(tt.probe(same_bucket(&tt, base, 0), &START).is_none());
        assert!(tt.probe(same_bucket(&tt, base, 9), &START).is_some());
    }

    #[test]
    fn a_position_is_updated_in_its_own_slot() {
        let mut tt = TranspositionTable::new(1);
        let base: u64 = 0x1234_5678_9ABC_DEF0;
        for k in 0..BUCKET_SLOTS as u64 {
            tt.store(same_bucket(&tt, base, k), 0, 4, EntryType::Exact, None, None);
        }
        // Deeper result for the third position: it must not take another position's slot.
        tt.store(same_bucket(&tt, base, 2), 77, 8, EntryType::Exact, None, None);
        for k in 0..BUCKET_SLOTS as u64 {
            let e = tt.probe(same_bucket(&tt, base, k), &START).expect("all four kept");
            assert_eq!(e.score, if k == 2 { 77 } else { 0 });
        }
    }

    #[test]
    fn test_store_qs_does_not_evict_deeper_entries() {
        let mut tt = TranspositionTable::new(1);
        let base: u64 = 0x1234_5678_9ABC_DEF0;
        for k in 0..BUCKET_SLOTS as u64 {
            tt.store(same_bucket(&tt, base, k), 100, 6, EntryType::Exact, None, None);
        }
        let other = same_bucket(&tt, base, 7);
        tt.store_qs(other, 7, EntryType::Exact, None);
        for k in 0..BUCKET_SLOTS as u64 {
            let kept = tt.probe(same_bucket(&tt, base, k), &START).expect("deep entries must survive a quiescence store");
            assert_eq!((kept.score, kept.depth), (100, 6));
        }
        assert!(tt.probe(other, &START).is_none());
    }

    #[test]
    fn test_store_qs_replaces_empty_stale_and_shallow_slots() {
        let mut tt = TranspositionTable::new(1);
        let base: u64 = 0x1234_5678_9ABC_DEF0;
        let n = tt.len() as u64;
        let pos = |k: u64| base ^ ((k * n) << 8);
        let a = pos(0);

        tt.store_qs(a, 5, EntryType::Exact, None); // empty slot
        assert_eq!(tt.probe(a, &START).unwrap().depth, 0);

        // A bucket full of deep entries except one depth-0 slot: quiescence takes that one.
        for k in 1..BUCKET_SLOTS as u64 {
            tt.store(pos(k), 100, 6, EntryType::Exact, None, None);
        }
        tt.store_qs(pos(9), 9, EntryType::UpperBound, None);
        assert_eq!(tt.probe(pos(9), &START).unwrap().score, 9);
        assert!(tt.probe(a, &START).is_none());

        tt.new_search();
        tt.store_qs(pos(10), 11, EntryType::Exact, None); // stale entries may be taken over
        assert_eq!(tt.probe(pos(10), &START).unwrap().score, 11);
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
        assert_eq!(entry.get_score(-1000, 1000), Some(100));
        assert_eq!(entry.get_score(200, 300), Some(100));

        // Lower bound (fail high): score >= beta means we can cutoff.
        let entry = TranspositionEntry::new(1, 100, 5, EntryType::LowerBound, None, 0);
        assert_eq!(entry.get_score(-1000, 150), None); // score < beta, no cutoff
        assert_eq!(entry.get_score(-1000, 100), Some(100)); // score == beta, cutoff
        assert_eq!(entry.get_score(-1000, 80), Some(100)); // score > beta, cutoff

        // Upper bound (fail low): score <= alpha means we can cutoff.
        let entry = TranspositionEntry::new(1, 100, 5, EntryType::UpperBound, None, 0);
        assert_eq!(entry.get_score(50, 1000), None); // score > alpha, no cutoff
        assert_eq!(entry.get_score(100, 1000), Some(100)); // score == alpha, cutoff
        assert_eq!(entry.get_score(120, 1000), Some(100)); // score < alpha, cutoff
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
            (0x0BADF00DDEADBEEFu64, 300, 8, EntryType::UpperBound, Some(mv)),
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
        let moves: Vec<Move> = START.generate_legal_moves().into_iter().take(VARIANTS as usize).collect();
        let score = |k: u64, v: u64| (k as i32 * 1000 + v as i32) * if v.is_multiple_of(2) { 1 } else { -1 };
        let eval = |k: u64, v: u64| -(k as i32 * 100 + v as i32 * 7);
        let bound = |v: u64| [EntryType::Exact, EntryType::LowerBound, EntryType::UpperBound][v as usize % 3];
        let hits = Arc::new(AtomicUsize::new(0));

        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let (tt, hits, moves) = (Arc::clone(&shared), Arc::clone(&hits), moves.clone());
                std::thread::spawn(move || {
                    let mut rng = 0x9E37_79B9_7F4A_7C15u64 ^ ((t as u64 + 1) * 0x1234_5678_9ABC_DEF1);
                    for _ in 0..iters {
                        let r = xorshift(&mut rng);
                        let k = r % POSITIONS;
                        if r >> 8 & 1 == 0 {
                            let v = (r >> 16) % VARIANTS;
                            let mv = Some(moves[v as usize]);
                            tt.store(hash(k), score(k, v), v as u8, bound(v), mv, Some(eval(k, v)));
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
        assert!(hits.load(Ordering::Relaxed) > iters / 10, "too few hits: {hits:?}");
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
        for score in [0, 1, -1, 100, -32_768, 32_767, MATE_SCORE - 3, -(MATE_SCORE - 3), limit, -limit] {
            for depth in [0u8, 1, 63, 128, 255] {
                for ty in [EntryType::Exact, EntryType::LowerBound, EntryType::UpperBound] {
                    for eval in [None, Some(0), Some(-1), Some(i16::MAX as i32), Some(i16::MIN as i32 + 1)] {
                        for best in [None, Some(mv)] {
                            h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
                            shared.store(h, score, depth, ty, best, eval);
                            let e = shared.probe(h, &START).expect("stored entry");
                            assert_eq!(
                                (e.hash, e.score, e.depth, e.entry_type, e.best_move, e.static_eval()),
                                (h, score, depth, ty, best, eval)
                            );
                        }
                    }
                }
            }
        }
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
        // The eval must not grow the entry: the entry count (and so the search tree at a
        // given Hash size) depends on it.
        assert_eq!(std::mem::size_of::<TranspositionEntry>(), 24);
    }

    #[test]
    fn static_eval_is_stored_and_kept_for_the_same_position() {
        let mut tt = TranspositionTable::new(1);
        let shared = SharedTT::new(1);
        let (h, other) = (0x1234_5678_9ABC_DEF0u64, 0x1234_5678_9ABC_DEF0u64 + (1 << 40));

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

        // With buckets, `other` took its own slot: `h` keeps its eval.
        assert_eq!(tt.probe(h, &START).unwrap().static_eval(), Some(-57));

        // Values outside i16 are not stored rather than truncated.
        let fresh = h ^ 0x5555;
        tt.store(fresh, 0, 9, EntryType::Exact, None, Some(40_000));
        assert_eq!(tt.probe(fresh, &START).unwrap().static_eval(), None);
        tt.store(fresh ^ 1, 0, 9, EntryType::Exact, None, Some(i16::MIN as i32));
        assert_eq!(tt.probe(fresh ^ 1, &START).unwrap().static_eval(), None);
        tt.store(fresh ^ 2, 0, 9, EntryType::Exact, None, Some(i16::MAX as i32));
        assert_eq!(tt.probe(fresh ^ 2, &START).unwrap().static_eval(), Some(i16::MAX as i32));
    }
}
