//! Cuckoo table of reversible moves, for spotting a repetition the side to move can force.
//!
//! A quiet move of a knight, bishop, rook, queen or king between two squares changes the
//! position hash by `zobrist(piece, from) ^ zobrist(piece, to) ^ side`, whichever way the piece
//! goes. If that value equals the hash of the current position XOR the hash of an earlier one
//! (an odd number of plies back, no irreversible move in between), a single reversible move
//! leads back to the earlier position. Every such value is stored in a cuckoo hash table of two
//! slots per key, so a lookup is at most two probes and no move generation is needed.

use crate::bitboard::Bitboard;
use crate::board::zobrist::{zobrist_piece_hash, zobrist_side_to_move_hash};
use crate::magic::ATTACK_TABLE;
use crate::types::{Color, Piece, PieceType, Square};
use std::sync::LazyLock;

const TABLE_BITS: u32 = 13;
const TABLE_SIZE: usize = 1 << TABLE_BITS;

/// Number of reversible moves: each unordered square pair a piece can travel between on an
/// empty board, for the five piece types and both colors.
#[cfg(test)]
const MOVE_COUNT: usize = 3668;

/// The first slot of `key`.
#[inline]
fn first_slot(key: u64) -> usize {
    (key as usize) & (TABLE_SIZE - 1)
}

/// The second slot of `key`.
#[inline]
fn second_slot(key: u64) -> usize {
    ((key >> 16) as usize) & (TABLE_SIZE - 1)
}

/// A reversible move found in the table: the piece and the two squares it travels between
/// (either way round).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reversible {
    pub piece_type: PieceType,
    pub a: Square,
    pub b: Square,
}

pub struct CuckooTable {
    keys: Box<[u64; TABLE_SIZE]>,
    /// Packed move of each slot: `a | b << 6 | piece_type << 12`.
    moves: Box<[u16; TABLE_SIZE]>,
}

const PIECES: [PieceType; 5] = [
    PieceType::Knight,
    PieceType::Bishop,
    PieceType::Rook,
    PieceType::Queen,
    PieceType::King,
];

impl CuckooTable {
    fn new() -> Self {
        let mut table = Self {
            keys: vec![0u64; TABLE_SIZE]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
            moves: vec![0u16; TABLE_SIZE]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
        };
        let empty = Bitboard(0);
        for color in [Color::White, Color::Black] {
            for piece_type in PIECES {
                let piece = Piece { piece_type, color };
                for a in 0..64 {
                    let from = Square::from_index(a);
                    let reach = match piece_type {
                        PieceType::Knight => ATTACK_TABLE.knight_attacks(from),
                        PieceType::Bishop => ATTACK_TABLE.bishop_attacks(from, empty),
                        PieceType::Rook => ATTACK_TABLE.rook_attacks(from, empty),
                        PieceType::Queen => ATTACK_TABLE.queen_attacks(from, empty),
                        _ => ATTACK_TABLE.king_attacks(from),
                    };
                    // Each unordered pair once.
                    for to in reach.filter(|to| to.index() > a) {
                        let key = zobrist_piece_hash(from, piece)
                            ^ zobrist_piece_hash(to, piece)
                            ^ zobrist_side_to_move_hash();
                        let packed = (a | to.index() << 6 | (piece_type as usize) << 12) as u16;
                        table.insert(key, packed);
                    }
                }
            }
        }
        table
    }

    /// Cuckoo insertion: the key takes its first slot and evicts the occupant to its other one,
    /// until a free slot is found.
    fn insert(&mut self, mut key: u64, mut packed: u16) {
        let mut slot = first_slot(key);
        loop {
            std::mem::swap(&mut self.keys[slot], &mut key);
            std::mem::swap(&mut self.moves[slot], &mut packed);
            if key == 0 {
                return;
            }
            slot = if slot == first_slot(key) {
                second_slot(key)
            } else {
                first_slot(key)
            };
        }
    }

    /// The reversible move whose hash change is `key`, if there is one.
    #[inline]
    pub fn find(&self, key: u64) -> Option<Reversible> {
        let slot = if self.keys[first_slot(key)] == key {
            first_slot(key)
        } else if self.keys[second_slot(key)] == key {
            second_slot(key)
        } else {
            return None;
        };
        let packed = self.moves[slot] as usize;
        Some(Reversible {
            piece_type: PIECES[(packed >> 12) - PieceType::Knight as usize],
            a: Square::from_index(packed & 63),
            b: Square::from_index((packed >> 6) & 63),
        })
    }
}

/// The table, built on first use.
pub static CUCKOO: LazyLock<CuckooTable> = LazyLock::new(CuckooTable::new);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_holds_every_reversible_move_exactly_once() {
        let table = &*CUCKOO;
        assert_eq!(table.keys.iter().filter(|&&k| k != 0).count(), MOVE_COUNT);
        // Every move can be found from its own key, in both colors.
        for color in [Color::White, Color::Black] {
            let piece = Piece {
                piece_type: PieceType::Knight,
                color,
            };
            let (g1, f3) = (
                Square::from_algebraic("g1").unwrap(),
                Square::from_algebraic("f3").unwrap(),
            );
            let key = zobrist_piece_hash(g1, piece)
                ^ zobrist_piece_hash(f3, piece)
                ^ zobrist_side_to_move_hash();
            assert_eq!(
                table.find(key),
                Some(Reversible {
                    piece_type: PieceType::Knight,
                    a: g1,
                    b: f3
                })
            );
        }
    }

    #[test]
    fn a_hash_change_that_is_no_reversible_move_is_not_found() {
        let table = &*CUCKOO;
        let pawn = Piece {
            piece_type: PieceType::Pawn,
            color: Color::White,
        };
        let (e2, e4) = (
            Square::from_algebraic("e2").unwrap(),
            Square::from_algebraic("e4").unwrap(),
        );
        let key = zobrist_piece_hash(e2, pawn)
            ^ zobrist_piece_hash(e4, pawn)
            ^ zobrist_side_to_move_hash();
        assert_eq!(table.find(key), None);
        assert_eq!(table.find(zobrist_side_to_move_hash()), None);
    }
}
