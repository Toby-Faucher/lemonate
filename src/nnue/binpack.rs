//! Reader for Stockfish's `.binpack` training data (the format of the `official-stockfish`
//! datasets on Hugging Face), written for lemonate from the public format descriptions. It
//! decodes games into positions with a move, a score and a game result; `import-binpack` turns
//! those into the 32-byte records of [`super::data`].
//!
//! Sources: two documents, and the data. No code of another implementation (Stockfish's tools
//! branch, the `sfbinpack` crate, nnue_data_compress) was read or used.
//! - Stockfish `tools` branch, `docs/binpack.md`: the file, block, chain, stem, movetext and
//!   score layout, and the signed-to-unsigned score mapping.
//! - chess_pos_db, `docs/bcgn/variable_length.md`: how a move is packed into the fewest bits
//!   (index of the moved piece among its side's pieces, then the index of the move among that
//!   piece's destinations), which the movetext of a chain uses.
//! - What those documents only link to or leave open (the 24-byte packed position, the 2-byte
//!   packed move of a stem, the layout of the score code and the sign of the score difference)
//!   was written down from general knowledge of the format and corrected against the data. The
//!   check is strict: `tests/binpack_fixture.rs` reads a slice of a real file and needs every
//!   move to be legal in lemonate's own move generator and every chain to end on the byte where
//!   the next begins (the same holds for the whole of the 63 MB smallnet file, see
//!   `research/nnue/README.md`, "Stockfish binpack data"); a wrong layout fails within a few plies.
//!
//! # Layout
//!
//! ```text
//! file     := block*
//! block    := "BINP" size:u32le chain*              (size = bytes of chains)
//! chain    := stem count:u16be movetext
//! stem     := position:24 move:u16be score:u16be ply_result:u16be rule50:u16be
//! position := occupancy:u64be nibbles:16            (one nibble per piece, low nibble first)
//! movetext := (move score)*count, bit-packed from the top bit of each byte, then padded
//! ```
//!
//! A chain is one run of a game: the stem is its first position and the `count` movetext
//! plies are the moves played after it (each entry's own move is the one played in that
//! position). Scores are centipawn-like integers from the side to move's point of view. The
//! stem's is stored directly; each later one as the variable-length code of
//! `zigzag(current + previous)` in 16-bit arithmetic: the two scores have opposite points of
//! view, so for a steady evaluation the sum is small. `docs/binpack.md` gives the difference
//! as `-previous - current`; the files hold the opposite sign (with the documented one the
//! scores along a chain stop agreeing with Stockfish's own search after a few plies, with this
//! one they agree along whole games). The 16-bit wraparound matters too: the generator's "no
//! score" marker, 32002 ([`VALUE_NONE`]), is stored as a sum that does not fit 16 bits.
//! `ply_result` is the ply in the low 14 bits and the result of the stem's side to move (loss,
//! draw, win) in the top 2. Moves are always the index of the piece and then of its
//! pseudo-legal destination, whether or not the side to move is in check or the piece is pinned,
//! with one exception: the en passant square is a destination only if the en passant capture
//! is legal for at least one pawn (a pawn pinned to its king, or a king in check that the
//! capture does not resolve, does not count). A reader that offers it whenever a pawn attacks
//! the square reads one bit too many there and loses the rest of the chain; this happens once in
//! about 20 million entries (the first case in `data_pv-2_diff-100_nodes-5000.binpack` is in
//! block 113).
//!
//! Piece nibbles: `0..=11` are P p N n B b R r Q q K k (even white, odd black); `12` is a
//! pawn that may be captured en passant, `13` and `14` a white and a black rook that still has
//! a castling right, `15` the black king when Black is to move (otherwise the side to move is
//! White). Castling is stored as the king moving onto its own rook.

use crate::nnue::data::ChessBoard;
use crate::{ATTACK_TABLE, Bitboard, Color, Square};
use std::io::Read;

const EMPTY: u8 = 0xFF;
const NO_SQUARE: u8 = 64;
const PAWN: u8 = 0;
const KNIGHT: u8 = 1;
const BISHOP: u8 = 2;
const ROOK: u8 = 3;
const QUEEN: u8 = 4;
const KING: u8 = 5;

/// Score of an entry the generator marked as unusable (Stockfish's `VALUE_NONE`).
pub const VALUE_NONE: i16 = 32002;
/// Scores from here up (in magnitude) are mates or tablebase wins (`VALUE_MATE_IN_MAX_PLY`
/// is 31754 in Stockfish; this is a little lower so a drifted bound still catches them).
pub const MATE_BOUND: i16 = 31_000;

/// How a move is made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoveKind {
    Normal,
    /// `promo` holds the piece (1 knight, 2 bishop, 3 rook, 4 queen).
    Promotion,
    /// The king (`from`) moves onto its own rook (`to`).
    Castle,
    /// A pawn captures en passant; `to` is the empty square it lands on.
    EnPassant,
}

/// A move as the stem stores it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedMove {
    pub from: u8,
    pub to: u8,
    pub kind: MoveKind,
    pub promo: u8,
}

impl PackedMove {
    /// Decodes the 16 bits `kind:2 from:6 to:6 promo:2` (promo counted from the knight).
    pub fn from_u16(v: u16) -> PackedMove {
        let kind = match v >> 14 {
            0 => MoveKind::Normal,
            1 => MoveKind::Promotion,
            2 => MoveKind::Castle,
            _ => MoveKind::EnPassant,
        };
        PackedMove {
            from: ((v >> 8) & 63) as u8,
            to: ((v >> 2) & 63) as u8,
            kind,
            promo: if kind == MoveKind::Promotion {
                (v & 3) as u8 + KNIGHT
            } else {
                0
            },
        }
    }

    pub fn to_u16(self) -> u16 {
        let kind: u16 = match self.kind {
            MoveKind::Normal => 0,
            MoveKind::Promotion => 1,
            MoveKind::Castle => 2,
            MoveKind::EnPassant => 3,
        };
        let promo = if self.kind == MoveKind::Promotion {
            u16::from(self.promo - KNIGHT)
        } else {
            0
        };
        kind << 14 | u16::from(self.from) << 8 | u16::from(self.to) << 2 | promo
    }

    /// The move in UCI notation (a castling move as the king's two-square step).
    pub fn uci(&self) -> String {
        let sq = |s: u8| Square::from_index(usize::from(s)).to_algebraic();
        match self.kind {
            MoveKind::Castle => {
                let file = if self.to > self.from { b'g' } else { b'c' };
                format!("{}{}{}", sq(self.from), file as char, self.from / 8 + 1)
            }
            MoveKind::Promotion => format!(
                "{}{}{}",
                sq(self.from),
                sq(self.to),
                b"?nbrq"[usize::from(self.promo)] as char
            ),
            _ => format!("{}{}", sq(self.from), sq(self.to)),
        }
    }
}

/// A position with just what the format needs: pieces, side to move, castling rooks and the
/// en passant square.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pos {
    /// `colour << 3 | piece` per square, or [`EMPTY`].
    mailbox: [u8; 64],
    by_color: [u64; 2],
    by_type: [u64; 6],
    /// 0 White, 1 Black.
    stm: u8,
    /// The rook that still has a castling right, `[colour][0 = queen side, 1 = king side]`,
    /// or [`NO_SQUARE`].
    castle: [[u8; 2]; 2],
    /// The square a pawn that just double-stepped may be captured on, if a pawn attacks it.
    ep: u8,
}

fn bit(sq: u8) -> u64 {
    1u64 << sq
}

/// The `n`th (from 0) set bit of `bb`, as a square.
fn nth_square(mut bb: u64, n: u32) -> u8 {
    for _ in 0..n {
        bb &= bb - 1;
    }
    bb.trailing_zeros() as u8
}

fn knight_attacks(sq: u8) -> u64 {
    ATTACK_TABLE
        .knight_attacks(Square::from_index(usize::from(sq)))
        .0
}
fn king_attacks(sq: u8) -> u64 {
    ATTACK_TABLE
        .king_attacks(Square::from_index(usize::from(sq)))
        .0
}
fn bishop_attacks(sq: u8, occ: u64) -> u64 {
    ATTACK_TABLE
        .bishop_attacks(Square::from_index(usize::from(sq)), Bitboard(occ))
        .0
}
fn rook_attacks(sq: u8, occ: u64) -> u64 {
    ATTACK_TABLE
        .rook_attacks(Square::from_index(usize::from(sq)), Bitboard(occ))
        .0
}
fn pawn_attacks(sq: u8, color: u8) -> u64 {
    let c = if color == 0 {
        Color::White
    } else {
        Color::Black
    };
    ATTACK_TABLE
        .pawn_attacks(Square::from_index(usize::from(sq)), c)
        .0
}

impl Pos {
    fn empty() -> Pos {
        Pos {
            mailbox: [EMPTY; 64],
            by_color: [0; 2],
            by_type: [0; 6],
            stm: 0,
            castle: [[NO_SQUARE; 2]; 2],
            ep: NO_SQUARE,
        }
    }

    /// Decodes the 24-byte packed position of a stem.
    pub fn from_packed(b: &[u8; 24]) -> Result<Pos, String> {
        let occ = u64::from_be_bytes(b[0..8].try_into().unwrap());
        let n = occ.count_ones() as usize;
        if !(2..=32).contains(&n) {
            return Err(format!("{n} pieces in a packed position"));
        }
        let mut pos = Pos::empty();
        let mut rooks = [[None::<u8>; 2]; 2]; // the castling rooks found, per colour
        let mut rook_n = [0usize; 2];
        let mut ep_pawn = None;
        let mut rest = occ;
        for i in 0..n {
            let sq = rest.trailing_zeros() as u8;
            rest &= rest - 1;
            let nib = (b[8 + i / 2] >> (4 * (i & 1))) & 0xF;
            let (color, piece) = match nib {
                0..=11 => (nib & 1, nib >> 1),
                12 => {
                    // The pawn's colour follows from its rank: a White pawn that has just
                    // double-stepped stands on the fourth rank, a Black one on the fifth.
                    match sq / 8 {
                        3 => (0, PAWN),
                        4 => (1, PAWN),
                        _ => return Err(format!("en passant pawn on square {sq}")),
                    }
                }
                13 | 14 => (nib - 13, ROOK),
                _ => {
                    pos.stm = 1;
                    (1, KING)
                }
            };
            if piece == PAWN && !(8..56).contains(&sq) {
                return Err(format!("pawn on square {sq}"));
            }
            pos.put(sq, color, piece);
            match nib {
                12 => ep_pawn = Some((sq, color)),
                13 | 14 => {
                    let c = usize::from(color);
                    if rook_n[c] >= 2 {
                        return Err("more than two castling rooks".into());
                    }
                    rooks[c][rook_n[c]] = Some(sq);
                    rook_n[c] += 1;
                }
                _ => {}
            }
        }
        for c in 0..2 {
            if (pos.by_color[c] & pos.by_type[usize::from(KING)]).count_ones() != 1 {
                return Err("a side without exactly one king".into());
            }
        }
        for c in 0..2u8 {
            let ksq = (pos.by_color[usize::from(c)] & pos.by_type[usize::from(KING)])
                .trailing_zeros() as u8;
            for r in rooks[usize::from(c)].iter().flatten() {
                if r / 8 != ksq / 8 || ksq / 8 != c * 7 {
                    return Err(format!(
                        "castling rook {r} off the back rank of its king {ksq}"
                    ));
                }
                let side = usize::from(*r > ksq);
                if pos.castle[usize::from(c)][side] != NO_SQUARE {
                    return Err("two castling rooks on one side of the king".into());
                }
                pos.castle[usize::from(c)][side] = *r;
            }
        }
        if let Some((sq, color)) = ep_pawn {
            // The target square is behind the pawn, and must be empty.
            let target = if color == 0 { sq - 8 } else { sq + 8 };
            if pos.mailbox[usize::from(target)] != EMPTY {
                return Err("en passant target square is occupied".into());
            }
            pos.ep = target;
        }
        Ok(pos)
    }

    fn put(&mut self, sq: u8, color: u8, piece: u8) {
        self.mailbox[usize::from(sq)] = color << 3 | piece;
        self.by_color[usize::from(color)] |= bit(sq);
        self.by_type[usize::from(piece)] |= bit(sq);
    }

    fn remove(&mut self, sq: u8) -> u8 {
        let p = self.mailbox[usize::from(sq)];
        if p != EMPTY {
            self.mailbox[usize::from(sq)] = EMPTY;
            self.by_color[usize::from(p >> 3)] &= !bit(sq);
            self.by_type[usize::from(p & 7)] &= !bit(sq);
        }
        p
    }

    pub fn side_to_move(&self) -> Color {
        if self.stm == 0 {
            Color::White
        } else {
            Color::Black
        }
    }

    fn occupied(&self) -> u64 {
        self.by_color[0] | self.by_color[1]
    }

    /// Squares a pawn on `from` can go to (pushes, captures of enemy pieces, en passant).
    fn pawn_dests(&self, from: u8) -> u64 {
        let us = usize::from(self.stm);
        if from / 8 == if us == 0 { 7 } else { 0 } {
            return 0; // a pawn on its last rank cannot move (only a corrupt file has one)
        }
        let occ = self.occupied();
        let (step, start_rank): (i8, u8) = if us == 0 { (8, 1) } else { (-8, 6) };
        let mut d = 0;
        let one = (from as i8 + step) as u8;
        if occ & bit(one) == 0 {
            d |= bit(one);
            if from / 8 == start_rank {
                let two = (from as i8 + 2 * step) as u8;
                if occ & bit(two) == 0 {
                    d |= bit(two);
                }
            }
        }
        let ep = if self.ep == NO_SQUARE {
            0
        } else {
            bit(self.ep)
        };
        d | pawn_attacks(from, self.stm) & (self.by_color[1 - us] | ep)
    }

    /// Squares any piece but a pawn or king can reach, own pieces excluded (pins and checks are
    /// not looked at).
    fn piece_dests(&self, from: u8, piece: u8) -> u64 {
        let occ = self.occupied();
        let a = match piece {
            KNIGHT => knight_attacks(from),
            BISHOP => bishop_attacks(from, occ),
            ROOK => rook_attacks(from, occ),
            QUEEN => bishop_attacks(from, occ) | rook_attacks(from, occ),
            _ => king_attacks(from),
        };
        a & !self.by_color[usize::from(self.stm)]
    }

    /// The castling rooks of the side to move, long side first.
    fn castling_rooks(&self) -> impl Iterator<Item = u8> {
        self.castle[usize::from(self.stm)]
            .into_iter()
            .filter(|&r| r != NO_SQUARE)
    }

    /// Reads one movetext move for the side to move.
    fn read_move(&self, bits: &mut BitCursor) -> Result<PackedMove, String> {
        let us = usize::from(self.stm);
        let ours = self.by_color[us];
        let n = ours.count_ones();
        if n == 0 {
            return Err("the side to move has no pieces".into());
        }
        let idx = bits.read(bits_for(n - 1))?;
        if idx >= n {
            return Err(format!("piece index {idx} of {n}"));
        }
        let from = nth_square(ours, idx);
        let piece = self.mailbox[usize::from(from)] & 7;
        let no_moves = || format!("a {piece} on {from} with no moves");
        match piece {
            PAWN => {
                let d = self.pawn_dests(from);
                let count = d.count_ones();
                if count == 0 {
                    return Err(no_moves());
                }
                if from / 8 == if us == 0 { 6 } else { 1 } {
                    let id = bits.read(bits_for(count * 4 - 1))?;
                    if id >= count * 4 {
                        return Err(format!("promotion index {id} of {}", count * 4));
                    }
                    Ok(PackedMove {
                        from,
                        to: nth_square(d, id / 4),
                        kind: MoveKind::Promotion,
                        promo: (id % 4) as u8 + KNIGHT,
                    })
                } else {
                    let id = bits.read(bits_for(count - 1))?;
                    if id >= count {
                        return Err(format!("pawn move index {id} of {count}"));
                    }
                    let to = nth_square(d, id);
                    let kind = if to == self.ep {
                        MoveKind::EnPassant
                    } else {
                        MoveKind::Normal
                    };
                    Ok(PackedMove {
                        from,
                        to,
                        kind,
                        promo: 0,
                    })
                }
            }
            KING => {
                let d = self.piece_dests(from, KING);
                let count = d.count_ones();
                let castles = self.castling_rooks().count() as u32;
                if count + castles == 0 {
                    return Err(no_moves());
                }
                let id = bits.read(bits_for(count + castles - 1))?;
                if id < count {
                    Ok(PackedMove {
                        from,
                        to: nth_square(d, id),
                        kind: MoveKind::Normal,
                        promo: 0,
                    })
                } else if id < count + castles {
                    let to = self.castling_rooks().nth((id - count) as usize).unwrap();
                    Ok(PackedMove {
                        from,
                        to,
                        kind: MoveKind::Castle,
                        promo: 0,
                    })
                } else {
                    Err(format!("king move index {id} of {}", count + castles))
                }
            }
            _ => {
                let d = self.piece_dests(from, piece);
                let count = d.count_ones();
                if count == 0 {
                    return Err(no_moves());
                }
                let id = bits.read(bits_for(count - 1))?;
                if id >= count {
                    return Err(format!("piece move index {id} of {count}"));
                }
                Ok(PackedMove {
                    from,
                    to: nth_square(d, id),
                    kind: MoveKind::Normal,
                    promo: 0,
                })
            }
        }
    }

    /// Whether `mv` is a legal move here: it passes [`Pos::check_move`], does not leave the mover's
    /// king attacked and, for a castling move, the king is not in check, does not cross an attacked
    /// square and the squares between king and rook are empty.
    pub fn is_legal(&self, mv: PackedMove) -> bool {
        if self.check_move(mv).is_err() {
            return false;
        }
        let us = self.stm;
        if mv.kind != MoveKind::Castle {
            let mut after = self.clone();
            after.apply(mv);
            return !after.king_attacked(us);
        }
        if self.king_attacked(us) {
            return false;
        }
        let rank = mv.from / 8 * 8;
        let long = mv.to < mv.from;
        let king_to = rank + if long { 2 } else { 6 };
        let rook_to = rank + if long { 3 } else { 5 };
        let lo = mv.from.min(mv.to).min(king_to).min(rook_to);
        let hi = mv.from.max(mv.to).max(king_to).max(rook_to);
        if (lo..=hi)
            .any(|sq| sq != mv.from && sq != mv.to && self.mailbox[usize::from(sq)] != EMPTY)
        {
            return false;
        }
        // The king's way, its start square included, is not attacked.
        (mv.from.min(king_to)..=mv.from.max(king_to)).all(|sq| {
            let mut p = self.clone();
            p.remove(mv.from);
            p.put(sq, us, KING);
            !p.king_attacked(us)
        })
    }

    /// Checks that `mv` can be made here: it moves a piece of the side to move, never onto one
    /// of its own pieces (a castling move onto its own rook apart), and its kind fits the piece.
    /// The decoder only makes such moves; a stem's is read as it is, so it is checked.
    fn check_move(&self, mv: PackedMove) -> Result<(), String> {
        let p = self.mailbox[usize::from(mv.from)];
        if p == EMPTY || p >> 3 != self.stm {
            return Err(format!(
                "{} does not start on a piece of the side to move",
                mv.uci()
            ));
        }
        let own_target = self.by_color[usize::from(self.stm)] & bit(mv.to) != 0;
        let ok = match mv.kind {
            MoveKind::Normal => !own_target,
            MoveKind::Promotion => !own_target && p & 7 == PAWN,
            MoveKind::EnPassant => p & 7 == PAWN && mv.to == self.ep,
            MoveKind::Castle => p & 7 == KING && self.castling_rooks().any(|r| r == mv.to),
        };
        if ok {
            Ok(())
        } else {
            Err(format!("{} is not a {:?} move here", mv.uci(), mv.kind))
        }
    }

    /// Whether one of the pawns in `capturers` may capture en passant on `target` without leaving
    /// its king in check (a pinned pawn, a king in check). The writers set the en passant square
    /// only then, so a pawn that could capture only illegally does not get it as a destination.
    fn en_passant_is_legal(&self, target: u8, capturers: u64) -> bool {
        let mut rest = capturers;
        while rest != 0 {
            let from = rest.trailing_zeros() as u8;
            rest &= rest - 1;
            let mut after = self.clone();
            after.stm = 1 - self.stm;
            after.apply(PackedMove {
                from,
                to: target,
                kind: MoveKind::EnPassant,
                promo: 0,
            });
            if !after.king_attacked(1 - self.stm) {
                return true;
            }
        }
        false
    }

    /// Makes `mv`, which must have come from this position's decoder (or passed `check_move`).
    fn apply(&mut self, mv: PackedMove) {
        let us = self.stm;
        let them = 1 - us;
        let moved = self.mailbox[usize::from(mv.from)];
        self.ep = NO_SQUARE;
        match mv.kind {
            MoveKind::Castle => {
                let rank = mv.from / 8 * 8;
                let long = mv.to < mv.from;
                self.remove(mv.from);
                self.remove(mv.to);
                self.put(rank + if long { 2 } else { 6 }, us, KING);
                self.put(rank + if long { 3 } else { 5 }, us, ROOK);
                self.castle[usize::from(us)] = [NO_SQUARE; 2];
            }
            _ => {
                let captured = self.remove(mv.to);
                self.remove(mv.from);
                let piece = if mv.kind == MoveKind::Promotion {
                    mv.promo
                } else {
                    moved & 7
                };
                self.put(mv.to, us, piece);
                if mv.kind == MoveKind::EnPassant {
                    self.remove(if us == 0 { mv.to - 8 } else { mv.to + 8 });
                }
                if moved & 7 == KING {
                    self.castle[usize::from(us)] = [NO_SQUARE; 2];
                }
                // A rook that moves, or is taken, on its castling square takes the right.
                for c in 0..2 {
                    for r in &mut self.castle[c] {
                        if *r == mv.from || (*r == mv.to && captured != EMPTY) {
                            *r = NO_SQUARE;
                        }
                    }
                }
                if moved & 7 == PAWN && mv.from.abs_diff(mv.to) == 16 {
                    let target = (mv.from + mv.to) / 2;
                    let capturers = pawn_attacks(target, us)
                        & self.by_color[usize::from(them)]
                        & self.by_type[usize::from(PAWN)];
                    if capturers != 0 && self.en_passant_is_legal(target, capturers) {
                        self.ep = target;
                    }
                }
            }
        }
        self.stm = them;
    }

    /// Whether the side to move is in check.
    pub fn in_check(&self) -> bool {
        self.king_attacked(self.stm)
    }

    /// Whether the king of colour `color` (0 White, 1 Black) is attacked.
    fn king_attacked(&self, color: u8) -> bool {
        let us = usize::from(color);
        let kings = self.by_color[us] & self.by_type[usize::from(KING)];
        if kings == 0 {
            return false;
        }
        let ksq = kings.trailing_zeros() as u8;
        let them = self.by_color[1 - us];
        let occ = self.occupied();
        let t = &self.by_type;
        let diag = t[usize::from(BISHOP)] | t[usize::from(QUEEN)];
        let line = t[usize::from(ROOK)] | t[usize::from(QUEEN)];
        them & (pawn_attacks(ksq, color) & t[usize::from(PAWN)]
            | knight_attacks(ksq) & t[usize::from(KNIGHT)]
            | king_attacks(ksq) & t[usize::from(KING)]
            | bishop_attacks(ksq, occ) & diag
            | rook_attacks(ksq, occ) & line)
            != 0
    }

    /// Dead drawn material, as `Board::is_insufficient_material` defines it: kings and minor
    /// pieces only, and either one knight in all, or no knight and bishops of one square colour.
    pub fn is_insufficient_material(&self) -> bool {
        let t = &self.by_type;
        if t[usize::from(PAWN)] | t[usize::from(ROOK)] | t[usize::from(QUEEN)] != 0 {
            return false;
        }
        let knights = t[usize::from(KNIGHT)].count_ones();
        let bishops = t[usize::from(BISHOP)];
        const LIGHT: u64 = 0x55AA_55AA_55AA_55AA;
        match (knights, bishops) {
            (0, b) => b & LIGHT == 0 || b & !LIGHT == 0,
            (1, 0) => true,
            _ => false,
        }
    }

    /// The record for this position: pieces relative to the side to move (Black's board is
    /// mirrored), as `ChessBoard::from_board` makes it.
    pub fn to_chess_board(&self, score: i16, result: u8) -> ChessBoard {
        let flip = |sq: usize| if self.stm == 1 { sq ^ 56 } else { sq };
        let mut by_square = [EMPTY; 64];
        let mut cb = ChessBoard {
            score,
            result,
            ..Default::default()
        };
        for (sq, &p) in self.mailbox.iter().enumerate() {
            if p == EMPTY {
                continue;
            }
            let ours = p >> 3 == self.stm;
            let s = flip(sq);
            by_square[s] = u8::from(!ours) << 3 | (p & 7);
            if p & 7 == KING {
                if ours {
                    cb.ksq = s as u8;
                } else {
                    cb.opp_ksq = (s ^ 56) as u8;
                }
            }
        }
        let mut idx = 0;
        for (s, &pc) in by_square.iter().enumerate() {
            if pc != EMPTY {
                cb.occ |= 1 << s;
                cb.pcs[idx / 2] |= pc << (4 * (idx & 1));
                idx += 1;
            }
        }
        cb
    }

    /// The position as a FEN (counters 0 and 1; castling as KQkq for rooks on the corners).
    pub fn to_fen(&self) -> String {
        let mut s = String::new();
        for rank in (0..8).rev() {
            let mut empty = 0;
            for file in 0..8 {
                let p = self.mailbox[rank * 8 + file];
                if p == EMPTY {
                    empty += 1;
                    continue;
                }
                if empty > 0 {
                    s += &empty.to_string();
                    empty = 0;
                }
                let c = b"pnbrqk"[usize::from(p & 7)] as char;
                s.push(if p >> 3 == 0 {
                    c.to_ascii_uppercase()
                } else {
                    c
                });
            }
            if empty > 0 {
                s += &empty.to_string();
            }
            if rank > 0 {
                s.push('/');
            }
        }
        s += if self.stm == 0 { " w " } else { " b " };
        let mut any = false;
        for (c, side, ch) in [(0, 1, 'K'), (0, 0, 'Q'), (1, 1, 'k'), (1, 0, 'q')] {
            if self.castle[c][side] != NO_SQUARE {
                s.push(ch);
                any = true;
            }
        }
        if !any {
            s.push('-');
        }
        s.push(' ');
        if self.ep == NO_SQUARE {
            s.push('-');
        } else {
            s += &Square::from_index(usize::from(self.ep)).to_algebraic();
        }
        s += " 0 1";
        s
    }
}

/// Bits needed to store a value up to `max`.
fn bits_for(max: u32) -> u32 {
    32 - max.leading_zeros()
}

/// `signedToUnsigned`: the sign moves to bit 0 and negative values have their value bits
/// flipped, so that small magnitudes of either sign give small codes.
pub fn zigzag(v: i16) -> u16 {
    let mut r = v as u16;
    if r & 0x8000 != 0 {
        r ^= 0x7FFF;
    }
    r.rotate_left(1)
}

/// The inverse of [`zigzag`].
pub fn unzigzag(u: u16) -> i16 {
    let mut r = u.rotate_right(1);
    if r & 0x8000 != 0 {
        r ^= 0x7FFF;
    }
    r as i16
}

/// MSB-first bit reader over a block.
struct BitCursor<'a> {
    data: &'a [u8],
    /// Next bit, counted from the start of `data`.
    pos: usize,
}

impl BitCursor<'_> {
    fn read(&mut self, n: u32) -> Result<u32, String> {
        debug_assert!(n <= 24);
        if n == 0 {
            return Ok(0);
        }
        let end = self.pos + n as usize;
        if end > self.data.len() * 8 {
            return Err("movetext runs past the end of its block".into());
        }
        let first = self.pos / 8;
        let last = (end - 1) / 8;
        let mut v: u32 = 0;
        for &b in &self.data[first..=last] {
            v = v << 8 | u32::from(b);
        }
        let shift = (last - first + 1) * 8 - self.pos % 8 - n as usize;
        self.pos = end;
        Ok((v >> shift) & ((1 << n) - 1))
    }

    /// A variable-length score code: groups of five bits, a bit that says another group follows
    /// and then four value bits, least significant group first.
    fn read_vle(&mut self) -> Result<u32, String> {
        let mut v = 0u32;
        let mut shift = 0;
        loop {
            let group = self.read(5)?;
            v |= (group & 0xF) << shift;
            shift += 4;
            if group & 0x10 == 0 {
                return Ok(v);
            }
            if shift >= 20 {
                return Err("a score code longer than 20 bits".into());
            }
        }
    }
}

/// One position of a game with what the generator recorded for it.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub pos: Pos,
    /// The move played (the engine's best move) in `pos`.
    pub mv: PackedMove,
    /// Search score, side to move relative, in the generator's units.
    pub score: i16,
    pub ply: u16,
    /// Game result for the side to move of `pos`: -1 loss, 0 draw, 1 win.
    pub result: i8,
}

impl Entry {
    /// Whether the move captures (en passant included) or promotes. Castling is not a capture.
    pub fn is_tactical(&self) -> bool {
        match self.mv.kind {
            MoveKind::Promotion | MoveKind::EnPassant => true,
            MoveKind::Castle => false,
            MoveKind::Normal => self.pos.mailbox[usize::from(self.mv.to)] != EMPTY,
        }
    }
}

/// Bytes added to a block's buffer at a time while it is read.
const BLOCK_CHUNK: usize = 1 << 16;

/// Reads entries from a binpack stream, one block at a time.
pub struct Reader<R: Read> {
    inner: R,
    block: Vec<u8>,
    /// Start of the next chain in `block`.
    cursor: usize,
    /// Start of the current chain in `block`.
    chain_start: usize,
    /// Next movetext bit in `block`.
    bit: usize,
    /// Movetext plies of the current chain not decoded yet.
    remaining: u32,
    entry: Entry,
    /// Bytes read from `inner`, and where the current block started.
    offset: u64,
    block_start: u64,
    blocks: u64,
}

impl<R: Read> Reader<R> {
    pub fn new(inner: R) -> Self {
        Reader {
            inner,
            block: Vec::new(),
            cursor: 0,
            chain_start: 0,
            bit: 0,
            remaining: 0,
            entry: Entry {
                pos: Pos::empty(),
                mv: PackedMove {
                    from: 0,
                    to: 0,
                    kind: MoveKind::Normal,
                    promo: 0,
                },
                score: 0,
                ply: 0,
                result: 0,
            },
            offset: 0,
            block_start: 0,
            blocks: 0,
        }
    }

    /// Bytes consumed from the input so far (whole blocks).
    pub fn bytes_read(&self) -> u64 {
        self.offset
    }

    /// Offset in the input of the chain the entry last returned belongs to (its stem).
    pub fn chain_offset(&self) -> u64 {
        self.block_start + 8 + self.chain_start as u64
    }

    /// Whether the entry last returned was the last of its block.
    pub fn at_block_end(&self) -> bool {
        self.remaining == 0 && self.cursor >= self.block.len()
    }

    fn err(&self, what: impl std::fmt::Display) -> String {
        format!(
            "binpack block {} at byte {}: {what}",
            self.blocks, self.block_start
        )
    }

    /// Loads the next block; false at a clean end of input.
    fn load_block(&mut self) -> Result<bool, String> {
        let mut head = [0u8; 8];
        let mut got = 0;
        while got < head.len() {
            match self.inner.read(&mut head[got..]) {
                Ok(0) => break,
                Ok(n) => got += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(format!("binpack read error at byte {}: {e}", self.offset)),
            }
        }
        if got == 0 {
            return Ok(false);
        }
        self.block_start = self.offset;
        self.blocks += 1;
        if got < head.len() || &head[0..4] != b"BINP" {
            return Err(self.err("no BINP block header"));
        }
        let size = u32::from_le_bytes(head[4..8].try_into().unwrap()) as usize;
        if size > 1 << 28 {
            return Err(self.err(format!("block size {size} is not plausible")));
        }
        // Grow the buffer as bytes arrive: the size comes from the file, and a few bytes that
        // claim a 256 MB block must not make us allocate and zero 256 MB before we find that
        // the file ends.
        self.block.clear();
        while self.block.len() < size {
            let start = self.block.len();
            let end = size.min(start + BLOCK_CHUNK);
            self.block.resize(end, 0);
            if let Err(e) = self.inner.read_exact(&mut self.block[start..end]) {
                return Err(self.err(format!("truncated block ({size} bytes): {e}")));
            }
        }
        self.offset += 8 + size as u64;
        self.cursor = 0;
        Ok(true)
    }

    /// The next entry, or `None` at the end of the input. The reference is valid until the next
    /// call.
    pub fn next_entry(&mut self) -> Result<Option<&Entry>, String> {
        if self.remaining == 0 {
            while self.cursor >= self.block.len() {
                if !self.load_block()? {
                    return Ok(None);
                }
            }
            self.read_stem()?;
        } else {
            self.read_following()?;
        }
        Ok(Some(&self.entry))
    }

    fn read_stem(&mut self) -> Result<(), String> {
        let c = &self.block[self.cursor..];
        if c.len() < 34 {
            return Err(self.err("a chain cut short"));
        }
        let pos = Pos::from_packed(c[0..24].try_into().unwrap()).map_err(|e| self.err(e))?;
        let be = |i: usize| u16::from_be_bytes([c[i], c[i + 1]]);
        let mv = PackedMove::from_u16(be(24));
        let score = unzigzag(be(26));
        let ply_result = be(28);
        let result = match unzigzag(ply_result >> 14) {
            r @ -1..=1 => r as i8,
            r => return Err(self.err(format!("game result {r}"))),
        };
        let count = be(32);
        pos.check_move(mv)
            .map_err(|e| self.err(format!("the stem's move: {e}")))?;
        self.chain_start = self.cursor;
        self.entry = Entry {
            pos,
            mv,
            score,
            ply: ply_result & 0x3FFF,
            result,
        };
        self.remaining = u32::from(count);
        self.cursor += 34;
        self.bit = self.cursor * 8;
        Ok(())
    }

    fn read_following(&mut self) -> Result<(), String> {
        let prev = self.entry.score;
        self.entry.pos.apply(self.entry.mv);
        let mut bits = BitCursor {
            data: &self.block,
            pos: self.bit,
        };
        let decoded = self.entry.pos.read_move(&mut bits).and_then(|mv| {
            let code = bits.read_vle()?;
            let delta = unzigzag(
                u16::try_from(code).map_err(|_| "a score code above 16 bits".to_string())?,
            );
            // 16-bit arithmetic, as the writers do (see the module docs).
            Ok((mv, (i32::from(delta) - i32::from(prev)) as i16))
        });
        let (mv, score) = decoded.map_err(|e| self.err(e))?;
        self.bit = bits.pos;
        self.entry.mv = mv;
        self.entry.score = score;
        self.entry.ply = self.entry.ply.saturating_add(1);
        self.entry.result = -self.entry.result;
        self.remaining -= 1;
        if self.remaining == 0 {
            self.cursor = self.bit.div_ceil(8);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Board, Move, MoveType};

    /// MSB-first bit writer, the inverse of [`BitCursor`].
    #[derive(Default)]
    struct BitWriter {
        bytes: Vec<u8>,
        bits: usize,
    }

    impl BitWriter {
        fn put(&mut self, v: u32, n: u32) {
            for i in (0..n).rev() {
                if self.bits.is_multiple_of(8) {
                    self.bytes.push(0);
                }
                let b = ((v >> i) & 1) as u8;
                *self.bytes.last_mut().unwrap() |= b << (7 - self.bits % 8);
                self.bits += 1;
            }
        }

        fn put_vle(&mut self, mut v: u32) {
            loop {
                let low = v & 0xF;
                v >>= 4;
                self.put(u32::from(v != 0) << 4 | low, 5);
                if v == 0 {
                    break;
                }
            }
        }
    }

    fn index_of(dests: u64, to: u8) -> u32 {
        assert!(dests & bit(to) != 0, "{to} is not among the destinations");
        (dests & (bit(to) - 1)).count_ones()
    }

    impl Pos {
        /// The 24-byte packed position, the inverse of [`Pos::from_packed`].
        fn to_packed(&self) -> [u8; 24] {
            let occ = self.occupied();
            let mut out = [0u8; 24];
            out[0..8].copy_from_slice(&occ.to_be_bytes());
            let ep_pawn = match self.ep {
                NO_SQUARE => NO_SQUARE,
                e if e / 8 == 2 => e + 8,
                e => e - 8,
            };
            for (i, sq) in (0..64u8).filter(|&s| occ & bit(s) != 0).enumerate() {
                let p = self.mailbox[usize::from(sq)];
                let (color, piece) = (p >> 3, p & 7);
                let nib = if piece == PAWN && sq == ep_pawn {
                    12
                } else if piece == ROOK && self.castle[usize::from(color)].contains(&sq) {
                    13 + color
                } else if piece == KING && color == 1 && self.stm == 1 {
                    15
                } else {
                    piece * 2 + color
                };
                out[8 + i / 2] |= nib << (4 * (i & 1));
            }
            out
        }

        /// Writes `mv` as the movetext stores it, the inverse of [`Pos::read_move`].
        fn write_move(&self, mv: PackedMove, w: &mut BitWriter) {
            let us = usize::from(self.stm);
            let ours = self.by_color[us];
            w.put(index_of(ours, mv.from), bits_for(ours.count_ones() - 1));
            match self.mailbox[usize::from(mv.from)] & 7 {
                PAWN => {
                    let d = self.pawn_dests(mv.from);
                    let count = d.count_ones();
                    if mv.kind == MoveKind::Promotion {
                        let id = index_of(d, mv.to) * 4 + u32::from(mv.promo - KNIGHT);
                        w.put(id, bits_for(count * 4 - 1));
                    } else {
                        w.put(index_of(d, mv.to), bits_for(count - 1));
                    }
                }
                KING => {
                    let d = self.piece_dests(mv.from, KING);
                    let count = d.count_ones();
                    let castles = self.castling_rooks().count() as u32;
                    let id = if mv.kind == MoveKind::Castle {
                        count + self.castling_rooks().position(|r| r == mv.to).unwrap() as u32
                    } else {
                        index_of(d, mv.to)
                    };
                    w.put(id, bits_for(count + castles - 1));
                }
                piece => {
                    let d = self.piece_dests(mv.from, piece);
                    w.put(index_of(d, mv.to), bits_for(d.count_ones() - 1));
                }
            }
        }
    }

    /// One chain as a writer lays it out: the stem and the movetext after it. `moves[i]` is the
    /// move played at entry `i` and `scores[i]` that entry's score.
    fn encode_chain(
        start: &Pos,
        moves: &[PackedMove],
        scores: &[i16],
        ply: u16,
        result: i8,
    ) -> Vec<u8> {
        assert_eq!(moves.len(), scores.len());
        let mut out = Vec::new();
        out.extend_from_slice(&start.to_packed());
        out.extend_from_slice(&moves[0].to_u16().to_be_bytes());
        out.extend_from_slice(&zigzag(scores[0]).to_be_bytes());
        out.extend_from_slice(&(ply | zigzag(i16::from(result)) << 14).to_be_bytes());
        out.extend_from_slice(&0u16.to_be_bytes());
        out.extend_from_slice(&((moves.len() - 1) as u16).to_be_bytes());
        let mut pos = start.clone();
        let mut w = BitWriter::default();
        for i in 1..moves.len() {
            pos.apply(moves[i - 1]);
            pos.write_move(moves[i], &mut w);
            let delta = (i32::from(scores[i - 1]) + i32::from(scores[i])) as i16;
            w.put_vle(u32::from(zigzag(delta)));
        }
        out.extend_from_slice(&w.bytes);
        out
    }

    fn block(chains: &[Vec<u8>]) -> Vec<u8> {
        let body: Vec<u8> = chains.concat();
        let mut out = b"BINP".to_vec();
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        out
    }

    fn pos_from_board(b: &Board) -> Pos {
        let mut pos = Pos::empty();
        for sq in 0..64u8 {
            if let Some(p) = b.piece_at(Square::from_index(usize::from(sq))) {
                pos.put(sq, p.color as u8, p.piece_type as u8);
            }
        }
        pos.stm = b.side_to_move() as u8;
        let r = b.castling_rights();
        pos.castle = [
            [
                if r.white_queenside { 0 } else { NO_SQUARE },
                if r.white_kingside { 7 } else { NO_SQUARE },
            ],
            [
                if r.black_queenside { 56 } else { NO_SQUARE },
                if r.black_kingside { 63 } else { NO_SQUARE },
            ],
        ];
        pos.ep = b.en_passant_square().map_or(NO_SQUARE, |s| s.index() as u8);
        pos
    }

    fn packed_move(m: &Move) -> PackedMove {
        let (from, to) = (m.from.index() as u8, m.to.index() as u8);
        match m.move_type {
            MoveType::Castle => PackedMove {
                from,
                to: from / 8 * 8 + if to < from { 0 } else { 7 },
                kind: MoveKind::Castle,
                promo: 0,
            },
            MoveType::EnPassant => PackedMove {
                from,
                to,
                kind: MoveKind::EnPassant,
                promo: 0,
            },
            MoveType::Promotion(pt) => PackedMove {
                from,
                to,
                kind: MoveKind::Promotion,
                promo: pt as u8,
            },
            _ => PackedMove {
                from,
                to,
                kind: MoveKind::Normal,
                promo: 0,
            },
        }
    }

    /// A random game from `fen` that plays castling, en passant and promotion whenever it can
    /// half of the time. Returns the boards before each move, and the moves.
    fn random_game(fen: &str, seed: u64, plies: usize) -> (Vec<Board>, Vec<PackedMove>) {
        let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut board = Board::from_fen(fen).unwrap();
        let (mut boards, mut moves) = (Vec::new(), Vec::new());
        for _ in 0..plies {
            let legal = board.generate_legal_moves();
            if legal.is_empty() {
                break;
            }
            let special: Vec<&Move> = legal
                .iter()
                .filter(|m| {
                    matches!(
                        m.move_type,
                        MoveType::Castle | MoveType::EnPassant | MoveType::Promotion(_)
                    )
                })
                .collect();
            let m = if !special.is_empty() && next() % 2 == 0 {
                *special[(next() % special.len() as u64) as usize]
            } else {
                legal[(next() % legal.len() as u64) as usize]
            };
            boards.push(board.clone());
            moves.push(packed_move(&m));
            assert!(board.make_move(m));
        }
        (boards, moves)
    }

    /// Scores that include the extremes, so the 16-bit wrap of the differences is exercised.
    fn scores(n: usize, seed: u64) -> Vec<i16> {
        (0..n)
            .map(|i| match (i as u64 + seed) % 7 {
                0 => i16::MAX,
                1 => i16::MIN,
                2 => 0,
                3 => 20_665,
                _ => ((i as u64 * 7919 + seed * 104_729) % 6000) as i16 - 3000,
            })
            .collect()
    }

    const STARTS: [&str; 5] = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/pppq1ppp/2n2n2/3pp3/3PP3/2N2N2/PPPQ1PPP/R3K2R w KQkq - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
        "7k/PPPP4/8/8/8/8/4pppp/K7 w - - 0 1",
        "4k3/8/8/2pPp3/8/8/8/4K3 w - e6 0 1",
    ];

    #[test]
    fn zigzag_inverts_over_every_16_bit_value() {
        for v in i16::MIN..=i16::MAX {
            assert_eq!(unzigzag(zigzag(v)), v);
        }
        // Small magnitudes of either sign give small codes, the sign in bit 0.
        assert_eq!([0, -1, 1, -2, 2].map(zigzag), [0, 1, 2, 3, 4]);
    }

    #[test]
    fn variable_length_scores_round_trip() {
        let mut w = BitWriter::default();
        let values = [0u32, 1, 15, 16, 255, 4095, 65_535, 70_000];
        for v in values {
            w.put(1, 1); // misalign the stream
            w.put_vle(v);
        }
        let mut r = BitCursor {
            data: &w.bytes,
            pos: 0,
        };
        for v in values {
            assert_eq!(r.read(1), Ok(1));
            assert_eq!(r.read_vle(), Ok(v));
        }
    }

    #[test]
    fn packed_moves_round_trip() {
        for kind in [MoveKind::Normal, MoveKind::Castle, MoveKind::EnPassant] {
            let mv = PackedMove {
                from: 12,
                to: 28,
                kind,
                promo: 0,
            };
            assert_eq!(PackedMove::from_u16(mv.to_u16()), mv);
        }
        for promo in KNIGHT..=QUEEN {
            let mv = PackedMove {
                from: 52,
                to: 60,
                kind: MoveKind::Promotion,
                promo,
            };
            assert_eq!(PackedMove::from_u16(mv.to_u16()), mv);
        }
        let castle = PackedMove {
            from: 4,
            to: 7,
            kind: MoveKind::Castle,
            promo: 0,
        };
        assert_eq!(castle.uci(), "e1g1");
        let promo = PackedMove {
            from: 52,
            to: 60,
            kind: MoveKind::Promotion,
            promo: QUEEN,
        };
        assert_eq!(promo.uci(), "e7e8q");
    }

    /// The first 34 bytes of `test77-jan2022-2tb7p.high-simple-eval-1k.min-v2.binpack` (Hugging
    /// Face `official-stockfish/master-smallnet-binpacks`) after the block header, as a real
    /// reference for the stem layout; the position was read off the board by hand (White Kc6, Bg5
    /// against Black Qa1, Kb3, Bc3: Black is far ahead, and Bg5-d8 is a bishop move).
    #[test]
    fn a_stem_of_a_real_file_reads_as_the_data_says() {
        let mut stem = [0u8; 34];
        stem[..11].copy_from_slice(&[0, 0, 4, 0x40, 0, 6, 0, 1, 0xb9, 0x45, 0x0a]);
        stem[24..].copy_from_slice(&[0x26, 0xec, 0xbc, 0x95, 0x40, 0xa0, 0, 0, 0, 0x3f]);
        let mut data = b"BINP".to_vec();
        data.extend_from_slice(&34u32.to_le_bytes());
        // A chain of 63 more plies cannot be cut at 34 bytes: read the stem through a
        // zero-count copy of it.
        stem[32..34].copy_from_slice(&0u16.to_be_bytes());
        data.extend_from_slice(&stem);
        let mut r = Reader::new(data.as_slice());
        let e = r.next_entry().unwrap().unwrap();
        assert_eq!(e.pos.to_fen(), "8/8/2K5/6B1/8/1kb5/8/q7 w - - 0 1");
        assert_eq!(
            (e.mv.uci(), e.mv.kind),
            ("g5d8".to_string(), MoveKind::Normal)
        );
        assert_eq!((e.score, e.ply, e.result), (-24139, 160, -1));
        assert!(!e.is_tactical());
        assert_eq!(r.next_entry(), Ok(None));
    }

    #[test]
    fn random_games_round_trip_and_match_the_board() {
        let (mut castles, mut eps, mut promos, mut checks) = (0, 0, 0, 0);
        let mut chains = Vec::new();
        let mut expected = Vec::new();
        for (i, fen) in STARTS.iter().cycle().take(40).enumerate() {
            let (boards, moves) = random_game(fen, i as u64 + 1, 60);
            let sc = scores(moves.len(), i as u64);
            let result = [-1i8, 0, 1][i % 3];
            let start = pos_from_board(&boards[0]);
            chains.push(encode_chain(&start, &moves, &sc, 10 + i as u16, result));
            expected.push((boards, moves, sc, result));
        }
        let data = block(&chains);
        let mut r = Reader::new(data.as_slice());
        for (i, (boards, moves, sc, result)) in expected.iter().enumerate() {
            for (k, board) in boards.iter().enumerate() {
                let e = r.next_entry().unwrap().expect("an entry per move");
                let stm_result = if k % 2 == 0 { *result } else { -*result };
                assert_eq!(
                    (e.mv, e.score, e.result),
                    (moves[k], sc[k], stm_result),
                    "chain {i} entry {k}"
                );
                assert_eq!(e.ply, 10 + i as u16 + k as u16);
                // The record is the one the board makes, whichever of the two walked the game.
                let rec = e.pos.to_chess_board(e.score, (stm_result + 1) as u8);
                assert_eq!(
                    rec,
                    ChessBoard::from_board(board, e.score, (stm_result + 1) as u8),
                    "chain {i} entry {k}"
                );
                assert_eq!(e.pos.in_check(), board.is_in_check());
                assert_eq!(
                    e.pos.is_insufficient_material(),
                    board.is_insufficient_material()
                );
                assert_eq!(e.pos.side_to_move(), board.side_to_move());
                let tactical = match moves[k].kind {
                    MoveKind::Promotion | MoveKind::EnPassant => true,
                    MoveKind::Castle => false,
                    MoveKind::Normal => board
                        .piece_at(Square::from_index(usize::from(moves[k].to)))
                        .is_some(),
                };
                assert_eq!(e.is_tactical(), tactical);
                match moves[k].kind {
                    MoveKind::Castle => castles += 1,
                    MoveKind::EnPassant => eps += 1,
                    MoveKind::Promotion => promos += 1,
                    MoveKind::Normal => {}
                }
                checks += usize::from(board.is_in_check());
            }
        }
        assert_eq!(r.next_entry(), Ok(None));
        assert!(
            castles >= 5 && eps >= 5 && promos >= 20 && checks >= 20,
            "{castles} {eps} {promos} {checks}"
        );
    }

    /// A `Pos` from a FEN, with the en passant square left out: it is set by the double step.
    fn pos(fen: &str) -> Pos {
        pos_from_board(&Board::from_fen(fen).unwrap())
    }

    fn double_step(pos: &mut Pos, from: u8, to: u8) {
        pos.apply(PackedMove {
            from,
            to,
            kind: MoveKind::Normal,
            promo: 0,
        });
    }

    #[test]
    fn the_en_passant_square_is_set_only_if_the_capture_is_legal() {
        // Black plays c7-c5 next to White's pawn d5. Free to capture: the square is set.
        let mut free = pos("3K3k/2p5/4Q2p/3P3P/8/6P1/8/8 b - - 0 1");
        double_step(&mut free, 50, 34);
        assert_eq!(free.to_fen(), "3K3k/8/4Q2p/2pP3P/8/6P1/8/8 w - c6 0 1");
        // The same with a black queen on d4: the pawn on d5 is pinned to the king on d8, and
        // capturing en passant would leave the file. No square, and so no destination.
        let mut pinned = pos("3K3k/2p5/4Q2p/3P3P/3q4/6P1/8/8 b - - 0 1");
        double_step(&mut pinned, 50, 34);
        assert_eq!(pinned.to_fen(), "3K3k/8/4Q2p/2pP3P/3q4/6P1/8/8 w - - 0 1");
        assert_eq!(pinned.pawn_dests(35), bit(43), "only the push d5-d6");
        assert_eq!(
            free.pawn_dests(35),
            bit(43) | bit(42),
            "the push and the capture on c6"
        );
        // A king in check that the capture does not resolve: the double step c7-c5 uncovers the
        // bishop on b8 against White's king on e5, and dxc6 does not answer the check.
        let mut checked = pos("1b5k/2p5/8/3PK3/8/8/8/8 b - - 0 1");
        double_step(&mut checked, 50, 34);
        assert_eq!(checked.to_fen(), "1b5k/8/8/2pPK3/8/8/8/8 w - - 0 1");
    }

    #[test]
    fn is_legal_agrees_with_the_boards_move_generator() {
        let (mut legal_n, mut illegal_n, mut castles) = (0, 0, 0);
        for (i, fen) in STARTS.iter().cycle().take(30).enumerate() {
            let (boards, _) = random_game(fen, 500 + i as u64, 70);
            for board in &boards {
                let p = pos_from_board(board);
                let legal: Vec<PackedMove> = board
                    .generate_legal_moves()
                    .iter()
                    .map(packed_move)
                    .collect();
                for m in board.generate_pseudo_legal_moves() {
                    let mv = packed_move(&m);
                    let expect = legal.contains(&mv);
                    assert_eq!(p.is_legal(mv), expect, "{} in {}", mv.uci(), p.to_fen());
                    legal_n += usize::from(expect);
                    illegal_n += usize::from(!expect);
                    castles += usize::from(expect && mv.kind == MoveKind::Castle);
                }
            }
        }
        assert!(
            legal_n > 1000 && illegal_n > 50 && castles > 0,
            "{legal_n} {illegal_n} {castles}"
        );
    }

    #[test]
    fn corrupt_input_is_an_error_not_a_panic() {
        let (boards, moves) = random_game(STARTS[1], 7, 40);
        let sc = scores(moves.len(), 3);
        let good = block(&[encode_chain(&pos_from_board(&boards[0]), &moves, &sc, 0, 1)]);
        let count_entries = |data: &[u8]| {
            let mut r = Reader::new(data);
            let mut n = 0;
            loop {
                match r.next_entry() {
                    Ok(Some(_)) => n += 1,
                    Ok(None) => return (n, None),
                    Err(e) => return (n, Some(e)),
                }
            }
        };
        assert_eq!(count_entries(&good), (moves.len(), None));
        // A cut block, a wrong magic and a block of nothing.
        let (_, err) = count_entries(&good[..good.len() - 3]);
        assert!(err.unwrap().ends_with(&format!(
            "truncated block ({} bytes): failed to fill whole buffer",
            good.len() - 8
        )));
        let mut bad = good.clone();
        bad[0] = b'X';
        assert_eq!(
            count_entries(&bad),
            (
                0,
                Some("binpack block 1 at byte 0: no BINP block header".into())
            )
        );
        assert_eq!(
            count_entries(b"BINP"),
            (
                0,
                Some("binpack block 1 at byte 0: no BINP block header".into())
            )
        );
        assert_eq!(count_entries(&[]), (0, None));
        // Bytes flipped anywhere in the chain: some entries, then an error or the end, never a panic.
        let mut rng = 0x2545_F491_4F6C_DD1Du64;
        for _ in 0..3000 {
            let mut data = good.clone();
            for _ in 0..1 + rng % 3 {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let at = 8 + (rng % (data.len() as u64 - 8)) as usize;
                data[at] ^= 1 << ((rng >> 40) % 8);
            }
            if let (_, Some(e)) = count_entries(&data) {
                assert!(e.starts_with("binpack block 1 at byte 0: "), "{e}");
            }
        }
    }

    /// Regression (found by the `binpack` fuzz target): eight bytes that claim a block of 256 MB
    /// used to make the reader allocate and zero the whole block before it noticed that the input
    /// ends. The buffer now grows with the bytes that exist.
    #[test]
    fn regression_a_huge_block_size_in_a_short_input_allocates_little() {
        for claimed in [1u32 << 28, 259_610_614, 160_000_000] {
            let mut data = b"BINP".to_vec();
            data.extend_from_slice(&claimed.to_le_bytes());
            data.extend_from_slice(&[0u8; 100]);
            let mut r = Reader::new(&data[..]);
            let err = r.next_entry().unwrap_err();
            assert_eq!(
                err,
                format!(
                    "binpack block 1 at byte 0: truncated block ({claimed} bytes): failed to fill whole buffer"
                )
            );
            assert!(
                r.block.capacity() <= 1 << 20,
                "buffer of {} bytes for a 108-byte input",
                r.block.capacity()
            );
        }
    }
}
