//! NNUE evaluation: a `(768 -> HIDDEN) x 2 -> 1` network with SCReLU activation.
//!
//! Each side has an accumulator: the hidden layer's input sums, seen from that side (its own
//! pieces first, the board mirrored for Black). A move changes only a few input features, so
//! the search keeps a stack of accumulators and updates them by adding and subtracting weight
//! rows instead of recomputing ([`NnueStack`]). The output combines the side to move's
//! accumulator with the other side's.
//!
//! The net is trained by `src/bin/nnue-trainer` from `src/bin/datagen` data and embedded from
//! `nets/`; see `research/nnue/README.md`.

pub mod data;

use crate::board::{Move, MoveType};
use crate::{Board, Color, Piece, PieceType, Square};
use std::sync::LazyLock;

/// Input features: 2 colours (own, other) x 6 piece types x 64 squares.
pub const INPUTS: usize = 768;
/// Hidden neurons per side.
pub const HIDDEN: usize = 256;
/// Quantisation of the feature weights and accumulators: 1.0 is stored as QA.
pub const QA: i32 = 255;
/// Quantisation of the output weights.
pub const QB: i32 = 64;
/// Net output 1.0 is this many centipawns (the trainer's sigmoid scale).
pub const SCALE: i32 = 400;

/// File name of the embedded net, under `nets/`.
pub const NET_NAME: &str = "lemonate-1.nnue";
static NET_BYTES: &[u8] = include_bytes!("../../nets/lemonate-1.nnue");
const NET_SIZE: usize = 2 * (INPUTS * HIDDEN + HIDDEN + 2 * HIDDEN + 1);
const _: () = assert!(
    NET_BYTES.len() == NET_SIZE,
    "net file does not match the architecture"
);

/// The quantised network. File layout (little-endian i16, in this order): feature weights
/// `[INPUTS][HIDDEN]` x QA, feature bias `[HIDDEN]` x QA, output weights `[2 * HIDDEN]` x QB
/// (side to move first), output bias x QA*QB.
#[repr(C, align(64))]
pub struct Network {
    feature_weights: [[i16; HIDDEN]; INPUTS],
    feature_bias: [i16; HIDDEN],
    output_weights: [i16; 2 * HIDDEN],
    output_bias: i16,
}

impl Network {
    /// Parse a net file. `None` if the size is wrong.
    pub fn from_bytes(bytes: &[u8]) -> Option<Box<Network>> {
        if bytes.len() != NET_SIZE {
            return None;
        }
        let mut words = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| i16::from_le_bytes(*b));
        // SAFETY: Network is plain i16 arrays, for which all-zero bits are a valid value.
        let mut net: Box<Network> = unsafe { Box::new_zeroed().assume_init() };
        for row in net.feature_weights.iter_mut() {
            row.iter_mut().for_each(|w| *w = words.next().unwrap());
        }
        net.feature_bias
            .iter_mut()
            .for_each(|w| *w = words.next().unwrap());
        net.output_weights
            .iter_mut()
            .for_each(|w| *w = words.next().unwrap());
        net.output_bias = words.next().unwrap();
        Some(net)
    }

    /// The embedded net.
    pub fn embedded() -> &'static Network {
        static NET: LazyLock<Box<Network>> = LazyLock::new(|| {
            Network::from_bytes(NET_BYTES).expect("embedded net size checked at compile time")
        });
        &NET
    }

    /// Output in centipawns for the side whose accumulator is `us`.
    pub fn output(&self, us: &[i16; HIDDEN], them: &[i16; HIDDEN]) -> i32 {
        let (w_us, w_them) = self.output_weights.split_at(HIDDEN);
        let sum = screlu_dot(us, w_us) + screlu_dot(them, w_them);
        (sum / QA + i32::from(self.output_bias)) * SCALE / (QA * QB)
    }

    /// Accumulators computed from scratch, indexed by perspective colour.
    pub fn refresh(&self, board: &Board) -> Accumulator {
        let mut acc = Accumulator {
            v: [self.feature_bias; 2],
        };
        for color in [Color::White, Color::Black] {
            for pt in PIECE_TYPES {
                for sq in board.piece_bitboard(color, pt) {
                    let piece = Piece {
                        piece_type: pt,
                        color,
                    };
                    for persp in [Color::White, Color::Black] {
                        let row = &self.feature_weights[feature(persp, piece, sq)];
                        add_row(&mut acc.v[persp as usize], row);
                    }
                }
            }
        }
        acc
    }

    /// Evaluation of `board` from scratch, in centipawns for the side to move.
    pub fn evaluate(&self, board: &Board) -> i32 {
        self.refresh(board).evaluate(self, board.side_to_move())
    }
}

const PIECE_TYPES: [PieceType; 6] = [
    PieceType::Pawn,
    PieceType::Knight,
    PieceType::Bishop,
    PieceType::Rook,
    PieceType::Queen,
    PieceType::King,
];

/// Input index of `piece` on `sq` as seen by `persp`: own pieces first, ranks mirrored for Black.
#[inline(always)]
fn feature(persp: Color, piece: Piece, sq: Square) -> usize {
    let theirs = usize::from(piece.color != persp);
    let sq = if persp == Color::White {
        sq.index()
    } else {
        sq.index() ^ 56
    };
    theirs * 384 + piece.piece_type as usize * 64 + sq
}

/// The hidden-layer sums for both perspectives (`v[Color as usize]`).
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct Accumulator {
    v: [[i16; HIDDEN]; 2],
}

impl Accumulator {
    pub fn evaluate(&self, net: &Network, stm: Color) -> i32 {
        net.output(&self.v[stm as usize], &self.v[stm.opposite() as usize])
    }
}

#[inline(always)]
fn add_row(acc: &mut [i16; HIDDEN], row: &[i16; HIDDEN]) {
    acc.iter_mut()
        .zip(row)
        .for_each(|(a, w)| *a = a.wrapping_add(*w));
}

/// `dst = src + sum(adds) - sum(subs)`, row by row; written as one pass so it vectorises.
#[inline(always)]
fn apply(
    dst: &mut [i16; HIDDEN],
    src: &[i16; HIDDEN],
    adds: &[&[i16; HIDDEN]],
    subs: &[&[i16; HIDDEN]],
) {
    match (adds, subs) {
        ([a], [s]) => {
            for i in 0..HIDDEN {
                dst[i] = src[i].wrapping_add(a[i]).wrapping_sub(s[i]);
            }
        }
        ([a], [s1, s2]) => {
            for i in 0..HIDDEN {
                dst[i] = src[i]
                    .wrapping_add(a[i])
                    .wrapping_sub(s1[i])
                    .wrapping_sub(s2[i]);
            }
        }
        ([a1, a2], [s1, s2]) => {
            for i in 0..HIDDEN {
                dst[i] = src[i]
                    .wrapping_add(a1[i])
                    .wrapping_add(a2[i])
                    .wrapping_sub(s1[i])
                    .wrapping_sub(s2[i]);
            }
        }
        _ => {
            *dst = *src;
            adds.iter().for_each(|a| add_row(dst, a));
            for s in subs {
                dst.iter_mut()
                    .zip(s.iter())
                    .for_each(|(d, w)| *d = d.wrapping_sub(*w));
            }
        }
    }
}

/// `sum(clamp(x, 0, QA)^2 * w)`, as `(c * w) * c` so the first product fits i16 (|w| <= 127).
#[inline]
fn screlu_dot(x: &[i16; HIDDEN], w: &[i16]) -> i32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        // SAFETY: compiled only when AVX2 is enabled for the whole build.
        unsafe { screlu_dot_avx2(x, w) }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        screlu_dot_scalar(x, w)
    }
}

#[cfg_attr(all(target_arch = "x86_64", target_feature = "avx2"), allow(dead_code))]
fn screlu_dot_scalar(x: &[i16; HIDDEN], w: &[i16]) -> i32 {
    x.iter()
        .zip(w)
        .map(|(&v, &w)| {
            let c = i32::from(v).clamp(0, QA);
            i32::from((c * i32::from(w)) as i16) * c
        })
        .sum()
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
unsafe fn screlu_dot_avx2(x: &[i16; HIDDEN], w: &[i16]) -> i32 {
    use std::arch::x86_64::*;
    assert!(w.len() == HIDDEN);
    let zero = _mm256_setzero_si256();
    let qa = _mm256_set1_epi16(QA as i16);
    let mut sum = _mm256_setzero_si256();
    for i in (0..HIDDEN).step_by(16) {
        // SAFETY: i + 16 <= HIDDEN for both slices (checked above); loads are unaligned.
        let (v, ww) = unsafe {
            (
                _mm256_loadu_si256(x.as_ptr().add(i).cast()),
                _mm256_loadu_si256(w.as_ptr().add(i).cast()),
            )
        };
        let c = _mm256_min_epi16(_mm256_max_epi16(v, zero), qa);
        let cw = _mm256_mullo_epi16(c, ww);
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(cw, c));
    }
    let lo = _mm256_castsi256_si128(sum);
    let hi = _mm256_extracti128_si256(sum, 1);
    let s = _mm_add_epi32(lo, hi);
    let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b01_00_11_10));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b10_11_00_01));
    _mm_cvtsi128_si32(s)
}

/// Accumulators along the line being searched. [`push`](Self::push) only records the move; the
/// accumulators are brought up to date when a position is evaluated, so moves that are made
/// and taken back without an evaluation (futility pruning, late move pruning) cost nothing.
pub struct NnueStack {
    net: &'static Network,
    entries: Vec<Entry>,
    top: usize,
}

#[derive(Clone, Copy)]
struct Entry {
    acc: Accumulator,
    /// The move that led here from the entry below (unused at the root).
    mv: Move,
    fresh: bool,
}

impl NnueStack {
    /// Room for `plies` moves above the root.
    pub fn new(plies: usize) -> Self {
        let net = Network::embedded();
        let blank = Entry {
            acc: Accumulator {
                v: [[0; HIDDEN]; 2],
            },
            mv: Move::NONE,
            fresh: false,
        };
        NnueStack {
            net,
            entries: vec![blank; plies + 1],
            top: 0,
        }
    }

    /// Start a new line at `board`.
    pub fn reset(&mut self, board: &Board) {
        self.top = 0;
        self.entries[0].acc = self.net.refresh(board);
        self.entries[0].fresh = true;
    }

    /// `mv` is about to be made on the current position.
    #[inline]
    pub fn push(&mut self, mv: Move) {
        self.top += 1;
        let e = &mut self.entries[self.top];
        e.mv = mv;
        e.fresh = false;
    }

    /// The last pushed move was taken back.
    #[inline]
    pub fn pop(&mut self) {
        self.top -= 1;
    }

    /// Evaluation of the current position (which must be `board`) for the side to move.
    pub fn evaluate(&mut self, board: &Board) -> i32 {
        let mut i = self.top;
        while !self.entries[i].fresh {
            i -= 1;
        }
        for j in i + 1..=self.top {
            let (below, above) = self.entries.split_at_mut(j);
            update(self.net, &below[j - 1].acc, &mut above[0]);
        }
        let acc = &self.entries[self.top].acc;
        debug_assert!(
            {
                let full = self.net.refresh(board);
                full.v == acc.v
            },
            "incremental accumulator differs from a refresh"
        );
        acc.evaluate(self.net, board.side_to_move())
    }
}

/// Fill `e.acc` from `prev` and the move `e.mv`.
fn update(net: &Network, prev: &Accumulator, e: &mut Entry) {
    let mv = e.mv;
    let us = mv.piece.color;
    let moved_to = match mv.move_type {
        MoveType::Promotion(pt) => Piece {
            piece_type: pt,
            color: us,
        },
        _ => mv.piece,
    };
    // (piece, square) pairs added and removed; at most two of each (castling, captures).
    let mut adds = [(moved_to, mv.to); 2];
    let mut subs = [(mv.piece, mv.from); 2];
    let (mut n_add, mut n_sub) = (1, 1);
    match mv.move_type {
        MoveType::Castle => {
            let rank = mv.to.rank();
            let (rook_from, rook_to) = if mv.to.file() == 6 { (7, 5) } else { (0, 3) };
            let rook = Piece {
                piece_type: PieceType::Rook,
                color: us,
            };
            adds[1] = (rook, Square::from_coords(rook_to, rank));
            subs[1] = (rook, Square::from_coords(rook_from, rank));
            n_add = 2;
            n_sub = 2;
        }
        MoveType::EnPassant => {
            let victim = Piece {
                piece_type: PieceType::Pawn,
                color: us.opposite(),
            };
            subs[1] = (victim, Square::from_coords(mv.to.file(), mv.from.rank()));
            n_sub = 2;
        }
        _ => {
            if let Some(captured) = mv.captured {
                subs[1] = (captured, mv.to);
                n_sub = 2;
            }
        }
    }
    for persp in [Color::White, Color::Black] {
        let row = |(pc, sq): (Piece, Square)| &net.feature_weights[feature(persp, pc, sq)];
        let a = [row(adds[0]), row(adds[1])];
        let s = [row(subs[0]), row(subs[1])];
        let p = persp as usize;
        apply(&mut e.acc.v[p], &prev.v[p], &a[..n_add], &s[..n_sub]);
    }
    e.fresh = true;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Largest (or, with `sign = -1`, smallest) total one side's pieces can add to hidden neuron
    /// `n` seen from `persp`: one king, at most 15 other pieces, at most 8 pawns (ranks 2-7),
    /// 10 knights, bishops or rooks and 9 queens (promotions). Greedy is exact for these
    /// per-type caps under one total cap.
    fn extreme_side_sum(net: &Network, persp: Color, side: Color, n: usize, sign: i32) -> i32 {
        let piece = |pt| Piece {
            piece_type: pt,
            color: side,
        };
        let row = |pt, sq: usize| {
            sign * i32::from(
                net.feature_weights[feature(persp, piece(pt), Square::from_index(sq))][n],
            )
        };
        let king = (0..64).map(|sq| row(PieceType::King, sq)).max().unwrap();
        let mut others: Vec<(i32, PieceType)> = Vec::new();
        for pt in [
            PieceType::Pawn,
            PieceType::Knight,
            PieceType::Bishop,
            PieceType::Rook,
            PieceType::Queen,
        ] {
            let squares = if pt == PieceType::Pawn { 8..56 } else { 0..64 };
            others.extend(squares.map(|sq| (row(pt, sq), pt)).filter(|(v, _)| *v > 0));
        }
        others.sort_by_key(|(v, _)| std::cmp::Reverse(*v));
        let cap = |pt| match pt {
            PieceType::Pawn => 8,
            PieceType::Queen => 9,
            _ => 10,
        };
        let (mut total, mut taken, mut per_type) = (king, 0, [0; 6]);
        for (v, pt) in others {
            if taken == 15 {
                break;
            }
            if per_type[pt as usize] < cap(pt) {
                per_type[pt as usize] += 1;
                taken += 1;
                total += v;
            }
        }
        sign * total
    }

    /// The accumulators add and subtract i16 rows with wrapping arithmetic, which gives the
    /// right answer only when the true sum fits i16. Check that it does for every position the
    /// piece limits allow, for every neuron of the embedded net.
    #[test]
    fn accumulators_cannot_overflow_i16() {
        let net = Network::embedded();
        let mut worst = (0, 0);
        for persp in [Color::White, Color::Black] {
            for n in 0..HIDDEN {
                let bias = i32::from(net.feature_bias[n]);
                let side = |c, sign| extreme_side_sum(net, persp, c, n, sign);
                let hi = bias + side(Color::White, 1) + side(Color::Black, 1);
                let lo = bias + side(Color::White, -1) + side(Color::Black, -1);
                worst = (worst.0.max(hi), worst.1.min(lo));
            }
        }
        assert!(
            worst.0 <= i32::from(i16::MAX) && worst.1 >= i32::from(i16::MIN),
            "accumulator range {worst:?} does not fit i16"
        );
    }

    /// The output layer computes `(c * w) as i16 * c` with `c` in 0..=QA, then sums 2 * HIDDEN
    /// of those in i32: neither step may overflow, whatever the accumulators hold.
    #[test]
    fn output_layer_cannot_overflow() {
        let net = Network::embedded();
        let max_w = net
            .output_weights
            .iter()
            .map(|w| i32::from(*w).abs())
            .max()
            .unwrap();
        assert!(
            QA * max_w <= i32::from(i16::MAX),
            "QA * |w| = {} overflows i16",
            QA * max_w
        );
        let worst: i64 = net
            .output_weights
            .iter()
            .map(|w| i64::from(QA * QA) * i64::from(*w).abs())
            .sum();
        assert!(
            worst <= i64::from(i32::MAX),
            "the output sum can reach {worst}"
        );
    }

    #[test]
    fn screlu_dot_matches_scalar() {
        let mut x = [0i16; HIDDEN];
        let mut w = [0i16; HIDDEN];
        let mut s = 12345u32;
        for i in 0..HIDDEN {
            s = s.wrapping_mul(1_103_515_245).wrapping_add(12345);
            x[i] = ((s >> 16) % 700) as i16 - 200;
            w[i] = ((s >> 8) % 255) as i16 - 127;
        }
        assert_eq!(screlu_dot(&x, &w), screlu_dot_scalar(&x, &w));
    }

    #[test]
    fn evaluation_is_colour_symmetric() {
        let net = Network::embedded();
        let pairs = [
            (
                "r1bqk2r/pp1nbppp/2p2n2/3p4/3P4/2N1PN2/PPP1BPPP/R1BQK2R w KQkq - 0 1",
                "r1bqk2r/ppp1bppp/2n1pn2/3p4/3P4/2P2N2/PP1NBPPP/R1BQK2R b KQkq - 0 1",
            ),
            (
                "8/5k2/8/3Pp3/8/8/2K5/8 w - - 0 1",
                "8/2k5/8/8/3pP3/8/5K2/8 b - - 0 1",
            ),
        ];
        for (a, b) in pairs {
            let ea = net.evaluate(&Board::from_fen(a).unwrap());
            let eb = net.evaluate(&Board::from_fen(b).unwrap());
            assert_eq!(ea, eb, "{a} vs {b}");
        }
    }

    /// Random games: the incremental stack must agree with a refresh at every ply, through
    /// captures, castling, en passant and promotions, and after taking moves back.
    #[test]
    fn incremental_matches_refresh() {
        let net = Network::embedded();
        let fens = [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        ];
        let mut seed = 0x1234_5678u64;
        let mut rand = |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        for fen in fens {
            for _ in 0..20 {
                let mut board = Board::from_fen(fen).unwrap();
                let mut stack = NnueStack::new(64);
                stack.reset(&board);
                let mut undo = Vec::new();
                for _ in 0..40 {
                    let moves = board.generate_legal_moves();
                    if moves.is_empty() {
                        break;
                    }
                    let mv = moves[rand(moves.len())];
                    stack.push(mv);
                    undo.push((mv, board.do_move(mv)));
                    // Evaluate only sometimes, so several moves are applied at once.
                    if rand(3) == 0 {
                        assert_eq!(stack.evaluate(&board), net.evaluate(&board), "{fen}");
                    }
                    if rand(4) == 0 {
                        let (m, st) = undo.pop().unwrap();
                        board.undo_move(m, st);
                        stack.pop();
                        assert_eq!(stack.evaluate(&board), net.evaluate(&board), "{fen}");
                    }
                }
            }
        }
    }
}
