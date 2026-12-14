//! NNUE evaluation: a `(768 -> HIDDEN) x 2 -> 1` network with SCReLU activation and
//! [`BUCKETS`] output layers, chosen by the number of pieces on the board.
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
/// Output layers; the one used for a position depends on its piece count, see [`bucket`].
pub const BUCKETS: usize = 8;
/// Quantisation of the feature weights and accumulators: 1.0 is stored as QA.
pub const QA: i32 = 255;
/// Quantisation of the output weights.
pub const QB: i32 = 64;
/// Net output 1.0 is this many centipawns (the trainer's sigmoid scale).
pub const SCALE: i32 = 400;

/// File name of the embedded net, under `nets/`.
pub const NET_NAME: &str = "lemonate-1.nnue";
static NET_BYTES: &[u8] = include_bytes!("../../nets/lemonate-1.nnue");

/// Output bucket of a position with `piece_count` pieces (kings included): `(n - 2) / 4`,
/// at most `BUCKETS - 1`. So 2-5 pieces share bucket 0 and 30-32 pieces (the start position)
/// bucket 7. The trainer uses this same function.
#[inline(always)]
pub const fn bucket(piece_count: u32) -> usize {
    let b = (piece_count.saturating_sub(2) / 4) as usize;
    if b >= BUCKETS { BUCKETS - 1 } else { b }
}

/// Bucket of `board`.
#[inline(always)]
fn board_bucket(board: &Board) -> usize {
    bucket(board.all_pieces().count_pieces())
}

/// Size of the header of a versioned net file.
pub const HEADER_SIZE: usize = 32;
const MAGIC: [u8; 4] = *b"LMNN";
/// The only versioned format so far. Files without the magic are the headerless v1 format.
pub const VERSION: u16 = 2;
/// `bucket_scheme` value: one output layer for every position.
pub const SCHEME_NONE: u8 = 0;
/// `bucket_scheme` value: `(piece count - 2) / 4`, see [`bucket`].
pub const SCHEME_MATERIAL: u8 = 1;
/// Hidden neurons of the headerless v1 format (nets 1-8).
const V1_HIDDEN: usize = 256;
/// i16 words in a v1 file: `INPUTS * h + h + 2h + 1` at `h = V1_HIDDEN`.
const V1_WORDS: usize = INPUTS * V1_HIDDEN + 3 * V1_HIDDEN + 1;
/// Largest output weight magnitude a net may hold: `QA * w` must fit i16, and a half's
/// dot product of `HIDDEN` terms must fit i32. The trainer's clip gives at most 127.
pub const MAX_OUTPUT_WEIGHT: i16 = 127;

/// The 32-byte header of a net file, little-endian:
///
/// ```text
///  0  magic "LMNN"        4  version u16 = 2      6  inputs u16 = 768
///  8  hidden u16         10  buckets u16         12  qa i16, qb i16, scale i16
/// 18  bucket_scheme u8   19  reserved [u8; 13] = 0
/// ```
///
/// The payload follows as i16 words: feature weights `[inputs][hidden]`, feature bias
/// `[hidden]`, output weights `[buckets][2 * hidden]` (side to move first), output bias
/// `[buckets]`. A file without the magic is a v1 net: no header, one bucket, and a size that
/// is 256 hidden (394,754 bytes); other widths need v2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NetHeader {
    pub version: u16,
    pub inputs: u16,
    pub hidden: u16,
    pub buckets: u16,
    pub qa: i16,
    pub qb: i16,
    pub scale: i16,
    pub bucket_scheme: u8,
}

/// Why a net file was not loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NetError {
    /// Shorter than the header, or the payload size does not match the header.
    BadSize,
    /// Headerless and of a size that is no v1 net.
    UnknownFormat,
    /// A version this engine does not read.
    BadVersion(u16),
    /// The input count, quantisation or reserved bytes differ from this engine's.
    BadParameters,
    /// More hidden neurons than this build has.
    HiddenTooLarge(usize),
    /// A bucket count or scheme this build cannot use.
    BadBuckets,
    /// An output weight outside +-MAX_OUTPUT_WEIGHT: its product with an accumulator would wrap i16.
    OutputWeightRange(i16),
}

impl std::fmt::Display for NetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            NetError::BadSize => write!(f, "net file has the wrong size"),
            NetError::UnknownFormat => write!(f, "net file has no header and no v1 size"),
            NetError::BadVersion(v) => write!(f, "unsupported net version {v}"),
            NetError::BadParameters => {
                write!(f, "net inputs or quantisation differ from the engine")
            }
            NetError::HiddenTooLarge(h) => {
                write!(f, "net has {h} hidden neurons, this build has {HIDDEN}")
            }
            NetError::BadBuckets => write!(f, "unsupported output bucket count or scheme"),
            NetError::OutputWeightRange(w) => {
                write!(f, "output weight {w} is outside +-{MAX_OUTPUT_WEIGHT}")
            }
        }
    }
}

impl std::error::Error for NetError {}

impl NetHeader {
    /// The header of a net in this build's architecture.
    pub const fn current() -> NetHeader {
        NetHeader {
            version: VERSION,
            inputs: INPUTS as u16,
            hidden: HIDDEN as u16,
            buckets: BUCKETS as u16,
            qa: QA as i16,
            qb: QB as i16,
            scale: SCALE as i16,
            bucket_scheme: SCHEME_MATERIAL,
        }
    }

    pub fn to_bytes(&self) -> [u8; HEADER_SIZE] {
        let mut b = [0u8; HEADER_SIZE];
        b[0..4].copy_from_slice(&MAGIC);
        b[4..6].copy_from_slice(&self.version.to_le_bytes());
        b[6..8].copy_from_slice(&self.inputs.to_le_bytes());
        b[8..10].copy_from_slice(&self.hidden.to_le_bytes());
        b[10..12].copy_from_slice(&self.buckets.to_le_bytes());
        b[12..14].copy_from_slice(&self.qa.to_le_bytes());
        b[14..16].copy_from_slice(&self.qb.to_le_bytes());
        b[16..18].copy_from_slice(&self.scale.to_le_bytes());
        b[18] = self.bucket_scheme;
        b
    }

    /// Number of i16 words in the payload of a net with this header (u64: no overflow on 32-bit
    /// targets, whatever the header claims).
    pub fn payload_words(&self) -> u64 {
        let (i, h, b) = (
            u64::from(self.inputs),
            u64::from(self.hidden),
            u64::from(self.buckets),
        );
        i * h + h + b * 2 * h + b
    }

    /// Split `bytes` into its header and payload. A file without the magic is read as v1:
    /// the size must be that of a one-bucket net, and the header returned describes it.
    pub fn parse(bytes: &[u8]) -> Result<(NetHeader, &[u8]), NetError> {
        if !bytes.starts_with(&MAGIC) {
            // v1: no header, 256 hidden neurons, one bucket. Any other width needs a v2 header,
            // so a truncated or padded file is never mistaken for a net of another width.
            if bytes.len() != 2 * V1_WORDS {
                return Err(NetError::UnknownFormat);
            }
            let header = NetHeader {
                version: 1,
                hidden: V1_HIDDEN as u16,
                buckets: 1,
                bucket_scheme: SCHEME_NONE,
                ..NetHeader::current()
            };
            return Ok((header, bytes));
        }
        if bytes.len() < HEADER_SIZE {
            return Err(NetError::BadSize);
        }
        let u16_at = |i: usize| u16::from_le_bytes([bytes[i], bytes[i + 1]]);
        let header = NetHeader {
            version: u16_at(4),
            inputs: u16_at(6),
            hidden: u16_at(8),
            buckets: u16_at(10),
            qa: u16_at(12) as i16,
            qb: u16_at(14) as i16,
            scale: u16_at(16) as i16,
            bucket_scheme: bytes[18],
        };
        if header.version != VERSION {
            return Err(NetError::BadVersion(header.version));
        }
        let current = NetHeader::current();
        if header.inputs != current.inputs
            || header.qa != current.qa
            || header.qb != current.qb
            || header.scale != current.scale
            || bytes[19..HEADER_SIZE].iter().any(|&b| b != 0)
        {
            return Err(NetError::BadParameters);
        }
        let payload = &bytes[HEADER_SIZE..];
        if header.hidden == 0
            || header.buckets == 0
            || payload.len() as u64 != 2 * header.payload_words()
        {
            return Err(NetError::BadSize);
        }
        Ok((header, payload))
    }
}

/// The quantised network. File layout: see [`NetHeader`]. Smaller or older nets are widened on
/// load, exactly: zero-padded hidden neurons add nothing, and a one-bucket net's output layer
/// is copied into every bucket.
#[repr(C, align(64))]
pub struct Network {
    feature_weights: [[i16; HIDDEN]; INPUTS],
    feature_bias: [i16; HIDDEN],
    output_weights: [[i16; 2 * HIDDEN]; BUCKETS],
    output_bias: [i16; BUCKETS],
}

impl Network {
    /// Parse a net file (v2 with header, or headerless v1).
    pub fn from_bytes(bytes: &[u8]) -> Result<Box<Network>, NetError> {
        let (header, payload) = NetHeader::parse(bytes)?;
        let hidden = usize::from(header.hidden);
        if hidden > HIDDEN {
            return Err(NetError::HiddenTooLarge(hidden));
        }
        let buckets = usize::from(header.buckets);
        let replicate = match (header.bucket_scheme, buckets) {
            (SCHEME_NONE, 1) => true,
            (SCHEME_MATERIAL, BUCKETS) => false,
            _ => return Err(NetError::BadBuckets),
        };
        let mut words = payload
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| i16::from_le_bytes(*b));
        let mut next = move || words.next().expect("payload size checked");
        // SAFETY: Network is plain i16 arrays, for which all-zero bits are a valid value.
        let mut net: Box<Network> = unsafe { Box::new_zeroed().assume_init() };
        for row in net.feature_weights.iter_mut() {
            row[..hidden].iter_mut().for_each(|w| *w = next());
        }
        net.feature_bias[..hidden]
            .iter_mut()
            .for_each(|w| *w = next());
        for row in net.output_weights[..buckets].iter_mut() {
            row[..hidden].iter_mut().for_each(|w| *w = next());
            row[HIDDEN..HIDDEN + hidden]
                .iter_mut()
                .for_each(|w| *w = next());
        }
        if let Some(&w) = net
            .output_weights
            .iter()
            .flatten()
            .find(|w| w.unsigned_abs() > MAX_OUTPUT_WEIGHT.unsigned_abs())
        {
            return Err(NetError::OutputWeightRange(w));
        }
        net.output_bias[..buckets]
            .iter_mut()
            .for_each(|w| *w = next());
        if replicate {
            let (row, bias) = (net.output_weights[0], net.output_bias[0]);
            net.output_weights.fill(row);
            net.output_bias.fill(bias);
        }
        Ok(net)
    }

    /// The embedded net.
    pub fn embedded() -> &'static Network {
        static NET: LazyLock<Box<Network>> = LazyLock::new(|| {
            Network::from_bytes(NET_BYTES).expect("the embedded net does not load")
        });
        &NET
    }

    /// Output in centipawns for the side whose accumulator is `us`, from output layer `bucket`.
    pub fn output(&self, us: &[i16; HIDDEN], them: &[i16; HIDDEN], bucket: usize) -> i32 {
        let (w_us, w_them) = self.output_weights[bucket].split_at(HIDDEN);
        // Each half fits i32 (|w| <= MAX_OUTPUT_WEIGHT), their sum and the scaling may not: i64.
        let sum = screlu_dot_pair(us, w_us, them, w_them);
        let cp = (sum / i64::from(QA) + i64::from(self.output_bias[bucket])) * i64::from(SCALE)
            / i64::from(QA * QB);
        cp as i32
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
        self.refresh(board)
            .evaluate(self, board.side_to_move(), board_bucket(board))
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
    pub fn evaluate(&self, net: &Network, stm: Color, bucket: usize) -> i32 {
        net.output(
            &self.v[stm as usize],
            &self.v[stm.opposite() as usize],
            bucket,
        )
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

/// `screlu_dot(us, w_us) + screlu_dot(them, w_them)` in i64, where
/// `screlu_dot(x, w) = sum(clamp(x, 0, QA)^2 * w)`, computed as `(c * w) * c` so the first
/// product fits i16 (|w| <= 127). The two halves' sum can pass i32, hence the i64.
#[inline]
fn screlu_dot_pair(us: &[i16; HIDDEN], w_us: &[i16], them: &[i16; HIDDEN], w_them: &[i16]) -> i64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        // SAFETY: compiled only when AVX2 is enabled for the whole build.
        unsafe { screlu_dot_pair_avx2(us, w_us, them, w_them) }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        screlu_dot_pair_scalar(us, w_us, them, w_them)
    }
}

#[cfg_attr(all(target_arch = "x86_64", target_feature = "avx2"), allow(dead_code))]
fn screlu_dot_pair_scalar(
    us: &[i16; HIDDEN],
    w_us: &[i16],
    them: &[i16; HIDDEN],
    w_them: &[i16],
) -> i64 {
    i64::from(screlu_dot_scalar(us, w_us)) + i64::from(screlu_dot_scalar(them, w_them))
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

/// Both perspectives in one pass with an independent vector accumulator each, so the two
/// dependency chains overlap; the accumulators' lanes are added and reduced horizontally once.
///
/// Overflow: a lane of one accumulator holds 32 products of at most `QA * (QA * 127)`, i.e.
/// under 2^28, so the two accumulators' lane sum is under 2^29 and fits i32 (the same
/// `|w| <= 127` bound the i16 product relies on). The horizontal reduction, whose total can
/// pass i32, is done in i64 after the first pairwise add (two lanes, under 2^30).
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
unsafe fn screlu_dot_pair_avx2(
    us: &[i16; HIDDEN],
    w_us: &[i16],
    them: &[i16; HIDDEN],
    w_them: &[i16],
) -> i64 {
    use std::arch::x86_64::*;
    assert!(w_us.len() == HIDDEN && w_them.len() == HIDDEN);
    let zero = _mm256_setzero_si256();
    let qa = _mm256_set1_epi16(QA as i16);
    let mut sum_us = _mm256_setzero_si256();
    let mut sum_them = _mm256_setzero_si256();
    for i in (0..HIDDEN).step_by(16) {
        // SAFETY: i + 16 <= HIDDEN for all four slices (checked above); loads are unaligned.
        let (v, w, vt, wt) = unsafe {
            (
                _mm256_loadu_si256(us.as_ptr().add(i).cast()),
                _mm256_loadu_si256(w_us.as_ptr().add(i).cast()),
                _mm256_loadu_si256(them.as_ptr().add(i).cast()),
                _mm256_loadu_si256(w_them.as_ptr().add(i).cast()),
            )
        };
        let c = _mm256_min_epi16(_mm256_max_epi16(v, zero), qa);
        let ct = _mm256_min_epi16(_mm256_max_epi16(vt, zero), qa);
        sum_us = _mm256_add_epi32(sum_us, _mm256_madd_epi16(_mm256_mullo_epi16(c, w), c));
        sum_them = _mm256_add_epi32(sum_them, _mm256_madd_epi16(_mm256_mullo_epi16(ct, wt), ct));
    }
    let both = _mm256_add_epi32(sum_us, sum_them);
    let four = _mm_add_epi32(
        _mm256_castsi256_si128(both),
        _mm256_extracti128_si256(both, 1),
    );
    let four = _mm256_cvtepi32_epi64(four);
    let two = _mm_add_epi64(
        _mm256_castsi256_si128(four),
        _mm256_extracti128_si256(four, 1),
    );
    let one = _mm_add_epi64(two, _mm_unpackhi_epi64(two, two));
    _mm_cvtsi128_si64(one)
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
        acc.evaluate(self.net, board.side_to_move(), board_bucket(board))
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
        for (b, row) in net.output_weights.iter().enumerate() {
            let max_w = row.iter().map(|w| i32::from(*w).abs()).max().unwrap();
            assert!(
                QA * max_w <= i32::from(i16::MAX),
                "bucket {b}: QA * |w| = {} overflows i16",
                QA * max_w
            );
            let worst: i64 = row
                .iter()
                .map(|w| i64::from(QA * QA) * i64::from(*w).abs())
                .sum();
            assert!(
                worst <= i64::from(i32::MAX),
                "bucket {b}: the output sum can reach {worst}"
            );
        }
    }

    /// The pair's sum, the per-half scalar sums and a wide reference written from the
    /// definition agree, on random vectors (weights over the whole allowed range).
    #[test]
    fn screlu_dot_pair_matches_scalar_and_wide() {
        let mut s = 12345u32;
        let mut next = || {
            s = s.wrapping_mul(1_103_515_245).wrapping_add(12345);
            s >> 8
        };
        for round in 0..2000 {
            let mut x = [[0i16; HIDDEN]; 2];
            let mut w = [[0i16; HIDDEN]; 2];
            for h in 0..2 {
                for i in 0..HIDDEN {
                    // Mix saturated, negative and in-range activations and extreme weights.
                    x[h][i] = match next() % 4 {
                        0 => -300 + (next() % 100) as i16,
                        1 => QA as i16 + (next() % 300) as i16,
                        _ => (next() % 256) as i16,
                    };
                    w[h][i] = match round % 3 {
                        0 => (next() % 255) as i16 - 127,
                        1 => 127,
                        _ => -127,
                    };
                }
            }
            let wide: i128 = (0..2)
                .map(|h| {
                    (0..HIDDEN)
                        .map(|i| {
                            let c = i128::from(x[h][i]).clamp(0, i128::from(QA));
                            c * c * i128::from(w[h][i])
                        })
                        .sum::<i128>()
                })
                .sum();
            let scalar = screlu_dot_pair_scalar(&x[0], &w[0], &x[1], &w[1]);
            let fast = screlu_dot_pair(&x[0], &w[0], &x[1], &w[1]);
            assert_eq!(i128::from(scalar), wide, "scalar, round {round}");
            assert_eq!(i128::from(fast), wide, "dispatched, round {round}");
        }
    }

    /// The embedded net on random positions: the output layer through the pair function equals
    /// the scalar per-half sums, every bucket's row.
    #[test]
    fn output_matches_scalar_on_random_positions() {
        let net = Network::embedded();
        let mut rng = 0x2545f4914f6cdd1du64;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut checked = 0;
        for fen in [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ] {
            for _ in 0..30 {
                let mut board = Board::from_fen(fen).unwrap();
                for _ in 0..80 {
                    let moves = board.generate_legal_moves();
                    if moves.is_empty() {
                        break;
                    }
                    board.make_move(moves[(next() as usize) % moves.len()]);
                    let acc = net.refresh(&board);
                    let stm = board.side_to_move();
                    let (us, them) = (&acc.v[stm as usize], &acc.v[stm.opposite() as usize]);
                    let b = board_bucket(&board);
                    let (w_us, w_them) = net.output_weights[b].split_at(HIDDEN);
                    let sum = i64::from(screlu_dot_scalar(us, w_us))
                        + i64::from(screlu_dot_scalar(them, w_them));
                    let want = ((sum / i64::from(QA) + i64::from(net.output_bias[b]))
                        * i64::from(SCALE)
                        / i64::from(QA * QB)) as i32;
                    assert_eq!(net.output(us, them, b), want, "{fen}");
                    checked += 1;
                }
            }
        }
        assert!(checked > 1000);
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

    #[test]
    fn bucket_edges() {
        assert_eq!(bucket(0), 0);
        assert_eq!(bucket(2), 0);
        assert_eq!(bucket(5), 0);
        assert_eq!(bucket(6), 1);
        assert_eq!(bucket(9), 1);
        assert_eq!(bucket(10), 2);
        assert_eq!(bucket(29), 6);
        assert_eq!(bucket(30), 7);
        assert_eq!(bucket(32), 7);
        assert_eq!(bucket(64), BUCKETS - 1);
        let start = Board::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        assert_eq!(board_bucket(&start.unwrap()), 7);
        let kk = Board::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
        assert_eq!(board_bucket(&kk.unwrap()), 0);
    }

    /// A headerless v1 net (the one embedded at 5800e2e). The tests below that need v1 bytes
    /// use this, not the shipped net, which may be v2.
    static LEGACY: &[u8] = include_bytes!("../../tests/data/legacy-v1.nnue");

    /// The legacy payload: feature part, output row, output bias.
    fn legacy_parts() -> (&'static [u8], &'static [u8], &'static [u8]) {
        let fixed = 2 * (INPUTS * HIDDEN + HIDDEN);
        let (feat, rest) = LEGACY.split_at(fixed);
        let (ow, ob) = rest.split_at(2 * 2 * HIDDEN);
        (feat, ow, ob)
    }

    fn scaled(ow: &[u8], num: i16) -> Vec<u8> {
        ow.as_chunks::<2>()
            .0
            .iter()
            .flat_map(|b| (i16::from_le_bytes(*b) * num / 8).to_le_bytes())
            .collect()
    }

    /// A v2 net built from the legacy net with a different output row and bias per bucket.
    fn bucketed_bytes() -> Vec<u8> {
        let (feat, ow, ob) = legacy_parts();
        let mut v = NetHeader::current().to_bytes().to_vec();
        v.extend_from_slice(feat);
        for b in 0..BUCKETS {
            v.extend(scaled(ow, b as i16 + 1));
        }
        let ob0 = i16::from_le_bytes([ob[0], ob[1]]);
        for b in 0..BUCKETS {
            v.extend_from_slice(&(ob0 + 100 * b as i16).to_le_bytes());
        }
        v
    }

    /// Byte offset of output weight `k` of bucket 0 in `bucketed_bytes()`.
    const V2_OW: usize = HEADER_SIZE + 2 * (INPUTS * HIDDEN + HIDDEN);
    /// ... and in the legacy file.
    const V1_OW: usize = 2 * (INPUTS * HIDDEN + HIDDEN);

    fn patched(bytes: &[u8], at: usize, v: &[u8]) -> Vec<u8> {
        let mut b = bytes.to_vec();
        b[at..at + v.len()].copy_from_slice(v);
        b
    }

    fn err(bytes: &[u8]) -> NetError {
        Network::from_bytes(bytes).err().unwrap()
    }

    #[test]
    fn legacy_net_loads_as_one_bucket() {
        let (header, payload) = NetHeader::parse(LEGACY).unwrap();
        assert_eq!((header.version, header.hidden, header.buckets), (1, 256, 1));
        assert_eq!(payload.len(), LEGACY.len());
        assert_eq!(LEGACY.len(), 394_754);
        let net = Network::from_bytes(LEGACY).unwrap();
        for b in 1..BUCKETS {
            assert_eq!(net.output_weights[b], net.output_weights[0]);
            assert_eq!(net.output_bias[b], net.output_bias[0]);
        }
    }

    /// Whatever net ships (v1 or v2) parses, matches this build and has valid output rows.
    #[test]
    fn shipped_net_loads_and_every_row_is_valid() {
        let (header, payload) = NetHeader::parse(NET_BYTES).unwrap();
        assert_eq!(usize::from(header.hidden), HIDDEN);
        if header.version == VERSION {
            assert_eq!(header, NetHeader::current());
            assert_eq!(NET_BYTES.len(), HEADER_SIZE + payload.len());
        } else {
            assert_eq!((header.version, header.buckets), (1, 1));
            assert_eq!(payload.len(), NET_BYTES.len());
        }
        let net = Network::embedded();
        for (b, row) in net.output_weights.iter().enumerate() {
            let widest = row.iter().map(|w| w.unsigned_abs()).max().unwrap();
            assert!(widest <= MAX_OUTPUT_WEIGHT.unsigned_abs(), "bucket {b}");
        }
    }

    #[test]
    fn header_round_trips() {
        let h = NetHeader::current();
        let mut bytes = h.to_bytes().to_vec();
        assert_eq!(&bytes[..4], b"LMNN");
        bytes.resize(HEADER_SIZE + 2 * h.payload_words() as usize, 0);
        assert_eq!(NetHeader::parse(&bytes).unwrap().0, h);
        Network::from_bytes(&bytes).unwrap();
    }

    #[test]
    fn bad_nets_are_rejected() {
        let good = bucketed_bytes();
        Network::from_bytes(&good).unwrap();
        assert_eq!(err(&good[..good.len() - 2]), NetError::BadSize);
        assert_eq!(err(&good[..10]), NetError::BadSize);
        assert_eq!(err(&[1, 2, 3]), NetError::UnknownFormat);
        assert_eq!(err(&LEGACY[..LEGACY.len() - 2]), NetError::UnknownFormat);
        assert_eq!(err(&patched(&good, 4, &[3, 0])), NetError::BadVersion(3));
        assert_eq!(err(&patched(&good, 6, &[0, 4])), NetError::BadParameters);
        assert_eq!(err(&patched(&good, 12, &[254, 0])), NetError::BadParameters);
        assert_eq!(err(&patched(&good, 25, &[1])), NetError::BadParameters);
        assert_eq!(
            err(&patched(&good, 18, &[SCHEME_NONE])),
            NetError::BadBuckets
        );
        // Wrong payload size for the claimed hidden size.
        assert_eq!(err(&patched(&good, 8, &[128, 0])), NetError::BadSize);
        // A v2 header with more hidden neurons than this build has.
        let mut wide = NetHeader {
            hidden: 512,
            ..NetHeader::current()
        };
        let mut bytes = wide.to_bytes().to_vec();
        bytes.resize(HEADER_SIZE + 2 * wide.payload_words() as usize, 0);
        assert_eq!(err(&bytes), NetError::HiddenTooLarge(512));
        wide.hidden = 0;
        assert_eq!(err(&wide.to_bytes()), NetError::BadSize);
    }

    /// Headerless files are 256 hidden neurons or nothing: a file cut by one hidden neuron's
    /// worth of weights (771 words) must not load as a 255-wide net.
    #[test]
    fn headerless_files_are_only_256_wide() {
        let stride = 2 * (INPUTS + 3);
        assert_eq!(stride, 1542);
        for cut in [1, 2, stride, 2 * stride, 128 * stride] {
            assert_eq!(
                err(&LEGACY[..LEGACY.len() - cut]),
                NetError::UnknownFormat,
                "cut {cut}"
            );
        }
        // Padded by a stride, or a 512-wide headerless file (0056).
        let mut longer = LEGACY.to_vec();
        longer.resize(LEGACY.len() + stride, 0);
        assert_eq!(err(&longer), NetError::UnknownFormat);
        assert_eq!(
            err(&vec![0u8; 2 * (INPUTS * 512 + 3 * 512 + 1)]),
            NetError::UnknownFormat
        );
        assert_eq!(
            NetHeader::parse(LEGACY).unwrap().0.hidden,
            256,
            "the real v1 size still loads"
        );
    }

    /// Output weights beyond +-127 would wrap the i16 product in the output layer.
    #[test]
    fn out_of_range_output_weights_are_rejected() {
        let v2 = bucketed_bytes();
        for (at, base) in [(V2_OW, &v2), (V1_OW, &LEGACY.to_vec())] {
            // The last weight of the bucket-0 row and of the HIDDEN-th ("them") half.
            for k in [0, HIDDEN, 2 * HIDDEN - 1] {
                let at = at + 2 * k;
                for ok in [127i16, -127, 0] {
                    Network::from_bytes(&patched(base, at, &ok.to_le_bytes())).unwrap();
                }
                for bad in [128i16, -128, 129, 1000, i16::MAX, i16::MIN] {
                    assert_eq!(
                        err(&patched(base, at, &bad.to_le_bytes())),
                        NetError::OutputWeightRange(bad),
                        "weight {bad}"
                    );
                }
            }
        }
        // Another bucket's row is checked too.
        let at = V2_OW + 2 * (2 * HIDDEN) * 5 + 2 * 17;
        assert_eq!(
            err(&patched(&v2, at, &(-200i16).to_le_bytes())),
            NetError::OutputWeightRange(-200)
        );
    }

    /// Header size arithmetic cannot overflow, even for the largest dimensions a header can say
    /// (on a 32-bit target `usize` would).
    #[test]
    fn huge_header_dimensions_are_rejected_not_overflowed() {
        let h = NetHeader {
            hidden: u16::MAX,
            buckets: u16::MAX,
            ..NetHeader::current()
        };
        let (i, hid, b) = (768u128, u128::from(u16::MAX), u128::from(u16::MAX));
        assert_eq!(
            u128::from(h.payload_words()),
            i * hid + hid + b * 2 * hid + b
        );
        let mut bytes = h.to_bytes().to_vec();
        assert_eq!(err(&bytes), NetError::BadSize);
        bytes.resize(HEADER_SIZE + 4096, 0);
        assert_eq!(err(&bytes), NetError::BadSize);
        let half = NetHeader {
            hidden: 32768,
            buckets: 32768,
            ..NetHeader::current()
        };
        assert_eq!(err(&half.to_bytes()), NetError::BadSize);
    }

    /// A v1 net with zero feature weights, every feature bias 1.0 (so every hidden neuron is at
    /// QA) and every output weight `w`, with the given output bias.
    fn uniform_net(w: i16, ob: i16) -> Box<Network> {
        let mut v = vec![0u8; 2 * INPUTS * HIDDEN];
        v.extend((0..HIDDEN).flat_map(|_| (QA as i16).to_le_bytes()));
        v.extend((0..2 * HIDDEN).flat_map(|_| w.to_le_bytes()));
        v.extend_from_slice(&ob.to_le_bytes());
        Network::from_bytes(&v).unwrap()
    }

    /// The output layer in wide integers, written from the definition: the sum over both
    /// halves of `QA * QA * w` per active neuron, then the same two truncating divisions.
    fn wide_output(w: i128, ob: i128) -> i128 {
        let (qa, qb, scale) = (i128::from(QA), i128::from(QB), i128::from(SCALE));
        let sum = 2 * HIDDEN as i128 * qa * qa * w;
        (sum / qa + ob) * scale / (qa * qb)
    }

    /// The sum of both halves and the scaling multiply both pass 2^31 for large weights; the
    /// result must still be exact.
    #[test]
    fn output_layer_is_exact_where_i32_would_overflow() {
        let board = Board::from_fen("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1").unwrap();
        let other = Board::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        // 42: the scale multiply (2,193,408,000) passes i32; 65: the two halves' sum does.
        for w in [-127i16, -65, -42, -1, 0, 1, 42, 65, 100, 127] {
            for ob in [0i16, 1000, -1000, i16::MAX] {
                let net = uniform_net(w, ob);
                let want = wide_output(i128::from(w), i128::from(ob));
                assert_eq!(i128::from(net.evaluate(&board)), want, "w {w} ob {ob}");
                assert_eq!(i128::from(net.evaluate(&other)), want, "w {w} ob {ob}");
            }
        }
        assert_eq!(uniform_net(42, 0).evaluate(&board), 134_400);
        assert_eq!(uniform_net(65, 0).evaluate(&board), 208_000);
    }

    /// Each bucket's output layer is used for positions of its piece count, and the rest of
    /// the net is shared: a bucketed net evaluates like a one-bucket net holding that row.
    #[test]
    fn bucket_selects_its_output_row() {
        let net = Network::from_bytes(&bucketed_bytes()).unwrap();
        let (feat, ow, ob) = legacy_parts();
        let ob0 = i16::from_le_bytes([ob[0], ob[1]]);
        // One position per bucket: kings plus 0, 4, 8, ... extra pieces.
        let fens = [
            "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
            "4k3/8/8/8/8/8/PP6/3RK1NR w - - 0 1",
            "4k3/pp6/8/8/8/8/PPP5/RN2K1NR b - - 0 1",
            "r3k3/pp2p3/8/8/8/8/PPP2P2/RN2K1NR w - - 0 1",
            "r3k2r/pp2p1pp/8/8/8/8/PPP2PP1/RN1QK1NR b - - 0 1",
            "rn2k2r/pp2p1pp/8/8/8/8/PPP2PPP/RNBQK1NR w - - 0 1",
            "rnbqk1nr/pp2p1pp/8/8/8/8/PPP2PPP/RNBQKBNR b - - 0 1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        ];
        for (b, fen) in fens.iter().enumerate() {
            let board = Board::from_fen(fen).unwrap();
            assert_eq!(board_bucket(&board), b, "{fen}");
            let mut v1 = feat.to_vec();
            v1.extend(scaled(ow, b as i16 + 1));
            v1.extend_from_slice(&(ob0 + 100 * b as i16).to_le_bytes());
            let one = Network::from_bytes(&v1).unwrap();
            assert_eq!(net.evaluate(&board), one.evaluate(&board), "{fen}");
        }
        // The rows really differ, so the test can fail.
        let start = Board::from_fen(fens[7]).unwrap();
        let legacy = Network::from_bytes(LEGACY).unwrap();
        assert_ne!(net.evaluate(&start), legacy.evaluate(&start));
    }
}
