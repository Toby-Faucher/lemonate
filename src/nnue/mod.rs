//! NNUE evaluation: a `(768 * K -> HIDDEN) x 2 -> 1` network with SCReLU activation and
//! [`BUCKETS`] output layers, chosen by the number of pieces on the board.
//!
//! The input feature set is a property of the net file ([`InputArch`]): v1 and v2 nets have the
//! plain 768 inputs (K = 1); v3 nets mirror each perspective's board horizontally so that its
//! own king is on files a-d, and may split the inputs into K king buckets by that king's rank.
//!
//! Each side has an accumulator: the hidden layer's input sums, seen from that side (its own
//! pieces first, the board mirrored for Black). A move changes only a few input features, so
//! the search keeps a stack of accumulators and updates them by adding and subtracting weight
//! rows instead of recomputing ([`NnueStack`]). The output combines the side to move's
//! accumulator with the other side's.
//!
//! A v4 net ([`VERSION_DENSE`]) has the v3 inputs and replaces the one output layer per bucket
//! with a small dense head per bucket ([`Head`]): each perspective's accumulator is clamped to
//! [0, 1] and its two halves multiplied pairwise (`HIDDEN / 2` products per side, the side to
//! move's first), then `HIDDEN -> L1 -> L2 -> 1` with clipped-ReLU between the layers, int8
//! weights and int32 sums. v1-v3 nets load and evaluate exactly as before.
//!
//! The net is trained by `src/bin/nnue-trainer` from `src/bin/datagen` data and embedded from
//! `nets/`; see `research/nnue/README.md`.

pub mod binpack;
pub mod data;
pub mod simd;

use crate::board::{Move, MoveType, NO_ROOK};
use crate::{Bitboard, Board, Color, Piece, PieceType, Square};
use simd::{MAX_ROWS, Row, Simd};
use std::io::Read;
use std::mem::MaybeUninit;
use std::path::Path;
use std::sync::{LazyLock, Mutex, RwLock};

/// Input features per king bucket: 2 colours (own, other) x 6 piece types x 64 squares.
pub const INPUTS: usize = 768;
/// Most king buckets a v3 net may have; the king bucket counts a v3 net may have are 1, 2 and 4.
pub const MAX_KING_BUCKETS: usize = 4;
/// Hidden neurons per side: 768 (net 14v), or 512 with the `hidden-512` feature (nets 10e to 14h) or 640 with the
/// `hidden-640` feature. The SIMD kernels need a multiple of 128 (16 AVX2 lanes x 8-register tiles), the trainer's
/// of 64. A v3 net narrower than `HIDDEN` loads zero-padded; a v4 net must match exactly.
#[cfg(not(any(
    feature = "hidden-512",
    feature = "hidden-640",
    feature = "hidden-1024"
)))]
pub const HIDDEN: usize = 768;
/// See the 768 default above.
#[cfg(all(feature = "hidden-640", not(feature = "hidden-512")))]
pub const HIDDEN: usize = 640;
/// See the 768 default above.
#[cfg(all(
    feature = "hidden-1024",
    not(any(feature = "hidden-512", feature = "hidden-640"))
))]
pub const HIDDEN: usize = 1024;
/// See the 768 default above.
#[cfg(feature = "hidden-512")]
pub const HIDDEN: usize = 512;
/// Output layers; the one used for a position depends on its piece count, see [`bucket`].
pub const BUCKETS: usize = 8;
/// Quantisation of the feature weights and accumulators: 1.0 is stored as QA.
pub const QA: i32 = 255;
/// Quantisation of the output weights.
pub const QB: i32 = 64;
/// Net output 1.0 is this many centipawns (the trainer's sigmoid scale).
pub const SCALE: i32 = 400;
/// Outputs of the dense head's first layer (v4 nets), per output bucket.
pub const L1: usize = 16;
/// Outputs of the dense head's second layer (v4 nets), per output bucket.
pub const L2: usize = 32;
/// Quantisation of the dense head's activations: 1.0 is stored as `Q_ACT` (u8). The pairwise
/// product of two clamped accumulators `a * b` (each at most `QA` = 255) is stored as
/// `(a * b + 256) >> 9`, which is at most 127: `255 * 255 / 512 = 127.0`.
pub const Q_ACT: i32 = 127;
/// Quantisation of the dense head's weights: 1.0 is stored as `Q_HEAD` (i8, so at most
/// `127 / 64 = 1.98`, the trainer's clip). A layer's sum is at `Q_ACT * Q_HEAD`; shifting it
/// right by [`HEAD_SHIFT`] brings it back to `Q_ACT`. Biases are i32 at `Q_ACT * Q_HEAD`.
pub const Q_HEAD: i32 = 64;
/// `log2(Q_HEAD)`.
pub const HEAD_SHIFT: u32 = 6;
/// Shift that turns the product of two clamped accumulators into a [`Q_ACT`] activation
/// (rounded to nearest).
pub const PAIR_SHIFT: u32 = 9;
/// Largest dense-head bias magnitude a net may hold (2^24, about 1,000 times the trainer's largest,
/// 1.98 x 8,128): with the at most `HIDDEN * 127 * 128` of a layer's products every sum, and
/// the rounding offset added to it, stays far inside i32.
pub const MAX_HEAD_BIAS: i32 = 1 << 24;
const _: () = assert!(1 << HEAD_SHIFT == Q_HEAD && (QA * QA) >> PAIR_SHIFT == Q_ACT);

/// File name of the embedded net, under `nets/`.
pub const NET_NAME: &str = "lemonate-1.nnue";
static NET_BYTES: &[u8] = include_bytes!("../../nets/lemonate-1.nnue");

/// FNV-1a 64 of the embedded net's bytes: tells two builds with different nets apart (the data
/// generator records it in its settings fingerprint).
pub fn embedded_net_hash() -> u64 {
    fnv1a(NET_BYTES)
}

/// FNV-1a 64 of `bytes`.
fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// Largest net file [`Network::from_file`] reads, in bytes. The largest net this format can hold
/// is under 10 MB (`MAX_KING_BUCKETS` blocks of 768 inputs at 768 hidden neurons, i16), so a file
/// beyond this is not a net, and the file is read whole.
pub const MAX_NET_FILE_BYTES: u64 = 32 << 20;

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

/// The input feature set of a net.
///
/// Every perspective sees the board from its own side: ranks flipped for Black, its own pieces
/// in the first 384 inputs of a block. [`Mirrored`](Self::Mirrored) also flips the files
/// (`square ^ 7`) while the perspective's own king is on files e-h, so the king is always on
/// files a-d, and chooses one of `king_buckets` input blocks of 768 by that king's rank
/// ([`king_bucket`]). Moving a king across the d/e line or into another king bucket changes
/// every feature of its own perspective, so that perspective is recomputed (from a cache, see
/// [`NnueStack`]) instead of updated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputArch {
    /// 768 inputs (v1 and v2 nets).
    Plain,
    /// 768 * `king_buckets` inputs (v3 nets); `king_buckets` is 1, 2 or 4.
    Mirrored { king_buckets: u8 },
    /// The trainer's factorised form of [`Mirrored`](Self::Mirrored): one more block of 768 inputs
    /// after the king buckets', shared by every king bucket (see [`virtual_feature`](Self::virtual_feature)).
    /// A bucket's effective weights are its own plus the shared block's, and the file it writes is the plain
    /// `Mirrored` net with the two summed, so no net, header or engine ever has this variant.
    MirroredFactored { king_buckets: u8 },
}

impl InputArch {
    /// Number of input blocks of [`INPUTS`].
    pub const fn king_buckets(self) -> usize {
        match self {
            InputArch::Plain => 1,
            InputArch::Mirrored { king_buckets } | InputArch::MirroredFactored { king_buckets } => {
                king_buckets as usize
            }
        }
    }

    /// Number of inputs (the factorised form has the shared block as one more).
    pub const fn inputs(self) -> usize {
        match self {
            InputArch::MirroredFactored { .. } => INPUTS * (self.king_buckets() + 1),
            _ => INPUTS * self.king_buckets(),
        }
    }

    /// The input of the shared block that goes with `feature` (an index [`feature`](Self::feature) returned), for the
    /// factorised form: the same piece and square in the block after the king buckets'. `None` for the others.
    pub const fn virtual_feature(self, feature: usize) -> Option<usize> {
        match self {
            InputArch::MirroredFactored { king_buckets } => {
                Some(king_buckets as usize * INPUTS + feature % INPUTS)
            }
            _ => None,
        }
    }

    /// How a perspective whose own king is on `own_king` (a square from that perspective's
    /// side: rank 0 is its back rank) maps its features.
    #[inline(always)]
    pub const fn transform(self, own_king: usize) -> KingTransform {
        match self {
            InputArch::Plain => KingTransform { base: 0, flip: 0 },
            InputArch::Mirrored { king_buckets } | InputArch::MirroredFactored { king_buckets } => {
                KingTransform {
                    base: (king_bucket(king_buckets as usize, own_king) * INPUTS) as u16,
                    flip: if own_king % 8 >= 4 { 7 } else { 0 },
                }
            }
        }
    }

    /// Input index of a piece seen by a perspective whose own king is on `own_king`: `theirs`
    /// is 0 for that perspective's own pieces and 1 for the other side's, `piece` is 0..6
    /// (P N B R Q K), and `own_king` and `sq` are squares from the perspective's side.
    /// The trainer builds its features with this, the engine with [`KingTransform::index`].
    pub const fn feature(self, own_king: usize, theirs: usize, piece: usize, sq: usize) -> usize {
        self.transform(own_king).index(theirs, piece, sq)
    }
}

/// King bucket of a perspective whose own king is on `own_king` (a square from its own side),
/// by rank: with 2 buckets the back rank and the rest; with 4 the back rank, the second rank,
/// ranks 3-4 and ranks 5-8. One bucket (or any other count) is always bucket 0.
#[inline(always)]
pub const fn king_bucket(king_buckets: usize, own_king: usize) -> usize {
    let rank = own_king / 8;
    match king_buckets {
        2 => (rank > 0) as usize,
        4 => [0, 1, 2, 2, 3, 3, 3, 3][rank],
        _ => 0,
    }
}

/// Where a perspective's features go for its current king square: the input block (`base`)
/// and the file flip (`flip`, 0 or 7). Plain nets always use `base = 0, flip = 0`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KingTransform {
    base: u16,
    flip: u8,
}

impl KingTransform {
    /// Input index of `piece` (0..6) on `sq` (from the perspective's side), `theirs` 0 or 1.
    #[inline(always)]
    pub const fn index(self, theirs: usize, piece: usize, sq: usize) -> usize {
        self.base as usize + theirs * 384 + piece * 64 + (sq ^ self.flip as usize)
    }

    /// Slot of this transform in a refresh cache of `2 * MAX_KING_BUCKETS` entries.
    #[inline(always)]
    const fn slot(self) -> usize {
        self.base as usize / INPUTS * 2 + (self.flip != 0) as usize
    }
}

/// Size of the header of a versioned net file.
pub const HEADER_SIZE: usize = 32;
const MAGIC: [u8; 4] = *b"LMNN";
/// The versioned format of the plain 768 inputs (nets 9 and later until v3). Files without the
/// magic are the headerless v1 format.
pub const VERSION: u16 = 2;
/// The format with horizontally mirrored inputs and optional king buckets, see [`InputArch`].
pub const VERSION_MIRRORED: u16 = 3;
/// The v3 inputs with a dense head per output bucket instead of one output layer, see [`Head`].
pub const VERSION_DENSE: u16 = 4;
/// `bucket_scheme` value: one output layer for every position.
pub const SCHEME_NONE: u8 = 0;
/// `bucket_scheme` value: `(piece count - 2) / 4`, see [`bucket`].
pub const SCHEME_MATERIAL: u8 = 1;
/// Hidden neurons of the headerless v1 format (nets 1-8).
const V1_HIDDEN: usize = 256;
/// i16 words in a v1 file: `INPUTS * h + h + 2h + 1` at `h = V1_HIDDEN`.
const V1_WORDS: usize = INPUTS * V1_HIDDEN + 3 * V1_HIDDEN + 1;
/// Largest output weight magnitude a net may hold: `QA * w` must fit i16. The trainer's clip gives
/// at most 127. A half's dot product must also fit i32: that depends on the whole row, not one
/// weight (at `HIDDEN` = 256 the weight bound alone guaranteed it, at 384 it does not), so the
/// loader checks each half-row's sum of magnitudes too, see [`NetError::OutputRowRange`].
pub const MAX_OUTPUT_WEIGHT: i16 = 127;

/// The 32-byte header of a net file, little-endian:
///
/// ```text
///  0  magic "LMNN"        4  version u16 = 2 or 3 6  inputs u16 = 768 * king_buckets
///  8  hidden u16         10  buckets u16         12  qa i16, qb i16, scale i16
/// 18  bucket_scheme u8   19  king_buckets u8 (v3, v4: 1, 2 or 4; v2: 0)
/// 20  reserved [u8; 12] = 0 (v4: l1 u16 = L1, l2 u16 = L2, then [u8; 8] = 0)
/// ```
///
/// Version 2 has the plain inputs, version 3 the mirrored ones with `king_buckets` input blocks
/// (see [`InputArch`]); the feature weights are then `[king bucket][768][hidden]`. Version 4
/// has the v3 inputs and a dense head ([`Head`]).
///
/// The payload follows as i16 words: feature weights `[inputs][hidden]`, feature bias
/// `[hidden]`, output weights `[buckets][2 * hidden]` (side to move first), output bias
/// `[buckets]`. A file without the magic is a v1 net: no header, one bucket, and a size that
/// is 256 hidden (394,754 bytes); other widths need v2.
///
/// A v4 payload has the same feature weights and bias (i16), and then, instead of the output
/// layer, per bucket (`buckets` = 8, `hidden` = `HIDDEN`): L1 weights `[L1][hidden]` i8, L1 bias
/// `[L1]` i32, L2 weights `[L2][L1]` i8, L2 bias `[L2]` i32, output weights `[L2]` i8, output
/// bias i32 (all little-endian).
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
    /// Byte 19: the v3 king bucket count, 0 in v1 and v2.
    pub king_buckets: u8,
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
    /// A dense-head (v4) net whose hidden width is not this build's: its pairwise products
    /// pair neuron `i` with `i + HIDDEN / 2`, so it cannot be zero-padded.
    HeadHidden(usize),
    /// A dense-head bias outside +-MAX_HEAD_BIAS: its layer's sum could leave i32.
    HeadBiasRange(i32),
    /// A bucket count or scheme this build cannot use.
    BadBuckets,
    /// An output weight outside +-MAX_OUTPUT_WEIGHT: its product with an accumulator would wrap i16.
    OutputWeightRange(i16),
    /// Output layer `bucket`'s half (0 = `us`, 1 = `them`) could sum past i32: its worst-case dot
    /// product, `QA * QA * sum(|w|)` (every neuron at QA), is `bound`.
    OutputRowRange {
        bucket: usize,
        half: usize,
        bound: i64,
    },
    /// Some position the piece limits allow would sum a hidden neuron past i16, where the
    /// accumulators silently wrap: the worst-case sum of `neuron` (feature bias plus weights).
    AccumulatorRange { neuron: usize, sum: i32 },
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
            NetError::HeadHidden(h) => write!(
                f,
                "dense-head net has {h} hidden neurons, this build needs exactly {HIDDEN}"
            ),
            NetError::HeadBiasRange(b) => {
                write!(f, "dense-head bias {b} is outside +-{MAX_HEAD_BIAS}")
            }
            NetError::BadBuckets => write!(f, "unsupported output bucket count or scheme"),
            NetError::OutputWeightRange(w) => {
                write!(f, "output weight {w} is outside +-{MAX_OUTPUT_WEIGHT}")
            }
            NetError::OutputRowRange {
                bucket,
                half,
                bound,
            } => write!(
                f,
                "output layer {bucket} half {half} can sum to {bound}, past the i32 range of the output dot product"
            ),
            NetError::AccumulatorRange { neuron, sum } => write!(
                f,
                "hidden neuron {neuron} can sum to {sum}, outside the i16 range of the accumulators \
                 (feature weights too large for QA = {QA})"
            ),
        }
    }
}

impl std::error::Error for NetError {}

/// Why a net file was not loaded by [`Network::from_file`].
#[derive(Debug)]
pub enum LoadError {
    /// The file could not be opened or read.
    Io(std::io::Error),
    /// The path is not a regular file (a directory, a device, a pipe).
    NotAFile,
    /// The file is larger than [`MAX_NET_FILE_BYTES`].
    TooLarge(u64),
    /// The bytes are not a net this build can use.
    Net(NetError),
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LoadError::Io(e) => write!(f, "{e}"),
            LoadError::NotAFile => write!(f, "not a regular file"),
            LoadError::TooLarge(len) => {
                write!(f, "file is over {MAX_NET_FILE_BYTES} bytes ({len} or more)")
            }
            LoadError::Net(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for LoadError {}

impl From<NetError> for LoadError {
    fn from(e: NetError) -> Self {
        LoadError::Net(e)
    }
}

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
            king_buckets: 0,
        }
    }

    /// The header of a net in this build's architecture with input feature set `arch` (v2 for
    /// [`InputArch::Plain`], v3 for [`InputArch::Mirrored`]).
    pub const fn for_arch(arch: InputArch) -> NetHeader {
        match arch {
            InputArch::Plain => NetHeader::current(),
            // The factorised form is written as the plain net with the shared block summed in.
            InputArch::Mirrored { king_buckets } | InputArch::MirroredFactored { king_buckets } => {
                NetHeader {
                    version: VERSION_MIRRORED,
                    inputs: (INPUTS * king_buckets as usize) as u16,
                    king_buckets,
                    ..NetHeader::current()
                }
            }
        }
    }

    /// The header of a v4 net (dense head) in this build's architecture with the v3 inputs of
    /// `king_buckets` king buckets.
    pub const fn dense(king_buckets: u8) -> NetHeader {
        NetHeader {
            version: VERSION_DENSE,
            ..NetHeader::for_arch(InputArch::Mirrored { king_buckets })
        }
    }

    /// The net has a dense head ([`Head`]) instead of one output layer per bucket.
    pub const fn has_head(&self) -> bool {
        self.version == VERSION_DENSE
    }

    /// The input feature set this header describes (valid after [`parse`](Self::parse)).
    pub const fn arch(&self) -> InputArch {
        if self.version == VERSION_MIRRORED || self.version == VERSION_DENSE {
            InputArch::Mirrored {
                king_buckets: self.king_buckets,
            }
        } else {
            InputArch::Plain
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
        b[19] = self.king_buckets;
        if self.has_head() {
            b[20..22].copy_from_slice(&(L1 as u16).to_le_bytes());
            b[22..24].copy_from_slice(&(L2 as u16).to_le_bytes());
        }
        b
    }

    /// Number of i16 words in the payload of a v1-v3 net with this header (u64: no overflow on
    /// 32-bit targets, whatever the header claims).
    pub fn payload_words(&self) -> u64 {
        let (i, h, b) = (
            u64::from(self.inputs),
            u64::from(self.hidden),
            u64::from(self.buckets),
        );
        i * h + h + b * 2 * h + b
    }

    /// Number of bytes in the payload of a net with this header (v4: the i16 feature weights
    /// and bias, then the dense head, see [`NetHeader`]).
    pub fn payload_bytes(&self) -> u64 {
        if !self.has_head() {
            return 2 * self.payload_words();
        }
        let (i, h, b) = (
            u64::from(self.inputs),
            u64::from(self.hidden),
            u64::from(self.buckets),
        );
        2 * (i * h + h) + b * head_bucket_bytes(h)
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
            king_buckets: bytes[19],
        };
        let kb_ok = match header.version {
            VERSION => header.king_buckets == 0,
            VERSION_MIRRORED | VERSION_DENSE => matches!(header.king_buckets, 1 | 2 | 4),
            v => return Err(NetError::BadVersion(v)),
        };
        // v4 stores its head sizes in the first reserved bytes; they must be this build's.
        let reserved = if header.has_head() {
            if u16_at(20) != L1 as u16 || u16_at(22) != L2 as u16 {
                return Err(NetError::BadParameters);
            }
            24
        } else {
            20
        };
        let current = NetHeader::current();
        if !kb_ok
            || usize::from(header.inputs) != header.arch().inputs()
            || header.qa != current.qa
            || header.qb != current.qb
            || header.scale != current.scale
            || bytes[reserved..HEADER_SIZE].iter().any(|&b| b != 0)
        {
            return Err(NetError::BadParameters);
        }
        let payload = &bytes[HEADER_SIZE..];
        if header.hidden == 0
            || header.buckets == 0
            || payload.len() as u64 != header.payload_bytes()
        {
            return Err(NetError::BadSize);
        }
        Ok((header, payload))
    }
}

/// Bytes of one output bucket's dense head in a v4 file of hidden width `h`.
const fn head_bucket_bytes(h: u64) -> u64 {
    let (l1, l2) = (L1 as u64, L2 as u64);
    l1 * h + 4 * l1 + l2 * l1 + 4 * l2 + l2 + 4
}

/// The dense head of a v4 net, one per output bucket: the pairwise products of both
/// perspectives' clamped accumulators (`HIDDEN` u8 at [`Q_ACT`], the side to move's half first)
/// go through `L1` neurons, clipped ReLU, `L2` neurons, clipped ReLU and one output. Weights are
/// i8 at [`Q_HEAD`] and biases i32 at `Q_ACT * Q_HEAD`; every sum is exact in i32 (at most
/// `HIDDEN * 127 * 128` plus a bias of at most [`MAX_HEAD_BIAS`], which the loader checks).
#[derive(Clone)]
#[repr(C, align(64))]
pub struct Head {
    /// `l1_weights` rearranged for [`simd::l1`] (see [`simd::L1Chunks`]).
    l1_chunks: [simd::L1Chunks; BUCKETS],
    l1_weights: [[[i8; HIDDEN]; L1]; BUCKETS],
    l1_bias: [[i32; L1]; BUCKETS],
    l2_weights: [[[i8; L1]; L2]; BUCKETS],
    /// `l2_weights` rearranged for [`simd::l2`] (see [`simd::L2Pairs`]).
    l2_pairs: [simd::L2Pairs; BUCKETS],
    l2_bias: [[i32; L2]; BUCKETS],
    out_weights: [[i8; L2]; BUCKETS],
    out_bias: [i32; BUCKETS],
}

impl Head {
    /// The head output of bucket `bucket`, at `Q_ACT * Q_HEAD`, from the side to move's
    /// accumulator `us` and the other one, `them`.
    #[inline]
    fn forward(&self, simd: Simd, us: &Row, them: &Row, bucket: usize) -> i32 {
        let mut x = MaybeUninit::uninit();
        let x = simd::pairwise(simd, us, them, &mut x);
        let z1 = simd::l1(simd, x, &self.l1_chunks[bucket], &self.l1_bias[bucket]);
        let h1 = z1.map(crelu);
        let z2 = simd::l2(simd, &h1, &self.l2_pairs[bucket], &self.l2_bias[bucket]);
        let h2 = z2.map(crelu);
        self.out_bias[bucket] + dot_u8_i8(&h2, &self.out_weights[bucket])
    }

    /// Every bias of every bucket.
    fn biases(&self) -> impl Iterator<Item = &i32> {
        self.l1_bias
            .iter()
            .flatten()
            .chain(self.l2_bias.iter().flatten())
            .chain(&self.out_bias)
    }

    /// Reads a v4 head (`BUCKETS` buckets at `HIDDEN`; the caller checked the size).
    fn from_bytes(bytes: &[u8]) -> Box<Head> {
        debug_assert_eq!(
            bytes.len() as u64,
            BUCKETS as u64 * head_bucket_bytes(HIDDEN as u64)
        );
        // SAFETY: Head is plain integer arrays, for which all-zero bits are a valid value.
        let mut head: Box<Head> = unsafe { Box::new_zeroed().assume_init() };
        let mut rest = bytes;
        for b in 0..BUCKETS {
            for row in head.l1_weights[b].iter_mut() {
                read_i8s(&mut rest, row);
            }
            read_i32s(&mut rest, &mut head.l1_bias[b]);
            for row in head.l2_weights[b].iter_mut() {
                read_i8s(&mut rest, row);
            }
            head.l2_pairs[b] = simd::l2_pairs(&head.l2_weights[b]);
            read_i32s(&mut rest, &mut head.l2_bias[b]);
            read_i8s(&mut rest, &mut head.out_weights[b]);
            read_i32s(&mut rest, std::slice::from_mut(&mut head.out_bias[b]));
        }
        head.arrange_l1();
        head
    }

    /// Fills `l1_chunks` from `l1_weights`.
    fn arrange_l1(&mut self) {
        for (w, out) in self.l1_weights.iter().zip(&mut self.l1_chunks) {
            simd::l1_chunks(w, out);
        }
    }
}

/// Fills `dst` from the front of `src` and advances `src` past what was read.
fn read_i8s(src: &mut &[u8], dst: &mut [i8]) {
    let (now, rest) = src.split_at(dst.len());
    for (d, &b) in dst.iter_mut().zip(now) {
        *d = b as i8;
    }
    *src = rest;
}

/// Fills `dst` with little-endian i32 from the front of `src` and advances `src`.
fn read_i32s(src: &mut &[u8], dst: &mut [i32]) {
    let (now, rest) = src.split_at(4 * dst.len());
    for (d, b) in dst.iter_mut().zip(now.as_chunks::<4>().0) {
        *d = i32::from_le_bytes(*b);
    }
    *src = rest;
}

/// Clipped ReLU of a layer sum at `Q_ACT * Q_HEAD`: the activation at `Q_ACT`, the sum / 64
/// rounded to nearest and clamped to `[0, 127]`.
#[inline(always)]
fn crelu(z: i32) -> u8 {
    ((z + (1 << (HEAD_SHIFT - 1))) >> HEAD_SHIFT).clamp(0, Q_ACT) as u8
}

#[inline(always)]
fn dot_u8_i8(x: &[u8], w: &[i8]) -> i32 {
    x.iter()
        .zip(w)
        .map(|(&x, &w)| i32::from(x) * i32::from(w))
        .sum()
}

/// Positions whose hidden activations set the neuron order (see [`Network::sort_neurons`]):
/// openings, middlegames and endings, quiet and sharp.
const ORDER_FENS: [&str; 12] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "rnbqkb1r/pp2pppp/3p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R b KQkq - 2 5",
    "r2q1rk1/pp2ppbp/2np1np1/2pP4/4P1b1/2N1BN2/PPP1BPPP/R2Q1RK1 b - - 0 9",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB4P/R4RK1 b - - 0 1",
    "2r2rk1/pb2qppp/1p2pn2/8/2PP4/P2B4/1BQ2PPP/3R1RK1 w - - 0 18",
    "3r2k1/pp3ppp/2p5/8/3P4/2P2N2/PP3PPP/6K1 b - - 0 1",
    "2r3k1/5pp1/p3p2p/1p1bP3/3P4/P3BP2/1P4PP/2R3K1 w - - 0 28",
    "8/5pk1/6p1/8/8/6P1/5PK1/3R4 b - - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
];

/// The quantised network. File layout: see [`NetHeader`]. Smaller or older nets are widened on
/// load, exactly: zero-padded hidden neurons add nothing, and a one-bucket net's output layer
/// is copied into every bucket. The feature weights have room for the largest input feature
/// set; a net uses the first `arch.inputs()` rows.
#[repr(C, align(64))]
pub struct Network {
    feature_weights: [[i16; HIDDEN]; INPUTS * MAX_KING_BUCKETS],
    feature_bias: [i16; HIDDEN],
    output_weights: [[i16; 2 * HIDDEN]; BUCKETS],
    output_bias: [i16; BUCKETS],
    arch: InputArch,
    /// The kernels this net runs (the CPU's best, [`Simd::detect`]).
    simd: Simd,
    /// A v4 net's dense head, used instead of the output layer (all zero then).
    head: Option<Box<Head>>,
}

impl Network {
    /// Parse a net file (v2, v3 or v4 with header, or headerless v1).
    pub fn from_bytes(bytes: &[u8]) -> Result<Box<Network>, NetError> {
        let mut net = Self::in_file_order(bytes)?;
        net.sort_neurons();
        Ok(net)
    }

    /// Reorders the hidden neurons of a dense-head net, busiest first. The evaluation stays the
    /// same bit for bit (a sum in another order); the first head layer gets faster, because it
    /// skips every group of [`simd::CHUNK`] neighbouring inputs that are all zero
    /// ([`simd::l1`]), and rarely active neurons that sit together leave more such groups. How
    /// often each pairwise product is nonzero is counted on [`ORDER_FENS`] and the positions one
    /// move after them; a few hundred positions rank the neurons as well as thousands do.
    fn sort_neurons(&mut self) {
        const HALF: usize = HIDDEN / 2;
        if self.head.is_none() {
            return;
        }
        let mut active = [0u32; HALF];
        let mut count = |board: &Board| {
            for acc in &self.refresh(board).v {
                let (a, b) = acc.split_at(HALF);
                for (n, (&a, &b)) in active.iter_mut().zip(a.iter().zip(b)) {
                    let product = i32::from(a).clamp(0, QA) * i32::from(b).clamp(0, QA);
                    *n += u32::from(product >= 1 << (PAIR_SHIFT - 1));
                }
            }
        };
        for fen in ORDER_FENS {
            let mut board = Board::from_fen(fen).expect("ORDER_FENS are valid");
            count(&board);
            for mv in board.generate_legal_moves() {
                let undo = board.do_move(mv);
                count(&board);
                board.undo_move(mv, undo);
            }
        }
        // Neuron `i` moves with its partner `i + HALF`, on both sides of the head's input.
        let mut order: [usize; HALF] = std::array::from_fn(|i| i);
        order.sort_by_key(|&i| std::cmp::Reverse(active[i]));
        let from: [usize; HIDDEN] = std::array::from_fn(|i| order[i % HALF] + i / HALF * HALF);
        fn reorder<T: Copy>(row: &mut [T; HIDDEN], from: &[usize; HIDDEN]) {
            let old = *row;
            *row = std::array::from_fn(|i| old[from[i]]);
        }
        for row in &mut self.feature_weights[..self.arch.inputs()] {
            reorder(row, &from);
        }
        reorder(&mut self.feature_bias, &from);
        if let Some(head) = &mut self.head {
            for row in head.l1_weights.iter_mut().flatten() {
                reorder(row, &from);
            }
            head.arrange_l1();
        }
    }

    /// [`from_bytes`](Self::from_bytes) with the hidden neurons in the file's order.
    fn in_file_order(bytes: &[u8]) -> Result<Box<Network>, NetError> {
        let (header, payload) = NetHeader::parse(bytes)?;
        let arch = header.arch();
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
        if header.has_head() && hidden != HIDDEN {
            // The pairwise products pair neuron i with i + HIDDEN / 2: no zero padding.
            return Err(NetError::HeadHidden(hidden));
        }
        if header.has_head() && replicate {
            return Err(NetError::BadBuckets);
        }
        let ft_bytes = 2 * (arch.inputs() * hidden + hidden);
        let (ft, rest) = payload.split_at(ft_bytes);
        let words = |b: &[u8]| -> Vec<i16> {
            b.as_chunks::<2>()
                .0
                .iter()
                .map(|b| i16::from_le_bytes(*b))
                .collect()
        };
        let mut ft_words = words(ft).into_iter();
        let mut next = move || ft_words.next().expect("payload size checked");
        // SAFETY: Network is plain i16 arrays, for which all-zero bits are a valid value, an
        // `InputArch`, for which they are `Plain`, a `Simd`, for which they are `Scalar` (both
        // set below), and an `Option<Box<Head>>`, for which they are `None`.
        let mut net: Box<Network> = unsafe { Box::new_zeroed().assume_init() };
        net.arch = arch;
        net.simd = Simd::detect();
        for row in net.feature_weights[..arch.inputs()].iter_mut() {
            row[..hidden].iter_mut().for_each(|w| *w = next());
        }
        net.feature_bias[..hidden]
            .iter_mut()
            .for_each(|w| *w = next());
        if header.has_head() {
            let head = Head::from_bytes(rest);
            if let Some(&b) = head
                .biases()
                .find(|b| b.unsigned_abs() > MAX_HEAD_BIAS as u32)
            {
                return Err(NetError::HeadBiasRange(b));
            }
            net.head = Some(head);
            net.check_accumulator_range(hidden)?;
            return Ok(net);
        }
        let mut out_words = words(rest).into_iter();
        let mut next = move || out_words.next().expect("payload size checked");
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
        // The kernels sum each half's `(c * w) as i16 * c` terms in i32, exact while the sum of the
        // magnitudes (every neuron at QA) fits: the bound that holds for any `HIDDEN`.
        for (bucket, row) in net.output_weights[..buckets].iter().enumerate() {
            for (half, ws) in row.as_chunks::<HIDDEN>().0.iter().enumerate() {
                let bound = i64::from(QA)
                    * i64::from(QA)
                    * ws.iter().map(|w| i64::from(w.unsigned_abs())).sum::<i64>();
                if bound > i64::from(i32::MAX) {
                    return Err(NetError::OutputRowRange {
                        bucket,
                        half,
                        bound,
                    });
                }
            }
        }
        net.output_bias[..buckets]
            .iter_mut()
            .for_each(|w| *w = next());
        net.check_accumulator_range(hidden)?;
        if replicate {
            let (row, bias) = (net.output_weights[0], net.output_bias[0]);
            net.output_weights.fill(row);
            net.output_bias.fill(bias);
        }
        Ok(net)
    }

    /// Rejects a net whose accumulators could wrap. They add and subtract i16 rows with wrapping
    /// arithmetic, which is right only while the true sum fits i16, so this bounds the sum of
    /// every hidden neuron over all positions the piece limits allow (see [`neuron_range`]).
    fn check_accumulator_range(&self, hidden: usize) -> Result<(), NetError> {
        for neuron in 0..hidden {
            let (hi, lo) = self.neuron_range(neuron);
            let sum = if hi > i32::from(i16::MAX) { hi } else { lo };
            if hi > i32::from(i16::MAX) || lo < i32::from(i16::MIN) {
                return Err(NetError::AccumulatorRange { neuron, sum });
            }
        }
        Ok(())
    }

    /// Largest and smallest value hidden neuron `n` can reach, over every king bucket and every
    /// position with at most one king, 15 other pieces, 8 pawns, 10 knights, bishops or rooks
    /// and 9 queens per side. Both perspectives use the same rows, so one suffices.
    fn neuron_range(&self, n: usize) -> (i32, i32) {
        let bias = i32::from(self.feature_bias[n]);
        let (mut hi, mut lo) = (i32::MIN, i32::MAX);
        for kb in 0..self.arch.king_buckets() {
            let sum = |sign| {
                (0..2)
                    .map(|theirs| self.extreme_side_sum(kb, theirs, n, sign))
                    .sum::<i32>()
            };
            hi = hi.max(bias + sum(1));
            lo = lo.min(bias + sum(-1));
        }
        (hi, lo)
    }

    /// Largest (or, with `sign = -1`, smallest) total one side's pieces can add to hidden neuron
    /// `n` in king bucket `kb` (`theirs`: 0 the perspective's own pieces, 1 the other side's):
    /// one king, at most 15 other pieces, at most 8 pawns (ranks 2-7), 10 knights, bishops or
    /// rooks and 9 queens (promotions). Greedy is exact for these per-type caps under one total
    /// cap. In a mirrored net the perspective's own king can only stand on files a-d of its
    /// bucket's ranks; every other piece can stand anywhere.
    fn extreme_side_sum(&self, kb: usize, theirs: usize, n: usize, sign: i32) -> i32 {
        let base = kb * INPUTS + theirs * 384;
        let row = |pt: PieceType, sq: usize| {
            sign * i32::from(self.feature_weights[base + pt as usize * 64 + sq][n])
        };
        let king_can_stand = |sq: usize| match self.arch {
            InputArch::Mirrored { king_buckets } if theirs == 0 => {
                sq % 8 < 4 && king_bucket(usize::from(king_buckets), sq) == kb
            }
            _ => true,
        };
        let king = (0..64)
            .filter(|&sq| king_can_stand(sq))
            .map(|sq| row(PieceType::King, sq))
            .max()
            .unwrap();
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

    /// The embedded net.
    pub fn embedded() -> &'static Network {
        static NET: LazyLock<Box<Network>> = LazyLock::new(|| {
            Network::from_bytes(NET_BYTES).expect("the embedded net does not load")
        });
        &NET
    }

    /// Reads and parses the net file at `path`. Nothing is kept on an error.
    ///
    /// The file must be a regular file of at most [`MAX_NET_FILE_BYTES`]; the read is bounded
    /// even if the file grows or its size lies (a `/proc` file), so a wrong path cannot exhaust
    /// memory or block on a pipe.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Box<Network>, LoadError> {
        Ok(Self::from_bytes(&read_net_file(path.as_ref())?)?)
    }

    /// The net new engines evaluate with: the one [`use_net_file`] last installed, else the
    /// embedded net.
    pub fn active() -> &'static Network {
        match *ACTIVE.read().unwrap_or_else(|e| e.into_inner()) {
            Some(net) => net,
            None => Self::embedded(),
        }
    }

    /// Output in centipawns for the side whose accumulator is `us`, from output layer `bucket`.
    pub fn output(&self, us: &[i16; HIDDEN], them: &[i16; HIDDEN], bucket: usize) -> i32 {
        if let Some(head) = &self.head {
            let out = head.forward(self.simd, us, them, bucket);
            return (i64::from(out) * i64::from(SCALE) / i64::from(Q_ACT * Q_HEAD)) as i32;
        }
        let (a, b) = simd::screlu_pair(self.simd, us, them, &self.output_weights[bucket]);
        self.scale_output(a, b, bucket)
    }

    /// The net has a dense head (a v4 net).
    pub fn has_head(&self) -> bool {
        self.head.is_some()
    }

    /// Centipawns from the two halves of the output layer (see [`simd::screlu_pair`]).
    #[inline(always)]
    fn scale_output(&self, a: i32, b: i32, bucket: usize) -> i32 {
        // Each half fits i32 (the loader's row bound), their sum and the scaling may not: i64.
        let sum = i64::from(a) + i64::from(b);
        let cp = (sum / i64::from(QA) + i64::from(self.output_bias[bucket])) * i64::from(SCALE)
            / i64::from(QA * QB);
        cp as i32
    }

    /// The input feature set of this net.
    pub fn arch(&self) -> InputArch {
        self.arch
    }

    /// The feature mapping of perspective `persp` on `board` (by where its king stands).
    #[inline]
    fn king_transform(&self, board: &Board, persp: Color) -> KingTransform {
        match self.arch {
            InputArch::Plain => KingTransform::default(),
            InputArch::Mirrored { .. } | InputArch::MirroredFactored { .. } => {
                match board.piece_bitboard(persp, PieceType::King).first_square() {
                    Some(k) => self.arch.transform(orient(persp, k)),
                    None => KingTransform::default(),
                }
            }
        }
    }

    /// Accumulators computed from scratch, indexed by perspective colour.
    pub fn refresh(&self, board: &Board) -> Accumulator {
        let mut acc = Accumulator {
            v: [self.feature_bias; 2],
        };
        for persp in [Color::White, Color::Black] {
            let t = self.king_transform(board, persp);
            let mut rows = RowList::new(&self.feature_bias);
            for color in [Color::White, Color::Black] {
                for pt in PIECE_TYPES {
                    for sq in board.piece_bitboard(color, pt) {
                        let piece = Piece {
                            piece_type: pt,
                            color,
                        };
                        rows.push(&self.feature_weights[feature(t, persp, piece, sq)]);
                    }
                }
            }
            for chunk in rows.as_slice().chunks(MAX_ROWS) {
                simd::accumulate(self.simd, &mut acc.v[persp as usize], chunk, &[]);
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

/// The net [`Network::active`] returns instead of the embedded one; `None` until a file is loaded.
static ACTIVE: RwLock<Option<&'static Network>> = RwLock::new(None);

/// Every net [`use_net_file`] has loaded, by the FNV-1a hash of its file. An engine borrows its net
/// for the life of the process (`NnueStack` holds a `&'static Network`), so a loaded net is never
/// freed; loading the same file again reuses it, so only distinct nets cost memory (about 5 MB at
/// the widest).
static LOADED: Mutex<Vec<(u64, &'static Network)>> = Mutex::new(Vec::new());

/// Reads the whole net file at `path`, within [`MAX_NET_FILE_BYTES`].
fn read_net_file(path: &Path) -> Result<Vec<u8>, LoadError> {
    let file = std::fs::File::open(path).map_err(LoadError::Io)?;
    let meta = file.metadata().map_err(LoadError::Io)?;
    if !meta.is_file() {
        return Err(LoadError::NotAFile);
    }
    if meta.len() > MAX_NET_FILE_BYTES {
        return Err(LoadError::TooLarge(meta.len()));
    }
    let mut bytes = Vec::with_capacity(meta.len() as usize);
    file.take(MAX_NET_FILE_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(LoadError::Io)?;
    if bytes.len() as u64 > MAX_NET_FILE_BYTES {
        return Err(LoadError::TooLarge(bytes.len() as u64));
    }
    Ok(bytes)
}

/// Loads the net file at `path` and makes it the net of every engine created from now on
/// ([`Network::active`]). Returns the file's header. On an error nothing changes: the net in use
/// stays in use.
///
/// Engines that already exist keep the net they have; the caller replaces them (the UCI handler
/// does, see `EvalFile` in `docs/uci.md`).
pub fn use_net_file(path: impl AsRef<Path>) -> Result<NetHeader, LoadError> {
    let bytes = read_net_file(path.as_ref())?;
    let (header, _) = NetHeader::parse(&bytes)?;
    let hash = fnv1a(&bytes);
    let mut loaded = LOADED.lock().unwrap_or_else(|e| e.into_inner());
    let net = match loaded.iter().find(|(h, _)| *h == hash) {
        Some(&(_, net)) => net,
        None => {
            let net: &'static Network = Box::leak(Network::from_bytes(&bytes)?);
            loaded.push((hash, net));
            net
        }
    };
    *ACTIVE.write().unwrap_or_else(|e| e.into_inner()) = Some(net);
    Ok(header)
}

/// Makes the embedded net the net of every engine created from now on again.
pub fn use_embedded_net() {
    *ACTIVE.write().unwrap_or_else(|e| e.into_inner()) = None;
}

const PIECE_TYPES: [PieceType; 6] = [
    PieceType::Pawn,
    PieceType::Knight,
    PieceType::Bishop,
    PieceType::Rook,
    PieceType::Queen,
    PieceType::King,
];

/// `sq` seen from `persp`'s side: ranks flipped for Black.
#[inline(always)]
fn orient(persp: Color, sq: Square) -> usize {
    if persp == Color::White {
        sq.index()
    } else {
        sq.index() ^ 56
    }
}

/// Input index of `piece` on `sq` as seen by `persp` with king transform `t`: own pieces first,
/// ranks mirrored for Black, then `t`'s file flip and king bucket.
#[inline(always)]
fn feature(t: KingTransform, persp: Color, piece: Piece, sq: Square) -> usize {
    let theirs = usize::from(piece.color != persp);
    t.index(theirs, piece.piece_type as usize, orient(persp, sq))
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

/// Feature rows to add or subtract, gathered so one kernel call keeps the sums in registers.
/// The board has at most 32 pieces; a list that fills up is applied in chunks by the caller.
struct RowList<'a> {
    rows: [&'a Row; 2 * MAX_ROWS],
    len: usize,
}

impl<'a> RowList<'a> {
    /// An empty list; `fill` only pads the unused slots.
    #[inline(always)]
    fn new(fill: &'a Row) -> Self {
        RowList {
            rows: [fill; 2 * MAX_ROWS],
            len: 0,
        }
    }

    #[inline(always)]
    fn push(&mut self, row: &'a Row) {
        self.rows[self.len] = row;
        self.len += 1;
    }

    #[inline(always)]
    fn as_slice(&self) -> &[&'a Row] {
        &self.rows[..self.len]
    }
}

/// Accumulators along the line being searched. [`push`](Self::push) only records the move; the
/// accumulators are brought up to date when a position is evaluated, so moves that are made
/// and taken back without an evaluation (futility pruning, late move pruning) cost nothing.
///
/// Each perspective is brought up to date on its own. With a mirrored net ([`InputArch`]) a king
/// move that crosses the d/e line or changes king bucket invalidates every feature of its own
/// perspective; that perspective is then rebuilt at the position evaluated from a refresh cache
/// (one accumulator per perspective and king transform, with the pieces it holds, so only the
/// pieces that differ are added or removed), and the other perspective is updated as usual.
pub struct NnueStack {
    net: &'static Network,
    entries: Vec<Entry>,
    top: usize,
    /// Refresh cache, `[perspective * 2 * MAX_KING_BUCKETS + KingTransform::slot]`.
    cache: Vec<CacheEntry>,
    /// The root position's castling rook files, `[colour][king side, queen side]`: fixed along
    /// a line (Chess960 starts them anywhere).
    castle_rook_files: [[u8; 2]; 2],
}

#[derive(Clone, Copy)]
struct Entry {
    acc: Accumulator,
    /// The move that led here from the entry below (unused at the root).
    mv: Move,
    /// `acc.v[p]` is up to date.
    fresh: [bool; 2],
    /// Each perspective's king transform at this position.
    kt: [KingTransform; 2],
    /// `mv` changed perspective `p`'s king transform, so `acc.v[p]` cannot be updated from
    /// the entry below.
    king_moved: [bool; 2],
    /// Where the rook starts and lands when `mv` castles (unused otherwise).
    castle_rook: (Square, Square),
}

/// An accumulator of one perspective and king transform, and the pieces it holds.
#[derive(Clone, Copy)]
struct CacheEntry {
    acc: [i16; HIDDEN],
    pieces: [[Bitboard; 6]; 2],
}

impl NnueStack {
    /// Room for `plies` moves above the root, with the active net ([`Network::active`]: the
    /// embedded one unless `EvalFile` loaded another).
    pub fn new(plies: usize) -> Self {
        Self::with_net(Network::active(), plies)
    }

    /// Room for `plies` moves above the root, with `net`.
    pub fn with_net(net: &'static Network, plies: usize) -> Self {
        let blank = Entry {
            acc: Accumulator {
                v: [[0; HIDDEN]; 2],
            },
            mv: Move::NONE,
            fresh: [false; 2],
            kt: [KingTransform::default(); 2],
            king_moved: [false; 2],
            castle_rook: (Square::from_index(0), Square::from_index(0)),
        };
        // An empty board's accumulator is the bias, whatever the transform.
        let empty = CacheEntry {
            acc: net.feature_bias,
            pieces: [[Bitboard(0); 6]; 2],
        };
        NnueStack {
            net,
            entries: vec![blank; plies + 1],
            top: 0,
            cache: vec![empty; 2 * 2 * MAX_KING_BUCKETS],
            castle_rook_files: [[7, 0]; 2],
        }
    }

    /// Start a new line at `board`.
    pub fn reset(&mut self, board: &Board) {
        self.top = 0;
        let e = &mut self.entries[0];
        e.acc = self.net.refresh(board);
        e.fresh = [true; 2];
        e.kt = [Color::White, Color::Black].map(|c| self.net.king_transform(board, c));
        self.castle_rook_files = [Color::White, Color::Black].map(|c| {
            [true, false].map(|kingside| board.castle_rook_file(c, kingside).unwrap_or(NO_ROOK))
        });
    }

    /// `mv` is about to be made on the current position.
    #[inline]
    pub fn push(&mut self, mv: Move) {
        let kt = self.entries[self.top].kt;
        self.top += 1;
        let e = &mut self.entries[self.top];
        e.mv = mv;
        e.fresh = [false; 2];
        e.kt = kt;
        e.king_moved = [false; 2];
        if mv.move_type == MoveType::Castle {
            let (side, rook_to) = if mv.to.file() == 6 { (0, 5) } else { (1, 3) };
            let rook_from = self.castle_rook_files[mv.piece.color as usize][side];
            e.castle_rook = (
                Square::from_coords(rook_from, mv.to.rank()),
                Square::from_coords(rook_to, mv.to.rank()),
            );
        }
        if mv.piece.piece_type == PieceType::King && self.net.arch != InputArch::Plain {
            let c = mv.piece.color;
            let t = self.net.arch.transform(orient(c, mv.to));
            e.kt[c as usize] = t;
            e.king_moved[c as usize] = t != kt[c as usize];
        }
    }

    /// The last pushed move was taken back.
    #[inline]
    pub fn pop(&mut self) {
        self.top -= 1;
    }

    /// Evaluation of the current position (which must be `board`) for the side to move.
    pub fn evaluate(&mut self, board: &Board) -> i32 {
        let (stm, bucket) = (board.side_to_move(), board_bucket(board));
        let fused = self.update_and_evaluate(stm, bucket);
        if let Some(eval) = fused {
            debug_assert_eq!(
                eval,
                self.net.evaluate(board),
                "fused update and evaluation differ from a refresh"
            );
            return eval;
        }
        self.update_to_top(board);
        debug_assert_eq!(
            self.entries[self.top].fresh, [true; 2],
            "a perspective of the top accumulator is still stale after the update"
        );
        let acc = &self.entries[self.top].acc;
        debug_assert!(
            {
                let full = self.net.refresh(board);
                full.v == acc.v
            },
            "incremental accumulator differs from a refresh"
        );
        acc.evaluate(self.net, stm, bucket)
    }

    /// The common case of [`evaluate`](Self::evaluate): both perspectives of the top entry are
    /// stale, the entry below is fresh and the move changed no king transform. Update both from
    /// the entry below and run the output layer on the registers as they are written
    /// ([`simd::apply_screlu`]). `None` (nothing changed) in every other case.
    #[inline]
    fn update_and_evaluate(&mut self, stm: Color, bucket: usize) -> Option<i32> {
        let top = self.top;
        if top == 0 {
            return None;
        }
        let (below, above) = self.entries.split_at_mut(top);
        let (prev, e) = (&below[top - 1], &mut above[0]);
        if e.fresh != [false; 2] || e.king_moved != [false; 2] || prev.fresh != [true; 2] {
            return None;
        }
        if self.net.head.is_some() {
            // The dense head reads the whole accumulators: update them, then run it.
            update(self.net, &prev.acc, e, [true; 2], None);
            return Some(e.acc.evaluate(self.net, stm, bucket));
        }
        update(self.net, &prev.acc, e, [true; 2], Some((stm, bucket)))
    }

    /// Bring both perspectives of the top entry up to date.
    #[inline]
    fn update_to_top(&mut self, board: &Board) {
        let top = self.top;
        // Per perspective: the entry to update from, or a rebuild at the top when a king move
        // on the way down changed its transform.
        let mut from = [top; 2];
        let mut rebuild = [false; 2];
        for p in 0..2 {
            let mut i = top;
            while !self.entries[i].fresh[p] {
                if self.entries[i].king_moved[p] {
                    rebuild[p] = true;
                    break;
                }
                i -= 1;
            }
            from[p] = i;
        }
        let lowest = (0..2)
            .filter(|&p| !rebuild[p])
            .map(|p| from[p])
            .min()
            .unwrap_or(top);
        for j in lowest + 1..=top {
            let which = [0, 1].map(|p| !rebuild[p] && from[p] < j);
            let (below, above) = self.entries.split_at_mut(j);
            update(self.net, &below[j - 1].acc, &mut above[0], which, None);
        }
        for (p, _) in rebuild.iter().enumerate().filter(|(_, r)| **r) {
            self.rebuild(board, p);
        }
    }

    /// Recompute perspective `p` of the top entry (whose position is `board`) from the refresh
    /// cache, and leave the result in the cache.
    fn rebuild(&mut self, board: &Board, p: usize) {
        let net = self.net;
        let e = &mut self.entries[self.top];
        let t = e.kt[p];
        let persp = if p == 0 { Color::White } else { Color::Black };
        let slot = &mut self.cache[p * 2 * MAX_KING_BUCKETS + t.slot()];
        let mut adds = RowList::new(&net.feature_bias);
        let mut subs = RowList::new(&net.feature_bias);
        for color in [Color::White, Color::Black] {
            for pt in PIECE_TYPES {
                let now = board.piece_bitboard(color, pt);
                let had = slot.pieces[color as usize][pt as usize];
                let piece = Piece {
                    piece_type: pt,
                    color,
                };
                for sq in now & !had {
                    adds.push(&net.feature_weights[feature(t, persp, piece, sq)]);
                }
                for sq in had & !now {
                    subs.push(&net.feature_weights[feature(t, persp, piece, sq)]);
                }
                slot.pieces[color as usize][pt as usize] = now;
            }
        }
        simd::accumulate(net.simd, &mut slot.acc, adds.as_slice(), subs.as_slice());
        e.acc.v[p] = slot.acc;
        e.fresh[p] = true;
    }

    /// The accumulators of the current position after bringing them up to date (tests).
    #[cfg(test)]
    fn accumulator(&mut self, board: &Board) -> Accumulator {
        self.update_to_top(board);
        self.entries[self.top].acc
    }
}

/// The feature rows a move adds and removes for perspective `p` (0 White, 1 Black) with king
/// transform `t`.
#[inline(always)]
fn move_rows<'a>(
    net: &'a Network,
    t: KingTransform,
    p: usize,
    adds: &[(Piece, Square); 2],
    subs: &[(Piece, Square); 2],
) -> ([&'a Row; 2], [&'a Row; 2]) {
    let persp = if p == 0 { Color::White } else { Color::Black };
    let row = |(pc, sq): (Piece, Square)| &net.feature_weights[feature(t, persp, pc, sq)];
    ([row(adds[0]), row(adds[1])], [row(subs[0]), row(subs[1])])
}

/// The first `N` of two rows.
#[inline(always)]
fn first<const N: usize>(r: [&Row; 2]) -> [&Row; N] {
    std::array::from_fn(|i| r[i])
}

/// Fill the perspectives `which` of `e.acc` from `prev` and the move `e.mv`. With `out` (the
/// side to move and the output bucket) and both perspectives, also return the evaluation,
/// computed while the accumulators are written (see [`simd::apply_screlu`]).
#[inline]
fn update(
    net: &Network,
    prev: &Accumulator,
    e: &mut Entry,
    which: [bool; 2],
    out: Option<(Color, usize)>,
) -> Option<i32> {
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
            let (rook_from, rook_to) = e.castle_rook;
            let rook = Piece {
                piece_type: PieceType::Rook,
                color: us,
            };
            adds[1] = (rook, rook_to);
            subs[1] = (rook, rook_from);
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
    let kt = e.kt;
    let rows = |p: usize| move_rows(net, kt[p], p, &adds, &subs);
    let [d0, d1] = &mut e.acc.v;
    let [p0, p1] = &prev.v;
    let simd = net.simd;
    let mut eval = None;
    // One kernel call per perspective set and move shape, so the row counts are constants.
    macro_rules! go {
        ($na:literal, $ns:literal) => {{
            let a = first::<$na>;
            let s = first::<$ns>;
            match which {
                [true, true] => {
                    let ((a0, s0), (a1, s1)) = (rows(0), rows(1));
                    let (dst, src) = ([d0, d1], [p0, p1]);
                    let (adds, subs) = ([a(a0), a(a1)], [s(s0), s(s1)]);
                    match out {
                        Some((stm, bucket)) => {
                            let w = &net.output_weights[bucket];
                            let (x, y) =
                                simd::apply_screlu(simd, dst, src, adds, subs, stm as usize, w);
                            eval = Some(net.scale_output(x, y, bucket));
                        }
                        None => simd::apply(simd, dst, src, adds, subs),
                    }
                }
                [true, false] => {
                    let (a0, s0) = rows(0);
                    simd::apply(simd, [d0], [p0], [a(a0)], [s(s0)])
                }
                [false, true] => {
                    let (a1, s1) = rows(1);
                    simd::apply(simd, [d1], [p1], [a(a1)], [s(s1)])
                }
                [false, false] => {}
            }
        }};
    }
    match (n_add, n_sub) {
        (1, 1) => go!(1, 1),
        (1, 2) => go!(1, 2),
        (2, 2) => go!(2, 2),
        _ => unreachable!("a move adds one or two features and removes one or two"),
    }
    for (f, w) in e.fresh.iter_mut().zip(which) {
        *f |= w;
    }
    eval
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shipped net is 768 wide: a `hidden-512` or `hidden-640` build cannot load it, so the tests
    /// that need it are ignored there and the kernel and header tests still run.
    const SHIPPED_NET_FITS: bool = !cfg!(any(
        feature = "hidden-512",
        feature = "hidden-640",
        feature = "hidden-1024"
    ));

    /// The accumulators add and subtract i16 rows with wrapping arithmetic, which gives the
    /// right answer only when the true sum fits i16. Check that it does for every position the
    /// piece limits allow, for every neuron of the embedded net.
    #[test]
    #[cfg_attr(
        any(
            feature = "hidden-512",
            feature = "hidden-640",
            feature = "hidden-1024"
        ),
        ignore = "needs the shipped 768-wide net"
    )]
    fn accumulators_cannot_overflow_i16() {
        let net = Network::embedded();
        let mut worst = (0, 0);
        for n in 0..HIDDEN {
            let (hi, lo) = net.neuron_range(n);
            worst = (worst.0.max(hi), worst.1.min(lo));
        }
        assert!(
            worst.0 <= i32::from(i16::MAX) && worst.1 >= i32::from(i16::MIN),
            "accumulator range {worst:?} does not fit i16"
        );
        net.check_accumulator_range(HIDDEN).unwrap();
    }

    /// The output layer computes `(c * w) as i16 * c` with `c` in 0..=QA, then sums 2 * HIDDEN
    /// of those in i32: neither step may overflow, whatever the accumulators hold.
    #[test]
    #[cfg_attr(
        any(
            feature = "hidden-512",
            feature = "hidden-640",
            feature = "hidden-1024"
        ),
        ignore = "needs the shipped 768-wide net"
    )]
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

    /// A copy of `net` that runs the kernels `simd`.
    fn with_simd(net: &Network, simd: Simd) -> &'static Network {
        // SAFETY: as in `Network::from_bytes`: all-zero bits are a valid `Network`.
        let mut copy: Box<Network> = unsafe { Box::new_zeroed().assume_init() };
        copy.feature_weights.copy_from_slice(&net.feature_weights);
        copy.feature_bias = net.feature_bias;
        copy.output_weights = net.output_weights;
        copy.output_bias = net.output_bias;
        copy.arch = net.arch;
        copy.simd = simd;
        copy.head = net.head.clone();
        Box::leak(copy)
    }

    /// Xorshift for the kernel tests.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }

        /// Any i16 values: the kernels must wrap exactly as the portable code does.
        fn row(&mut self) -> Row {
            std::array::from_fn(|_| self.next() as i16)
        }
    }

    /// Every kernel set this machine runs, the portable one first; on x86-64 that includes
    /// the SSE4.1 and, with AVX2, the AVX2 kernels, so they are always tested where they are
    /// used (all of them, whatever `LEMONATE_SIMD` caps the engine to).
    ///
    /// `LEMONATE_REQUIRE_KERNELS` (comma-separated: `sse41`, `avx2`, `avxvnni`) names kernels that
    /// must be among them. CI sets it, so a runner without AVX2 fails the tests instead of
    /// quietly testing the portable kernels alone.
    fn kernels() -> Vec<Simd> {
        let simds = Simd::available();
        assert_eq!(simds[0], Simd::Scalar);
        let required = std::env::var("LEMONATE_REQUIRE_KERNELS").unwrap_or_default();
        for name in required.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let simd = match name {
                "sse41" => Simd::Sse41,
                "avx2" => Simd::Avx2,
                "avxvnni" => Simd::AvxVnni,
                other => panic!("LEMONATE_REQUIRE_KERNELS: unknown kernel set {other:?}"),
            };
            assert!(
                simds.contains(&simd),
                "LEMONATE_REQUIRE_KERNELS wants {name}, but this machine runs only {simds:?}"
            );
        }
        #[cfg(target_arch = "x86_64")]
        {
            assert_eq!(
                simds.contains(&Simd::Sse41),
                std::arch::is_x86_feature_detected!("sse4.1")
                    && std::arch::is_x86_feature_detected!("ssse3")
            );
            assert_eq!(
                simds.contains(&Simd::Avx2),
                std::arch::is_x86_feature_detected!("avx2")
            );
            assert_eq!(
                simds.contains(&Simd::AvxVnni),
                std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("avxvnni")
            );
        }
        simds
    }

    /// The outputs of every `apply` shape the search uses, on one or both perspectives.
    fn apply_outputs(simd: Simd, r: &[Row]) -> Vec<Row> {
        let mut out = vec![[0i16; HIDDEN]; 2 * 6];
        let (one, two) = out.split_at_mut(6);
        let [d1, d2, d3, d4, d5, d6] = one else {
            unreachable!()
        };
        simd::apply(simd, [d1], [&r[0]], [[&r[1]]], [[&r[2]]]);
        simd::apply(simd, [d2], [&r[0]], [[&r[1]]], [[&r[2], &r[3]]]);
        simd::apply(simd, [d3], [&r[0]], [[&r[1], &r[4]]], [[&r[2], &r[3]]]);
        simd::apply(
            simd,
            [d4, d5],
            [&r[0], &r[5]],
            [[&r[1], &r[6]], [&r[7], &r[8]]],
            [[&r[2], &r[3]], [&r[9], &r[10]]],
        );
        simd::apply(simd, [d6], [&r[11]], [[&r[12]]], [[]]);
        let [e1, e2, e3, e4, e5, e6] = two else {
            unreachable!()
        };
        simd::apply(
            simd,
            [e1, e2],
            [&r[0], &r[5]],
            [[&r[1]], [&r[6]]],
            [[&r[2]], [&r[7]]],
        );
        simd::apply(
            simd,
            [e3, e4],
            [&r[0], &r[5]],
            [[&r[1]], [&r[6]]],
            [[&r[2], &r[3]], [&r[7], &r[8]]],
        );
        simd::apply(simd, [e5], [&r[13]], [[]], [[&r[14], &r[15]]]);
        *e6 = r[16];
        out
    }

    /// The largest weight magnitude every weight of a row may have so that the row loads: at most
    /// `MAX_OUTPUT_WEIGHT`, and `HIDDEN * QA * QA * w` within i32 (86 at 384 neurons, 127 at 256).
    fn max_uniform_output_weight() -> i16 {
        let by_row = i64::from(i32::MAX) / (HIDDEN as i64 * i64::from(QA) * i64::from(QA));
        by_row.min(i64::from(MAX_OUTPUT_WEIGHT)) as i16
    }

    #[test]
    fn every_kernel_matches_scalar_on_random_rows() {
        let simds = kernels();
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for round in 0..300 {
            let rows: Vec<Row> = (0..2 * MAX_ROWS + 1).map(|_| rng.row()).collect();
            let refs: Vec<&Row> = rows.iter().collect();
            let (n_add, n_sub) = (rng.below(MAX_ROWS + 1), rng.below(MAX_ROWS + 1));
            let (adds, subs) = (
                &refs[1..1 + n_add],
                &refs[1 + MAX_ROWS..1 + MAX_ROWS + n_sub],
            );
            // Output layer inputs: any accumulator, weights within the loader's bounds (each at most
            // `wmax`, so a half's worst-case dot product fits i32 whatever `HIDDEN` is); every few
            // rounds the extremes, where each half's sum is largest.
            let wmax = max_uniform_output_weight();
            let (us, them) = (rng.row(), rng.row());
            let mut w: [i16; 2 * HIDDEN] =
                std::array::from_fn(|_| rng.below(2 * wmax as usize + 1) as i16 - wmax);
            let (us, them) = match round % 3 {
                0 => {
                    w.fill(if round % 2 == 0 { wmax } else { -wmax });
                    ([QA as i16; HIDDEN], [i16::MAX; HIDDEN])
                }
                _ => (us, them),
            };
            let run = |simd| {
                let mut acc = rows[0];
                simd::accumulate(simd, &mut acc, adds, subs);
                (
                    apply_outputs(simd, &rows),
                    acc,
                    simd::screlu_pair(simd, &us, &them, &w),
                )
            };
            let expected = run(Simd::Scalar);
            for &simd in &simds[1..] {
                assert!(run(simd) == expected, "{simd:?} differs in round {round}");
            }
        }
    }

    /// `apply_screlu` is `apply` on both perspectives followed by `screlu_pair`, bit for bit, for
    /// every move shape and either side to move: random rows, and every few rounds the extremes
    /// where the output halves are largest.
    #[test]
    fn fused_apply_screlu_matches_apply_then_screlu_pair() {
        let mut rng = Rng(0xfeed_5eed_0123_4567);
        let wmax = max_uniform_output_weight();
        for round in 0..200 {
            let rows: Vec<Row> = (0..10).map(|_| rng.row()).collect();
            let r: Vec<&Row> = rows.iter().collect();
            let mut w: [i16; 2 * HIDDEN] =
                std::array::from_fn(|_| rng.below(2 * wmax as usize + 1) as i16 - wmax);
            let mut src = [rows[0], rows[1]];
            if round % 3 == 0 {
                w.fill(if round % 2 == 0 { wmax } else { -wmax });
                src = [[QA as i16; HIDDEN]; 2];
            }
            let [s0, s1] = &src;
            for simd in kernels() {
                for stm in 0..2 {
                    macro_rules! check {
                        ($a:literal, $s:literal, $adds:expr, $subs:expr) => {{
                            let (mut f0, mut f1) = ([0i16; HIDDEN], [0i16; HIDDEN]);
                            let got = simd::apply_screlu(
                                simd,
                                [&mut f0, &mut f1],
                                [s0, s1],
                                $adds,
                                $subs,
                                stm,
                                &w,
                            );
                            let (mut d0, mut d1) = ([0i16; HIDDEN], [0i16; HIDDEN]);
                            simd::apply(simd, [&mut d0, &mut d1], [s0, s1], $adds, $subs);
                            let want = if stm == 0 {
                                simd::screlu_pair(simd, &d0, &d1, &w)
                            } else {
                                simd::screlu_pair(simd, &d1, &d0, &w)
                            };
                            assert_eq!(
                                (got, f0, f1),
                                (want, d0, d1),
                                "{simd:?} stm {stm} shape {}/{} round {round}",
                                $a,
                                $s
                            );
                        }};
                    }
                    check!(1, 1, [[r[2]], [r[3]]], [[r[4]], [r[5]]]);
                    check!(1, 2, [[r[2]], [r[3]]], [[r[4], r[6]], [r[5], r[7]]]);
                    check!(
                        2,
                        2,
                        [[r[2], r[8]], [r[3], r[9]]],
                        [[r[4], r[6]], [r[5], r[7]]]
                    );
                }
            }
        }
    }

    /// The portable kernels against plain arithmetic, so the reference itself is right.
    #[test]
    fn scalar_kernels_compute_the_documented_sums() {
        let mut rng = Rng(77);
        let rows: Vec<Row> = (0..4).map(|_| rng.row()).collect();
        let mut acc = rows[0];
        simd::accumulate(Simd::Scalar, &mut acc, &[&rows[1], &rows[2]], &[&rows[3]]);
        let mut dst = [0; HIDDEN];
        simd::apply(
            Simd::Scalar,
            [&mut dst],
            [&rows[0]],
            [[&rows[1], &rows[2]]],
            [[&rows[3]]],
        );
        for i in 0..HIDDEN {
            let want = rows[0][i]
                .wrapping_add(rows[1][i])
                .wrapping_add(rows[2][i])
                .wrapping_sub(rows[3][i]);
            assert_eq!((acc[i], dst[i]), (want, want), "neuron {i}");
        }
        let x: Row = std::array::from_fn(|i| i as i16 - 20);
        let w: [i16; 2 * HIDDEN] = std::array::from_fn(|i| (i % 255) as i16 - 127);
        let half = |x: &Row, w: &[i16]| -> i64 {
            x.iter()
                .zip(w)
                .map(|(&v, &w)| i64::from(v.clamp(0, QA as i16)).pow(2) * i64::from(w))
                .sum()
        };
        let (a, b) = simd::screlu_pair(Simd::Scalar, &x, &rows[1], &w);
        assert_eq!(
            (i64::from(a), i64::from(b)),
            (half(&x, &w[..HIDDEN]), half(&rows[1], &w[HIDDEN..]))
        );
    }

    #[test]
    #[cfg_attr(
        any(
            feature = "hidden-512",
            feature = "hidden-640",
            feature = "hidden-1024"
        ),
        ignore = "needs the shipped 768-wide net"
    )]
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
    #[cfg_attr(
        any(
            feature = "hidden-512",
            feature = "hidden-640",
            feature = "hidden-1024"
        ),
        ignore = "needs the shipped 768-wide net"
    )]
    fn incremental_matches_refresh() {
        check_incremental(Network::embedded(), &INCREMENTAL_FENS, 20);
    }

    const INCREMENTAL_FENS: [&str; 4] = [
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    ];

    /// Positions where the kings walk about: they cross the d/e line and change rank often.
    const KING_WALK_FENS: [&str; 3] = [
        "8/8/3k4/2p5/4P3/3K4/8/8 w - - 0 1",
        "4k3/2r5/8/3p4/3P4/8/5R2/3K4 b - - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
    ];

    /// Plays `games` random games of 40 plies from each of `fens` with `net`, evaluating at
    /// random plies (so several moves, and king moves, are applied at once) and after random
    /// take-backs, and checks the incremental accumulators and evaluation against a refresh.
    /// Returns the number of king moves that changed their side's king transform.
    /// Runs with every kernel set this machine has ([`kernels`]), and checks each evaluation
    /// against the portable kernels too.
    fn check_incremental(net: &'static Network, fens: &[&str], games: usize) -> usize {
        let scalar = with_simd(net, Simd::Scalar);
        let mut crossings = 0;
        for simd in kernels() {
            crossings = check_incremental_with(with_simd(net, simd), scalar, fens, games);
        }
        crossings
    }

    fn check_incremental_with(
        net: &'static Network,
        scalar: &Network,
        fens: &[&str],
        games: usize,
    ) -> usize {
        let mut seed = 0x1234_5678u64;
        let mut rand = |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        let mut crossings = 0;
        for fen in fens {
            for _ in 0..games {
                let mut board = Board::from_fen(fen).unwrap();
                let mut stack = NnueStack::with_net(net, 64);
                stack.reset(&board);
                let mut undo = Vec::new();
                let check = |stack: &mut NnueStack, board: &Board| {
                    let eval = stack.evaluate(board);
                    assert_eq!(eval, net.evaluate(board), "{fen}");
                    assert_eq!(
                        eval,
                        scalar.evaluate(board),
                        "{fen}: {:?} vs scalar",
                        net.simd
                    );
                    assert!(
                        stack.accumulator(board).v == net.refresh(board).v,
                        "{fen}: accumulators differ"
                    );
                };
                for _ in 0..40 {
                    let moves = board.generate_legal_moves();
                    if moves.is_empty() {
                        break;
                    }
                    let mv = moves[rand(moves.len())];
                    if mv.piece.piece_type == PieceType::King {
                        let c = mv.piece.color;
                        let (a, b) = (orient(c, mv.from), orient(c, mv.to));
                        crossings += usize::from(net.arch.transform(a) != net.arch.transform(b));
                    }
                    stack.push(mv);
                    undo.push((mv, board.do_move(mv)));
                    if rand(3) == 0 {
                        check(&mut stack, &board);
                    }
                    if rand(4) == 0 {
                        let (m, st) = undo.pop().unwrap();
                        board.undo_move(m, st);
                        stack.pop();
                        check(&mut stack, &board);
                    }
                }
            }
        }
        crossings
    }

    /// A v3 net with `king_buckets` king buckets and random weights from `seed`, small enough
    /// to pass the range checks: a stand-in for a trained net.
    fn random_v3_bytes(king_buckets: u8, seed: u64) -> Vec<u8> {
        let header = NetHeader::for_arch(InputArch::Mirrored { king_buckets });
        let mut s = seed | 1;
        let mut rand = |lo: i32, hi: i32| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (lo + (s % (hi - lo + 1) as u64) as i32) as i16
        };
        let mut v = header.to_bytes().to_vec();
        let mut push = |w: i16| v.extend_from_slice(&w.to_le_bytes());
        for _ in 0..usize::from(header.inputs) * HIDDEN {
            push(rand(-40, 40));
        }
        for _ in 0..HIDDEN {
            push(rand(0, 300));
        }
        for _ in 0..BUCKETS * 2 * HIDDEN {
            push(rand(-60, 60));
        }
        for _ in 0..BUCKETS {
            push(rand(-2000, 2000));
        }
        assert_eq!(v.len(), HEADER_SIZE + 2 * header.payload_words() as usize);
        v
    }

    fn leaked(bytes: &[u8]) -> &'static Network {
        Box::leak(Network::from_bytes(bytes).unwrap())
    }

    /// A v3 net's incremental accumulators agree with a refresh through king moves across the
    /// d/e line and between king buckets, through castling both ways, with 1, 2 and 4 buckets;
    /// such moves really happen in the games played.
    #[test]
    fn v3_incremental_matches_refresh_across_king_moves() {
        for kb in [1u8, 2, 4] {
            let net = leaked(&random_v3_bytes(kb, 0x9e37 + u64::from(kb)));
            assert_eq!(net.arch(), InputArch::Mirrored { king_buckets: kb });
            let walks = check_incremental(net, &KING_WALK_FENS, 12);
            assert!(
                walks > 50,
                "{kb} buckets: only {walks} king transform changes"
            );
            check_incremental(net, &INCREMENTAL_FENS, 6);
        }
    }

    /// One position reached by king moves that change the transform several times in a row
    /// (e1-d1-e1-d2-e3 and back), so the refresh cache is reused with pieces changed in
    /// between.
    #[test]
    fn v3_refresh_cache_follows_the_board() {
        let net = leaked(&random_v3_bytes(4, 77));
        let mut board = Board::from_fen("4k3/3pp3/8/8/8/8/3PP3/4K3 w - - 0 1").unwrap();
        let mut stack = NnueStack::with_net(net, 64);
        stack.reset(&board);
        let mut undo = Vec::new();
        let line = [
            "e1d1", "e8d8", "d1e1", "d8e8", "e2e4", "e7e5", "e1e2", "e8e7", "e2d3", "e7d6", "d3c3",
            "d6c6", "c3d3", "c6d6", "d3e3", "d6e7",
        ];
        for uci in line {
            let moves = board.generate_legal_moves();
            let mv = crate::uci::parse_uci_move(uci, &moves)
                .unwrap_or_else(|| panic!("{uci} is not legal"));
            stack.push(mv);
            undo.push((mv, board.do_move(mv)));
            assert!(
                stack.accumulator(&board).v == net.refresh(&board).v,
                "{uci}"
            );
        }
        while let Some((m, st)) = undo.pop() {
            board.undo_move(m, st);
            stack.pop();
            assert!(stack.accumulator(&board).v == net.refresh(&board).v);
        }
    }

    /// Castling with the king and rook anywhere on the back rank (Chess960), where the king may
    /// land on the rook's square or stay put: the incremental accumulators agree with a refresh,
    /// in every net shape, through the castling moves and back.
    #[test]
    fn incremental_updates_follow_chess960_castling() {
        let mut castles = 0;
        for (kb, seed) in [(1u8, 3u64), (4, 4)] {
            let net = leaked(&random_v3_bytes(kb, seed));
            for fen in [
                "1r2k1r1/8/8/8/8/8/8/1R2K1R1 w GBgb - 0 1", // king lands on a rook's square
                "2kr3r/8/8/8/8/8/8/2KR3R w HDhd - 0 1",     // rook d1 castles king side
                "rk4r1/8/8/8/8/8/8/RK4R1 w GAga - 0 1",     // king b1 moves one file
                "r2k2r1/8/8/8/8/8/8/R2K2R1 w GAga - 0 1",   // king d1, rooks a1 and g1
                "4k3/8/8/8/8/8/8/R3K2R w HA - 0 1",         // the standard game
            ] {
                for side in ["w", "b"] {
                    let fen = fen.replacen(" w ", &format!(" {side} "), 1);
                    let mut board = Board::from_fen(&fen).unwrap();
                    let mut stack = NnueStack::with_net(net, 8);
                    stack.reset(&board);
                    for mv in board
                        .generate_legal_moves()
                        .into_iter()
                        .filter(|m| m.move_type == MoveType::Castle)
                    {
                        stack.push(mv);
                        let undo = board.do_move(mv);
                        assert!(
                            stack.accumulator(&board).v == net.refresh(&board).v,
                            "{fen} after {mv:?}"
                        );
                        board.undo_move(mv, undo);
                        stack.pop();
                        assert!(stack.accumulator(&board).v == net.refresh(&board).v);
                        castles += 1;
                    }
                }
            }
        }
        assert!(castles >= 12, "only {castles} castling moves tried");
    }

    /// Swapping the colours and flipping the board gives the same evaluation, in a v3 net too.
    #[test]
    fn v3_evaluation_is_colour_symmetric() {
        let net = leaked(&random_v3_bytes(4, 5));
        let pairs = [
            (
                "r1bqk2r/pp1nbppp/2p2n2/3p4/3P4/2N1PN2/PPP1BPPP/R1BQK2R w KQkq - 0 1",
                "r1bqk2r/ppp1bppp/2n1pn2/3p4/3P4/2P2N2/PP1NBPPP/R1BQK2R b KQkq - 0 1",
            ),
            (
                "8/5k2/8/3Pp3/8/8/2K5/8 w - - 0 1",
                "8/2k5/8/8/3pP3/8/5K2/8 b - - 0 1",
            ),
            (
                "8/8/2k5/8/4P3/8/6K1/8 b - - 0 1",
                "8/6k1/8/4p3/8/2K5/8/8 w - - 0 1",
            ),
        ];
        for (a, b) in pairs {
            let ea = net.evaluate(&Board::from_fen(a).unwrap());
            let eb = net.evaluate(&Board::from_fen(b).unwrap());
            assert_eq!(ea, eb, "{a} vs {b}");
        }
    }

    /// `fen` with its files mirrored (a <-> h); castling rights and en passant are dropped.
    fn mirror_files(fen: &str) -> String {
        let mut parts = fen.split(' ');
        let rows: Vec<String> = parts
            .next()
            .unwrap()
            .split('/')
            .map(|r| r.chars().rev().collect())
            .collect();
        format!("{} {} - - 0 1", rows.join("/"), parts.next().unwrap())
    }

    /// A mirrored net cannot tell a position from its file mirror image; the plain net 9 can
    /// (so the comparison is not empty).
    #[test]
    #[cfg_attr(
        any(
            feature = "hidden-512",
            feature = "hidden-640",
            feature = "hidden-1024"
        ),
        ignore = "needs the shipped 768-wide net"
    )]
    fn v3_evaluation_is_mirror_symmetric() {
        let fens = [
            "r1bq1rk1/pp1nbppp/2p2n2/3p4/3P4/2N1PN2/PPP1BPPP/R1BQ1RK1 w - - 0 1",
            "8/5k2/8/3Pp3/8/8/2K5/8 w - - 0 1",
            "2kr4/ppp5/8/8/8/8/5PPP/4R1K1 b - - 0 1",
            "8/8/8/2k5/8/4K3/6P1/8 w - - 0 1",
        ];
        for kb in [1u8, 2, 4] {
            let net = leaked(&random_v3_bytes(kb, 11));
            for fen in fens {
                let m = mirror_files(fen);
                let a = net.evaluate(&Board::from_fen(fen).unwrap());
                let b = net.evaluate(&Board::from_fen(&m).unwrap());
                assert_eq!(a, b, "{kb} buckets: {fen} vs {m}");
            }
        }
        let plain = Network::embedded();
        let differs = fens.iter().any(|f| {
            plain.evaluate(&Board::from_fen(f).unwrap())
                != plain.evaluate(&Board::from_fen(&mirror_files(f)).unwrap())
        });
        // Only a shipped v2 net (net 9) is unmirrored; a shipped v3 net (net 10) or v4 net (net 14h) is mirrored too.
        let shipped = NetHeader::parse(NET_BYTES).unwrap().0.version;
        if shipped != VERSION_MIRRORED && shipped != VERSION_DENSE {
            assert!(
                differs,
                "net 9 is not mirrored, so some position should differ"
            );
        }
    }

    /// The mapping itself: files e-h flip, ranks pick the king bucket, plain nets never move.
    #[test]
    fn king_transform_mapping() {
        let sq = |name: &str| Square::from_algebraic(name).unwrap().index();
        let kb4 = InputArch::Mirrored { king_buckets: 4 };
        let kb1 = InputArch::Mirrored { king_buckets: 1 };
        assert_eq!(kb4.inputs(), 3072);
        assert_eq!(kb1.inputs(), 768);
        assert_eq!(InputArch::Plain.inputs(), 768);
        // White knight on b1, own king on e1: mirrored to g1 (6), bucket 0.
        assert_eq!(kb4.feature(sq("e1"), 0, 1, sq("b1")), 64 + 6);
        assert_eq!(kb4.feature(sq("d1"), 0, 1, sq("b1")), 64 + 1);
        assert_eq!(InputArch::Plain.feature(sq("e1"), 0, 1, sq("b1")), 64 + 1);
        // Enemy queen on h8, own king on c2 (bucket 1) and on f5 (bucket 3, mirrored to a8).
        assert_eq!(kb4.feature(sq("c2"), 1, 4, sq("h8")), 768 + 384 + 256 + 63);
        assert_eq!(
            kb4.feature(sq("f5"), 1, 4, sq("h8")),
            3 * 768 + 384 + 256 + 56
        );
        assert_eq!(kb1.feature(sq("f5"), 1, 4, sq("h8")), 384 + 256 + 56);
        let ranks: Vec<usize> = (0..8).map(|r| king_bucket(4, r * 8)).collect();
        assert_eq!(ranks, [0, 1, 2, 2, 3, 3, 3, 3]);
        let ranks: Vec<usize> = (0..8).map(|r| king_bucket(2, r * 8 + 7)).collect();
        assert_eq!(ranks, [0, 1, 1, 1, 1, 1, 1, 1]);
        assert_eq!(king_bucket(1, 63), 0);
        // Every (king, theirs, piece, square) of a 4-bucket net lands in range.
        let max = (0..64)
            .flat_map(|k| (0..64).map(move |s| kb4.feature(k, 1, 5, s)))
            .max();
        assert_eq!(max, Some(3071));
    }

    /// v3 headers: written by `for_arch`, read back with their feature set, and malformed ones
    /// are rejected.
    #[test]
    fn v3_headers_round_trip_and_bad_ones_are_rejected() {
        for kb in [1u8, 2, 4] {
            let bytes = random_v3_bytes(kb, 3);
            let (h, _) = NetHeader::parse(&bytes).unwrap();
            assert_eq!(
                (h.version, h.inputs, h.king_buckets),
                (3, 768 * u16::from(kb), kb)
            );
            assert_eq!(h.arch(), InputArch::Mirrored { king_buckets: kb });
            assert_eq!(bytes[19], kb);
            assert_eq!(
                Network::from_bytes(&bytes).unwrap().arch(),
                InputArch::Mirrored { king_buckets: kb }
            );
        }
        let good = random_v3_bytes(2, 3);
        // Three buckets is no supported count; inputs that do not match the count; reserved
        // bytes; a size for another count.
        assert_eq!(err(&patched(&good, 19, &[3])), NetError::BadParameters);
        assert_eq!(err(&patched(&good, 19, &[0])), NetError::BadParameters);
        assert_eq!(err(&patched(&good, 6, &[0, 3])), NetError::BadParameters);
        assert_eq!(err(&patched(&good, 20, &[1])), NetError::BadParameters);
        assert_eq!(err(&patched(&good, 19, &[4])), NetError::BadParameters);
        let four = patched(&patched(&good, 19, &[4]), 6, &3072u16.to_le_bytes());
        assert_eq!(err(&four), NetError::BadSize);
        assert_eq!(
            NetHeader::for_arch(InputArch::Plain),
            NetHeader::current(),
            "plain nets are still written as v2"
        );
    }

    /// In a mirrored net the own king never stands on files e-h, so those rows cannot reach an
    /// accumulator and do not count towards the range check; in a plain net they do.
    #[test]
    fn v3_range_check_skips_unreachable_king_squares() {
        let base = random_v3_bytes(1, 9);
        // Own king on h8 (mirrored nets never use it), and on a8 (used), neuron 0.
        let at = |sq: usize| HEADER_SIZE + 2 * ((5 * 64 + sq) * HIDDEN);
        let big = i16::MAX.to_le_bytes();
        Network::from_bytes(&patched(&base, at(63), &big)).unwrap();
        assert!(
            matches!(
                err(&patched(&base, at(56), &big)),
                NetError::AccumulatorRange { neuron: 0, .. }
            ),
            "a8 is reachable"
        );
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
        let fixed = 2 * (INPUTS * V1_HIDDEN + V1_HIDDEN);
        let (feat, rest) = LEGACY.split_at(fixed);
        let (ow, ob) = rest.split_at(2 * 2 * V1_HIDDEN);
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
        let header = NetHeader {
            hidden: V1_HIDDEN as u16,
            ..NetHeader::current()
        };
        let mut v = header.to_bytes().to_vec();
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
    const V2_OW: usize = HEADER_SIZE + 2 * (INPUTS * V1_HIDDEN + V1_HIDDEN);
    /// ... and in the legacy file.
    const V1_OW: usize = 2 * (INPUTS * V1_HIDDEN + V1_HIDDEN);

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

    /// Whatever net ships (v1, v2 or v3) parses, matches this build and has valid output rows.
    #[test]
    #[cfg_attr(
        any(
            feature = "hidden-512",
            feature = "hidden-640",
            feature = "hidden-1024"
        ),
        ignore = "needs the shipped 768-wide net"
    )]
    fn shipped_net_loads_and_every_row_is_valid() {
        let (header, payload) = NetHeader::parse(NET_BYTES).unwrap();
        assert_eq!(usize::from(header.hidden), HIDDEN);
        if header.version == VERSION {
            assert_eq!(header, NetHeader::current());
            assert_eq!(NET_BYTES.len(), HEADER_SIZE + payload.len());
        } else if header.version == VERSION_MIRRORED {
            // A shipped v3 net (net 10): the header carries the input layout, 8 output buckets.
            assert_eq!(usize::from(header.buckets), 8);
        } else if header.version == VERSION_DENSE {
            // A shipped v4 net (net 14h): the same layout with the dense head, 8 output buckets.
            assert!(header.has_head());
            assert_eq!(usize::from(header.buckets), 8);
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
        assert_eq!(err(&patched(&good, 4, &[5, 0])), NetError::BadVersion(5));
        // A v2 header with a king bucket count, or a v3 header with 768 inputs and none.
        assert_eq!(err(&patched(&good, 19, &[1])), NetError::BadParameters);
        assert_eq!(err(&patched(&good, 4, &[3, 0])), NetError::BadParameters);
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
        let too_wide = HIDDEN as u16 + 128;
        let mut wide = NetHeader {
            hidden: too_wide,
            ..NetHeader::current()
        };
        let mut bytes = wide.to_bytes().to_vec();
        bytes.resize(HEADER_SIZE + 2 * wide.payload_words() as usize, 0);
        assert_eq!(err(&bytes), NetError::HiddenTooLarge(usize::from(too_wide)));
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
            // The last weight of the bucket-0 row and of the V1_HIDDEN-th ("them") half.
            for k in [0, V1_HIDDEN, 2 * V1_HIDDEN - 1] {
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
        let at = V2_OW + 2 * (2 * V1_HIDDEN) * 5 + 2 * 17;
        assert_eq!(
            err(&patched(&v2, at, &(-200i16).to_le_bytes())),
            NetError::OutputWeightRange(-200)
        );
    }

    /// A half-row whose worst-case dot product (every neuron at QA) passes i32 is rejected, one
    /// that reaches the limit loads: the kernels sum in i32 and must never wrap, at any `HIDDEN`.
    #[test]
    fn output_rows_that_could_overflow_the_dot_product_are_rejected() {
        let limit = i64::from(i32::MAX) / (i64::from(QA) * i64::from(QA));
        let rows = |fill: &dyn Fn(usize, usize) -> i16| -> Vec<u8> {
            let mut v = NetHeader::current().to_bytes().to_vec();
            v.extend(std::iter::repeat_n(0u8, 2 * (INPUTS * HIDDEN + HIDDEN)));
            for bucket in 0..BUCKETS {
                for k in 0..2 * HIDDEN {
                    v.extend(fill(bucket, k).to_le_bytes());
                }
            }
            v.extend(std::iter::repeat_n(0u8, 2 * BUCKETS));
            v
        };
        // Weights summing in magnitude to exactly `limit` in half 0 of bucket 3: loads.
        let spread = |total: i64| {
            move |bucket: usize, k: usize| -> i16 {
                if bucket != 3 || k >= HIDDEN {
                    return 0;
                }
                let (each, extra) = (total / HIDDEN as i64, total % HIDDEN as i64);
                let w = each + i64::from((k as i64) < extra);
                w.min(i64::from(MAX_OUTPUT_WEIGHT)) as i16
            }
        };
        // 127 * HIDDEN is the most a half can reach; above the limit only when HIDDEN is wide enough.
        let reachable = i64::from(MAX_OUTPUT_WEIGHT) * HIDDEN as i64;
        if reachable > limit {
            Network::from_bytes(&rows(&spread(limit))).unwrap();
            assert_eq!(
                err(&rows(&spread(limit + 1))),
                NetError::OutputRowRange {
                    bucket: 3,
                    half: 0,
                    bound: (limit + 1) * i64::from(QA) * i64::from(QA)
                }
            );
        } else {
            // At 256 neurons no row can pass the limit: the weight bound is enough.
            Network::from_bytes(&rows(&spread(reachable))).unwrap();
        }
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
        let mut v = vec![0u8; 2 * INPUTS * V1_HIDDEN];
        v.extend((0..V1_HIDDEN).flat_map(|_| (QA as i16).to_le_bytes()));
        v.extend((0..2 * V1_HIDDEN).flat_map(|_| w.to_le_bytes()));
        v.extend_from_slice(&ob.to_le_bytes());
        Network::from_bytes(&v).unwrap()
    }

    /// The output layer in wide integers, written from the definition: the sum over both
    /// halves of `QA * QA * w` per active neuron, then the same two truncating divisions.
    fn wide_output(w: i128, ob: i128) -> i128 {
        let (qa, qb, scale) = (i128::from(QA), i128::from(QB), i128::from(SCALE));
        let sum = 2 * V1_HIDDEN as i128 * qa * qa * w;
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

    /// A v1 net with zero feature weights except `weights` (`[feature][neuron] = w`), feature
    /// bias `bias` on neuron 0 and zero elsewhere.
    fn accumulator_net(bias: i16, weights: &[(usize, usize, i16)]) -> Vec<u8> {
        let mut v = vec![0u8; 2 * (INPUTS * V1_HIDDEN + V1_HIDDEN + 2 * V1_HIDDEN + 1)];
        for &(feature, neuron, w) in weights {
            let at = 2 * (feature * V1_HIDDEN + neuron);
            v[at..at + 2].copy_from_slice(&w.to_le_bytes());
        }
        let at = 2 * INPUTS * V1_HIDDEN;
        v[at..at + 2].copy_from_slice(&bias.to_le_bytes());
        v
    }

    /// A net whose accumulators could wrap i16 is rejected on load, naming the neuron; one that
    /// reaches exactly the i16 limits loads.
    #[test]
    fn accumulator_overflow_is_rejected() {
        // Own king on e1 (feature 5 * 64 + 4) is the only weight: the neuron's top is bias + w.
        let king = 5 * 64 + 4;
        Network::from_bytes(&accumulator_net(i16::MAX - 1, &[(king, 0, 1)])).unwrap();
        assert_eq!(
            err(&accumulator_net(i16::MAX, &[(king, 0, 1)])),
            NetError::AccumulatorRange {
                neuron: 0,
                sum: 32768
            }
        );
        // The bottom end: the negative sum of the king alone reaches -32768 and still fits.
        Network::from_bytes(&accumulator_net(i16::MIN + 1, &[(king, 0, -1)])).unwrap();
        assert_eq!(
            err(&accumulator_net(i16::MIN, &[(king, 0, -1)])),
            NetError::AccumulatorRange {
                neuron: 0,
                sum: -32769
            }
        );
        // Many small weights add up: each side's 15 non-king pieces could all carry +2000 on
        // neuron 5, 60,000 in all, though no single weight is out of the ordinary.
        let mut weights = Vec::new();
        for base in [0, 384] {
            for pt in 0..5 {
                for sq in 0..64 {
                    weights.push((base + pt * 64 + sq, 5, 2000));
                }
            }
        }
        let e = err(&accumulator_net(0, &weights));
        assert!(
            matches!(e, NetError::AccumulatorRange { neuron: 5, sum } if sum > 32767),
            "{e:?}"
        );
        assert!(e.to_string().contains("hidden neuron 5"), "{e}");
        // Nets that were trained load: the legacy net and the embedded net.
        Network::from_bytes(LEGACY).unwrap();
        if SHIPPED_NET_FITS {
            Network::from_bytes(NET_BYTES).unwrap();
        }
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

    /// A v4 net (dense head) with `king_buckets` king buckets and random weights from `seed`:
    /// the feature transformer as in [`random_v3_bytes`], head weights anywhere in i8 and biases
    /// that put the clipped ReLUs on both sides of their range.
    fn random_v4_bytes(king_buckets: u8, seed: u64) -> Vec<u8> {
        let header = NetHeader::dense(king_buckets);
        let mut rng = Rng(seed | 1);
        let mut v = header.to_bytes().to_vec();
        let i32s = |v: &mut Vec<u8>, rng: &mut Rng, n: usize, r: i32| {
            for _ in 0..n {
                let x = rng.below(2 * r as usize + 1) as i32 - r;
                v.extend_from_slice(&x.to_le_bytes());
            }
        };
        for _ in 0..usize::from(header.inputs) * HIDDEN {
            v.extend_from_slice(&(rng.below(81) as i16 - 40).to_le_bytes());
        }
        for _ in 0..HIDDEN {
            v.extend_from_slice(&(rng.below(301) as i16).to_le_bytes());
        }
        for _ in 0..BUCKETS {
            // Small L1 weights, so the sums do not all saturate the clipped ReLU.
            v.extend((0..L1 * HIDDEN).map(|_| (rng.below(13) as i8 - 6) as u8));
            i32s(&mut v, &mut rng, L1, 20_000);
            v.extend((0..L2 * L1).map(|_| rng.next() as u8));
            i32s(&mut v, &mut rng, L2, 200_000);
            v.extend((0..L2).map(|_| rng.next() as u8));
            i32s(&mut v, &mut rng, 1, 50_000);
        }
        assert_eq!(v.len() as u64, HEADER_SIZE as u64 + header.payload_bytes());
        v
    }

    /// The dense head of bucket `b` from the accumulators, straight from the documented
    /// arithmetic in i64: the reference the kernels are checked against.
    fn reference_head(net: &Network, acc: &Accumulator, stm: Color, b: usize) -> i32 {
        let head = net.head.as_ref().unwrap();
        let half = HIDDEN / 2;
        let mut x = Vec::with_capacity(HIDDEN);
        for side in [stm, stm.opposite()] {
            let a = &acc.v[side as usize];
            for i in 0..half {
                let p = i64::from(a[i]).clamp(0, 255) * i64::from(a[i + half]).clamp(0, 255);
                x.push((p + 256) / 512);
            }
        }
        let layer = |input: &[i64], w: &[i8], bias: i32| {
            i64::from(bias)
                + input
                    .iter()
                    .zip(w)
                    .map(|(x, &w)| x * i64::from(w))
                    .sum::<i64>()
        };
        let act = |z: i64| (z + 32).div_euclid(64).clamp(0, 127);
        let h1: Vec<i64> = (0..L1)
            .map(|j| act(layer(&x, &head.l1_weights[b][j], head.l1_bias[b][j])))
            .collect();
        let h2: Vec<i64> = (0..L2)
            .map(|j| act(layer(&h1, &head.l2_weights[b][j], head.l2_bias[b][j])))
            .collect();
        let out = layer(&h2, &head.out_weights[b], head.out_bias[b]);
        (out * 400 / (127 * 64)) as i32
    }

    /// The v4 header: version 4, the head sizes in bytes 20-23, the v3 inputs; files with
    /// other head sizes, non-zero reserved bytes, another size or another hidden width are
    /// rejected.
    #[test]
    fn v4_headers_round_trip_and_bad_ones_are_rejected() {
        for kb in [1u8, 2, 4] {
            let bytes = random_v4_bytes(kb, 3);
            let (h, _) = NetHeader::parse(&bytes).unwrap();
            assert_eq!(h, NetHeader::dense(kb));
            assert_eq!((h.version, h.has_head()), (VERSION_DENSE, true));
            assert_eq!(h.arch(), InputArch::Mirrored { king_buckets: kb });
            assert_eq!(&bytes[20..24], &[L1 as u8, 0, L2 as u8, 0]);
            let net = Network::from_bytes(&bytes).unwrap();
            assert!(net.has_head());
            assert_eq!(net.arch(), InputArch::Mirrored { king_buckets: kb });
        }
        // The embedded net has a head exactly when the shipped file is a v4 net.
        if SHIPPED_NET_FITS {
            assert_eq!(
                Network::embedded().has_head(),
                NetHeader::parse(NET_BYTES).unwrap().0.version == VERSION_DENSE
            );
        }
        assert!(!NetHeader::for_arch(InputArch::Mirrored { king_buckets: 1 }).has_head());
        let good = random_v4_bytes(1, 3);
        assert_eq!(err(&patched(&good, 20, &[8])), NetError::BadParameters);
        assert_eq!(err(&patched(&good, 22, &[16])), NetError::BadParameters);
        assert_eq!(err(&patched(&good, 24, &[1])), NetError::BadParameters);
        assert_eq!(err(&patched(&good, 19, &[0])), NetError::BadParameters);
        assert_eq!(err(&good[..good.len() - 1]), NetError::BadSize);
        // The last 4 bytes are the last bucket's output bias.
        let at = good.len() - 4;
        let big = MAX_HEAD_BIAS + 1;
        assert_eq!(
            err(&patched(&good, at, &big.to_le_bytes())),
            NetError::HeadBiasRange(big)
        );
        let edge = patched(&good, at, &(-MAX_HEAD_BIAS).to_le_bytes());
        Network::from_bytes(&edge).unwrap();
        let mut long = good.clone();
        long.push(0);
        assert_eq!(err(&long), NetError::BadSize);
        // A narrower dense-head net of the right size for its header is still refused.
        let narrow = NetHeader {
            hidden: (HIDDEN - 64) as u16,
            ..NetHeader::dense(1)
        };
        let mut bytes = narrow.to_bytes().to_vec();
        bytes.resize(HEADER_SIZE + narrow.payload_bytes() as usize, 0);
        assert_eq!(err(&bytes), NetError::HeadHidden(HIDDEN - 64));
    }

    /// The pairwise products and the first head layer give the portable kernels' results on
    /// random inputs, on accumulators far outside [0, QA] and at the extremes of u8 and i8.
    #[test]
    fn dense_head_kernels_match_scalar() {
        let mut rng = Rng(0x5eed);
        for round in 0..200 {
            let (us, them) = (rng.row(), rng.row());
            let mut x = MaybeUninit::uninit();
            let x = simd::pairwise(Simd::Scalar, &us, &them, &mut x);
            assert!(x.0.iter().all(|&v| i32::from(v) <= Q_ACT));
            let mut w = [[0i8; HIDDEN]; L1];
            for (j, row) in w.iter_mut().enumerate() {
                for v in row.iter_mut() {
                    *v = match round % 3 {
                        0 => rng.next() as i8,
                        1 => -128,
                        _ => {
                            if j % 2 == 0 {
                                127
                            } else {
                                -128
                            }
                        }
                    };
                }
            }
            if round % 3 != 0 {
                x.0 = [Q_ACT as u8; HIDDEN];
            }
            let bias: [i32; L1] = std::array::from_fn(|_| rng.next() as i32 >> 8);
            let plain: [i32; L1] = std::array::from_fn(|j| {
                let sum = |(&x, &w): (&u8, &i8)| i32::from(x) * i32::from(w);
                bias[j] + x.0.iter().zip(&w[j]).map(sum).sum::<i32>()
            });
            let mut w1 = [[0; simd::CHUNK * L1]; simd::CHUNKS];
            simd::l1_chunks(&w, &mut w1);
            for simd in kernels() {
                let mut y = MaybeUninit::uninit();
                let y = simd::pairwise(simd, &us, &them, &mut y);
                if round % 3 == 0 {
                    assert!(x.0 == y.0, "{simd:?}: pairwise products differ");
                }
                assert_eq!(simd::l1(simd, x, &w1, &bias), plain, "{simd:?}: L1 differs");
                let h: [u8; L1] = std::array::from_fn(|i| x.0[i * 7 % HIDDEN]);
                let w2: [[i8; L1]; L2] =
                    std::array::from_fn(|j| w[j % L1][..L1].try_into().unwrap());
                let b2: [i32; L2] = std::array::from_fn(|j| bias[j % L1]);
                let pairs = simd::l2_pairs(&w2);
                let plain: [i32; L2] = std::array::from_fn(|j| {
                    b2[j]
                        + (0..L1)
                            .map(|i| i32::from(h[i]) * i32::from(w2[j][i]))
                            .sum::<i32>()
                });
                assert_eq!(
                    simd::l2(simd, &h, &pairs, &b2),
                    plain,
                    "{simd:?}: L2 differs"
                );
            }
        }
    }

    /// Loading a dense-head net reorders its hidden neurons: every accumulator is the file's,
    /// permuted, and every evaluation the same.
    #[test]
    fn sorting_the_neurons_keeps_every_evaluation() {
        let mut nets = vec![random_v4_bytes(1, 11), random_v4_bytes(4, 12)];
        if SHIPPED_NET_FITS {
            nets.push(NET_BYTES.to_vec());
        }
        for bytes in nets {
            let file = Network::in_file_order(&bytes).unwrap();
            let sorted = Network::from_bytes(&bytes).unwrap();
            assert_ne!(file.feature_bias, sorted.feature_bias, "nothing moved");
            for fen in ORDER_FENS.iter().chain(&INCREMENTAL_FENS) {
                let mut board = Board::from_fen(fen).unwrap();
                for mv in board.generate_legal_moves() {
                    let undo = board.do_move(mv);
                    assert_eq!(
                        sorted.evaluate(&board),
                        file.evaluate(&board),
                        "{fen} {mv:?}"
                    );
                    board.undo_move(mv, undo);
                }
                let sums = |net: &Network| {
                    let mut v = net.refresh(&board).v;
                    v.iter_mut().for_each(|side| side.sort_unstable());
                    v
                };
                assert_eq!(sums(&sorted), sums(&file), "{fen}");
            }
        }
    }

    /// A v4 net evaluates every position as the i64 reference of the documented arithmetic
    /// does, with every kernel set; its incremental evaluation (the search's path) agrees with
    /// a refresh through king moves, castling, captures and take-backs.
    #[test]
    fn v4_evaluation_matches_the_reference_and_is_incremental() {
        let fens: Vec<&str> = INCREMENTAL_FENS
            .iter()
            .chain(&KING_WALK_FENS)
            .copied()
            .collect();
        for kb in [1u8, 4] {
            let net = leaked(&random_v4_bytes(kb, 0xabc + u64::from(kb)));
            let mut distinct = std::collections::HashSet::new();
            for fen in &fens {
                let board = Board::from_fen(fen).unwrap();
                let acc = net.refresh(&board);
                let want = reference_head(net, &acc, board.side_to_move(), board_bucket(&board));
                for simd in kernels() {
                    assert_eq!(
                        with_simd(net, simd).evaluate(&board),
                        want,
                        "{simd:?} {fen}"
                    );
                }
                distinct.insert(want);
            }
            assert!(
                distinct.len() > 3,
                "the random head is too flat to test: {distinct:?}"
            );
            check_incremental(net, &fens, 4);
        }
    }

    /// Swapping the colours and flipping the board, or mirroring the files, gives the same
    /// evaluation with a dense head too.
    #[test]
    fn v4_evaluation_is_colour_and_mirror_symmetric() {
        let net = leaked(&random_v4_bytes(2, 5));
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
            assert_eq!(ea, net.evaluate(&Board::from_fen(b).unwrap()), "{a} vs {b}");
            let m = mirror_files(a);
            assert_eq!(
                ea,
                net.evaluate(&Board::from_fen(&m).unwrap()),
                "{a} vs {m}"
            );
        }
    }

    /// A file in the temp directory, removed when dropped.
    struct TempFile(std::path::PathBuf);

    impl TempFile {
        fn new(name: &str, bytes: &[u8]) -> Self {
            let path = std::env::temp_dir().join(format!(
                "lemonate-netfile-{name}-{}.nnue",
                std::process::id()
            ));
            std::fs::write(&path, bytes).unwrap();
            TempFile(path)
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[test]
    #[cfg_attr(
        any(
            feature = "hidden-512",
            feature = "hidden-640",
            feature = "hidden-1024"
        ),
        ignore = "needs the shipped 768-wide net"
    )]
    fn a_net_file_loads_to_the_same_net_as_its_bytes() {
        let file = TempFile::new("same", NET_BYTES);
        let net = Network::from_file(&file.0).unwrap();
        for fen in [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/5k2/8/3Pp3/8/8/2K5/8 w - - 0 1",
        ] {
            let board = Board::from_fen(fen).unwrap();
            assert_eq!(
                net.evaluate(&board),
                Network::embedded().evaluate(&board),
                "{fen}"
            );
        }
    }

    #[test]
    fn a_missing_net_file_is_an_io_error() {
        let path = std::env::temp_dir().join("lemonate-netfile-no-such-file.nnue");
        match Network::from_file(&path) {
            Err(LoadError::Io(e)) => assert_eq!(e.kind(), std::io::ErrorKind::NotFound),
            other => panic!("expected a not-found error, got {:?}", other.map(|_| ())),
        }
    }

    #[test]
    fn a_directory_is_not_a_net_file() {
        match Network::from_file(std::env::temp_dir()) {
            Err(LoadError::NotAFile) => {}
            other => panic!("expected NotAFile, got {:?}", other.map(|_| ())),
        }
    }

    #[test]
    fn a_file_over_the_limit_is_refused_before_it_is_read() {
        let file = TempFile::new("huge", b"");
        // A sparse file: the size is claimed, no bytes are written.
        std::fs::File::options()
            .write(true)
            .open(&file.0)
            .unwrap()
            .set_len(MAX_NET_FILE_BYTES + 1)
            .unwrap();
        match Network::from_file(&file.0) {
            Err(LoadError::TooLarge(len)) => assert_eq!(len, MAX_NET_FILE_BYTES + 1),
            other => panic!("expected TooLarge, got {:?}", other.map(|_| ())),
        }
    }

    #[test]
    fn a_bad_net_file_reports_the_net_error() {
        let cases: [(&str, Vec<u8>, NetError); 3] = [
            ("empty", Vec::new(), NetError::UnknownFormat),
            (
                "text",
                b"this is not a net".to_vec(),
                NetError::UnknownFormat,
            ),
            (
                "truncated",
                NET_BYTES[..NET_BYTES.len() - 1].to_vec(),
                NetError::BadSize,
            ),
        ];
        for (name, bytes, want) in cases {
            let file = TempFile::new(name, &bytes);
            match Network::from_file(&file.0) {
                Err(LoadError::Net(got)) => assert_eq!(got, want, "{name}"),
                other => panic!("{name}: expected {want:?}, got {:?}", other.map(|_| ())),
            }
        }
    }

    /// `use_net_file` that fails changes nothing: the net in use stays in use. (No test here loads
    /// a net successfully: that would change the net every other test in this process uses. The
    /// `EvalFile` tests in `tests/uci.rs` do it in a process of their own.)
    #[test]
    #[cfg_attr(
        any(
            feature = "hidden-512",
            feature = "hidden-640",
            feature = "hidden-1024"
        ),
        ignore = "needs the shipped 768-wide net"
    )]
    fn a_failed_net_load_keeps_the_active_net() {
        let before = Network::active();
        let file = TempFile::new("keep", b"not a net");
        match use_net_file(&file.0) {
            Err(LoadError::Net(NetError::UnknownFormat)) => {}
            other => panic!("expected UnknownFormat, got {:?}", other.map(|_| ())),
        }
        assert!(std::ptr::eq(Network::active(), before));
        assert!(std::ptr::eq(Network::active(), Network::embedded()));
    }
}
