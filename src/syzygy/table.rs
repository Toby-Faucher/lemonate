//! Syzygy file format: header parsing, position indexing and block decompression.
//!
//! A port of the table code in Fathom's `tbprobe.c` (Ronald de Man's probing code as kept by
//! basil00 and Jon Dart; MIT, see `src/syzygy/LICENSE-Fathom`), reduced to WDL and DTZ tables
//! and rewritten on byte offsets into the mapped file instead of raw pointers.

use super::mmap::Mapped;
use super::tables::{DIAG, FLAP, FLIP_DIAG, KK_IDX, LOWER, OFF_DIAG, PAWN_TWIST, TRIANGLE};

/// Most pieces a table can hold (the format's limit, not the files we load).
pub(super) const MAX_PIECES: usize = 7;

const WDL_MAGIC: u32 = 0x5d23_e871;
const DTZ_MAGIC: u32 = 0xa50c_66d7;

const WDL_TO_MAP: [usize; 5] = [1, 3, 0, 2, 0];
const PA_FLAGS: [u8; 5] = [8, 0, 0, 0, 4];
const FILE_TO_FILE: [u8; 8] = [0, 1, 2, 3, 3, 2, 1, 0];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Kind {
    Wdl,
    Dtz,
}

/// Binomials and pawn index tables, built once (`init_indices` in Fathom).
pub(super) struct Indices {
    /// `binomial[k][n]` = n choose k.
    binomial: [[usize; 64]; MAX_PIECES],
    pawn_idx: [[usize; 24]; 6],
    pawn_factor_file: [[usize; 4]; 6],
}

impl Indices {
    pub(super) fn new() -> Box<Self> {
        let mut ix = Box::new(Self {
            binomial: [[0; 64]; MAX_PIECES],
            pawn_idx: [[0; 24]; 6],
            pawn_factor_file: [[0; 4]; 6],
        });
        for i in 0..MAX_PIECES {
            for j in 0..64usize {
                let (mut f, mut l) = (1usize, 1usize);
                for k in 0..i {
                    f = f.wrapping_mul(j.wrapping_sub(k));
                    l *= k + 1;
                }
                ix.binomial[i][j] = f / l;
            }
        }
        for i in 0..6 {
            let mut s = 0;
            for j in 0..24 {
                ix.pawn_idx[i][j] = s;
                s += ix.binomial[i][PAWN_TWIST[0][(1 + (j % 6)) * 8 + (j / 6)] as usize];
                if (j + 1) % 6 == 0 {
                    ix.pawn_factor_file[i][j / 6] = s;
                    s = 0;
                }
            }
        }
        ix
    }
}

/// Material layout of a table, from its file name.
#[derive(Clone, Copy, Debug)]
pub(super) struct Layout {
    pub num: usize,
    pub has_pawns: bool,
    /// Piece tables: exactly two unique pieces (the kings), so the kings are encoded together.
    pub kk_enc: bool,
    /// Pawn tables: pawns of the leading colour, then of the other colour.
    pub pawns: [u8; 2],
}

#[inline]
fn u16le(d: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([d[at], d[at + 1]])
}

#[inline]
fn u32le(d: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([d[at], d[at + 1], d[at + 2], d[at + 3]])
}

#[inline]
fn u32be(d: &[u8], at: usize) -> u32 {
    u32::from_be_bytes([d[at], d[at + 1], d[at + 2], d[at + 3]])
}

#[inline]
fn u64be(d: &[u8], at: usize) -> u64 {
    let mut b = [0u8; 8];
    b.copy_from_slice(&d[at..at + 8]);
    u64::from_be_bytes(b)
}

/// One compressed sub-table: a canonical Huffman code over symbols that expand to value runs.
struct PairsData {
    /// A table whose every entry has one value: no blocks at all.
    constant: Option<[u8; 2]>,
    index_table: usize,
    size_table: usize,
    data: usize,
    /// File offset of the code-length offset table (indexed by `len - min_len`).
    offset: usize,
    sym_pat: usize,
    sym_len: Vec<u8>,
    /// Left-aligned lowest code of each length, indexed by `len - min_len`.
    base: Vec<u64>,
    block_size: u8,
    idx_bits: u8,
    min_len: u8,
}

/// Sizes of a sub-table's index table, size table and data, in bytes.
type Sizes = [usize; 3];

impl PairsData {
    fn parse(d: &[u8], pos: &mut usize, tb_size: usize, kind: Kind) -> Option<(Self, u8, Sizes)> {
        let p = *pos;
        let flags = *d.get(p)?;
        if flags & 0x80 != 0 {
            let v = if kind == Kind::Wdl { *d.get(p + 1)? } else { 0 };
            *pos = p + 2;
            let pairs = Self {
                constant: Some([v, 0]),
                index_table: 0,
                size_table: 0,
                data: 0,
                offset: 0,
                sym_pat: 0,
                sym_len: Vec::new(),
                base: Vec::new(),
                block_size: 0,
                idx_bits: 0,
                min_len: 0,
            };
            return Some((pairs, flags, [0; 3]));
        }
        if p + 12 > d.len() {
            return None;
        }
        let block_size = d[p + 1];
        let idx_bits = d[p + 2];
        let real_num_blocks = u32le(d, p + 4) as usize;
        let num_blocks = real_num_blocks + d[p + 3] as usize;
        let max_len = d[p + 8];
        let min_len = d[p + 9];
        if max_len < min_len || min_len == 0 || max_len > 64 || idx_bits == 0 || idx_bits > 63 {
            return None;
        }
        let h = (max_len - min_len) as usize + 1;
        if p + 12 + 2 * h > d.len() {
            return None;
        }
        let num_syms = u16le(d, p + 10 + 2 * h) as usize;
        let offset = p + 10;
        let sym_pat = p + 12 + 2 * h;
        *pos = sym_pat + 3 * num_syms + (num_syms & 1);
        if *pos > d.len() {
            return None;
        }

        let num_indices = (tb_size + (1usize << idx_bits) - 1) >> idx_bits;
        let sizes = [
            6 * num_indices,
            2 * num_blocks,
            real_num_blocks << block_size,
        ];

        // Symbol lengths: a symbol is a leaf (length 0) or a pair of two earlier symbols.
        let mut sym_len = vec![0u8; num_syms];
        let mut state = vec![0u8; num_syms];
        for s in 0..num_syms {
            if state[s] == 0 {
                calc_sym_len(d, sym_pat, s, &mut sym_len, &mut state)?;
            }
        }

        let mut base = vec![0u64; h];
        for i in (0..h - 1).rev() {
            base[i] = base[i + 1]
                .wrapping_add(u16le(d, offset + 2 * i) as u64)
                .wrapping_sub(u16le(d, offset + 2 * (i + 1)) as u64)
                / 2;
        }
        for (i, b) in base.iter_mut().enumerate() {
            *b = b.checked_shl(64 - (min_len as u32 + i as u32)).unwrap_or(0);
        }

        let pairs = Self {
            constant: None,
            index_table: 0,
            size_table: 0,
            data: 0,
            offset,
            sym_pat,
            sym_len,
            base,
            block_size,
            idx_bits,
            min_len,
        };
        Some((pairs, flags, sizes))
    }

    /// The two value bytes stored at `idx` (`decompress_pairs`).
    fn decompress(&self, d: &[u8], idx: usize) -> [u8; 2] {
        if let Some(c) = self.constant {
            return c;
        }
        let main_idx = idx >> self.idx_bits;
        let mut lit_idx =
            (idx & ((1usize << self.idx_bits) - 1)) as i64 - (1i64 << (self.idx_bits - 1));
        let entry = self.index_table + 6 * main_idx;
        let mut block = u32le(d, entry) as usize;
        lit_idx += u16le(d, entry + 4) as i64;

        let block_len = |b: usize| u16le(d, self.size_table + 2 * b) as i64;
        if lit_idx < 0 {
            while lit_idx < 0 {
                block -= 1;
                lit_idx += block_len(block) + 1;
            }
        } else {
            while lit_idx > block_len(block) {
                lit_idx -= block_len(block) + 1;
                block += 1;
            }
        }

        let mut ptr = self.data + (block << self.block_size);
        let m = self.min_len as usize;
        let mut code = u64be(d, ptr);
        ptr += 8;
        let mut bit_cnt = 0u32;
        let mut sym;
        loop {
            let mut l = m;
            while code < self.base[l - m] {
                l += 1;
            }
            sym = u16le(d, self.offset + 2 * (l - m)) as usize
                + ((code - self.base[l - m]) >> (64 - l)) as usize;
            let len = self.sym_len[sym] as i64 + 1;
            if lit_idx < len {
                break;
            }
            lit_idx -= len;
            code <<= l;
            bit_cnt += l as u32;
            if bit_cnt >= 32 {
                bit_cnt -= 32;
                code |= (u32be(d, ptr) as u64) << bit_cnt;
                ptr += 4;
            }
        }

        while self.sym_len[sym] != 0 {
            let w = self.sym_pat + 3 * sym;
            let s1 = (((d[w + 1] & 0xf) as usize) << 8) | d[w] as usize;
            let len = self.sym_len[s1] as i64 + 1;
            if lit_idx < len {
                sym = s1;
            } else {
                lit_idx -= len;
                sym = ((d[w + 2] as usize) << 4) | (d[w + 1] >> 4) as usize;
            }
        }
        let w = self.sym_pat + 3 * sym;
        [d[w], d[w + 1]]
    }
}

fn calc_sym_len(
    d: &[u8],
    sym_pat: usize,
    s: usize,
    sym_len: &mut [u8],
    state: &mut [u8],
) -> Option<()> {
    // `state`: 0 not seen, 1 in progress (seeing it again means a corrupt, cyclic file), 2 done.
    state[s] = 1;
    let w = sym_pat + 3 * s;
    let s2 = ((d[w + 2] as usize) << 4) | (d[w + 1] >> 4) as usize;
    if s2 == 0x0fff {
        sym_len[s] = 0;
    } else {
        let s1 = (((d[w + 1] & 0xf) as usize) << 8) | d[w] as usize;
        for c in [s1, s2] {
            match state.get(c)? {
                0 => calc_sym_len(d, sym_pat, c, sym_len, state)?,
                1 => return None,
                _ => {}
            }
        }
        sym_len[s] = sym_len[s1].wrapping_add(sym_len[s2]).wrapping_add(1);
    }
    state[s] = 2;
    Some(())
}

/// How one sub-table orders and indexes the pieces (`EncInfo`).
struct EncInfo {
    pairs: PairsData,
    factor: [usize; MAX_PIECES],
    /// Piece codes in index order: 1..=6 white pawn..king, 9..=14 black.
    pieces: [u8; MAX_PIECES],
    norm: [u8; MAX_PIECES],
}

fn subfactor(k: usize, n: usize) -> usize {
    let (mut f, mut l) = (n, 1usize);
    for i in 1..k {
        f *= n - i;
        l *= i + 1;
    }
    f / l
}

impl EncInfo {
    /// `init_enc_info`: read the piece order at `tb` and compute the index factors. Returns
    /// the encoding and the number of positions it indexes.
    fn parse(ix: &Indices, lay: &Layout, tb: &[u8], shift: u32, t: usize) -> Option<(Self, usize)> {
        let more_pawns = lay.has_pawns && lay.pawns[1] > 0;
        let mp = more_pawns as usize;
        let mut pieces = [0u8; MAX_PIECES];
        let mut norm = [0u8; MAX_PIECES];
        let mut factor = [0usize; MAX_PIECES];
        for (i, piece) in pieces.iter_mut().enumerate().take(lay.num) {
            *piece = (*tb.get(i + 1 + mp)? >> shift) & 0x0f;
        }
        let order = ((tb[0] >> shift) & 0x0f) as usize;
        let order2 = if more_pawns {
            ((tb[1] >> shift) & 0x0f) as usize
        } else {
            0x0f
        };

        let mut k = if lay.has_pawns {
            lay.pawns[0] as usize
        } else if lay.kk_enc {
            2
        } else {
            3
        };
        norm[0] = k as u8;
        if more_pawns {
            norm[k] = lay.pawns[1];
            k += norm[k] as usize;
        }
        let mut i = k;
        while i < lay.num {
            let mut j = i;
            while j < lay.num && pieces[j] == pieces[i] {
                norm[i] += 1;
                j += 1;
            }
            i += norm[i] as usize;
        }

        let mut n = 64 - k;
        let mut f = 1usize;
        let mut i = 0;
        while k < lay.num || i == order || i == order2 {
            if i == order {
                factor[0] = f;
                f *= if lay.has_pawns {
                    ix.pawn_factor_file[norm[0] as usize - 1][t]
                } else if lay.kk_enc {
                    462
                } else {
                    31332
                };
            } else if i == order2 {
                let p0 = norm[0] as usize;
                factor[p0] = f;
                f *= subfactor(norm[p0] as usize, 48 - p0);
            } else {
                factor[k] = f;
                let nk = norm[k] as usize;
                if nk == 0 {
                    return None;
                }
                f *= subfactor(nk, n);
                n -= nk;
                k += nk;
            }
            i += 1;
            if i > MAX_PIECES + 2 {
                return None;
            }
        }
        let pairs = PairsData {
            constant: Some([0, 0]),
            index_table: 0,
            size_table: 0,
            data: 0,
            offset: 0,
            sym_pat: 0,
            sym_len: Vec::new(),
            base: Vec::new(),
            block_size: 0,
            idx_bits: 0,
            min_len: 0,
        };
        Some((
            Self {
                pairs,
                factor,
                pieces,
                norm,
            },
            f,
        ))
    }

    /// `encode`: the index of the piece squares `p` (in `pieces` order) in this sub-table.
    fn encode(&self, ix: &Indices, lay: &Layout, p: &mut [usize; MAX_PIECES]) -> usize {
        let n = lay.num;
        if p[0] & 0x04 != 0 {
            for sq in p.iter_mut().take(n) {
                *sq ^= 0x07;
            }
        }
        let mut idx;
        let mut k;
        if !lay.has_pawns {
            if p[0] & 0x20 != 0 {
                for sq in p.iter_mut().take(n) {
                    *sq ^= 0x38;
                }
            }
            for i in 0..n {
                let od = OFF_DIAG[p[i]];
                if od != 0 {
                    if od > 0 && i < if lay.kk_enc { 2 } else { 3 } {
                        for sq in p.iter_mut().take(n) {
                            *sq = FLIP_DIAG[*sq] as usize;
                        }
                    }
                    break;
                }
            }
            if lay.kk_enc {
                idx = KK_IDX[TRIANGLE[p[0]] as usize][p[1]] as usize;
                k = 2;
            } else {
                let s1 = (p[1] > p[0]) as usize;
                let s2 = (p[2] > p[0]) as usize + (p[2] > p[1]) as usize;
                idx = if OFF_DIAG[p[0]] != 0 {
                    TRIANGLE[p[0]] as usize * 63 * 62 + (p[1] - s1) * 62 + (p[2] - s2)
                } else if OFF_DIAG[p[1]] != 0 {
                    6 * 63 * 62 + DIAG[p[0]] as usize * 28 * 62 + LOWER[p[1]] as usize * 62 + p[2]
                        - s2
                } else if OFF_DIAG[p[2]] != 0 {
                    6 * 63 * 62
                        + 4 * 28 * 62
                        + DIAG[p[0]] as usize * 7 * 28
                        + (DIAG[p[1]] as usize - s1) * 28
                        + LOWER[p[2]] as usize
                } else {
                    6 * 63 * 62
                        + 4 * 28 * 62
                        + 4 * 7 * 28
                        + DIAG[p[0]] as usize * 7 * 6
                        + (DIAG[p[1]] as usize - s1) * 6
                        + (DIAG[p[2]] as usize - s2)
                };
                k = 3;
            }
            idx *= self.factor[0];
        } else {
            let lead = lay.pawns[0] as usize;
            for i in 1..lead {
                for j in i + 1..lead {
                    if PAWN_TWIST[0][p[i]] < PAWN_TWIST[0][p[j]] {
                        p.swap(i, j);
                    }
                }
            }
            k = lead;
            idx = ix.pawn_idx[k - 1][FLAP[0][p[0]] as usize];
            for i in 1..k {
                idx += ix.binomial[k - i][PAWN_TWIST[0][p[i]] as usize];
            }
            idx *= self.factor[0];

            if lay.pawns[1] > 0 {
                let t = k + lay.pawns[1] as usize;
                p[k..t].sort_unstable();
                let mut s = 0;
                for i in k..t {
                    let sq = p[i];
                    let skips = p[..k].iter().filter(|&&q| sq > q).count();
                    s += ix.binomial[i - k + 1][sq - skips - 8];
                }
                idx += s * self.factor[k];
                k = t;
            }
        }

        while k < n {
            let t = k + self.norm[k] as usize;
            p[k..t].sort_unstable();
            let mut s = 0;
            for i in k..t {
                let sq = p[i];
                let skips = p[..k].iter().filter(|&&q| sq > q).count();
                s += ix.binomial[i - k + 1][sq - skips];
            }
            idx += s * self.factor[k];
            k = t;
        }
        idx
    }
}

/// One mapped `.rtbw` or `.rtbz` file.
pub(super) struct Table {
    map: Mapped,
    kind: Kind,
    /// WDL: `[t + num * side]` (`side` only for split tables); DTZ: `[t]`.
    ei: Vec<EncInfo>,
    num_tables: usize,
    split: bool,
    dtz_flags: [u8; 4],
    dtz_map: usize,
    dtz_map_idx: [[u16; 4]; 4],
}

/// Squares `0..64`, with the leading pawn moved to the front for pawn tables (`leading_pawn`).
fn leading_pawn(p: &mut [usize; MAX_PIECES], lead: usize) -> usize {
    for i in 1..lead {
        if FLAP[0][p[0]] > FLAP[0][p[i]] {
            p.swap(0, i);
        }
    }
    FILE_TO_FILE[p[0] & 7] as usize
}

/// How a position maps onto its table.
#[derive(Clone, Copy)]
pub(super) struct Side {
    /// Swap the colours: the table is stored with the other colour as the first side.
    pub flip: bool,
    /// Read the half for the second side to move.
    pub bside: bool,
    /// Both sides have the same material.
    pub symmetric: bool,
}

/// Result of a raw table lookup.
pub(super) enum Lookup {
    Value(i32),
    /// A DTZ table holds only the other side to move.
    OtherSide,
}

impl Table {
    /// `init_table`: map the file and parse every sub-table header.
    pub(super) fn open(
        path: &std::path::Path,
        kind: Kind,
        lay: &Layout,
        ix: &Indices,
    ) -> Option<Self> {
        let map = Mapped::open(path).ok()?;
        let d = map.bytes();
        // Complete files are 16 bytes (a checksum) past a multiple of 64.
        if d.len() < 64 || d.len() % 64 != 16 {
            return None;
        }
        let magic = if kind == Kind::Wdl {
            WDL_MAGIC
        } else {
            DTZ_MAGIC
        };
        if u32le(d, 0) != magic {
            return None;
        }
        let split = kind == Kind::Wdl && d[4] & 0x01 != 0;
        let num = if lay.has_pawns { 4 } else { 1 };
        let mut pos = 5;
        let mut tb_size = [[0usize; 2]; 4];
        let mut ei: Vec<Option<EncInfo>> = (0..2 * num).map(|_| None).collect();
        for t in 0..num {
            let (e, s) = EncInfo::parse(ix, lay, d.get(pos..)?, 0, t)?;
            ei[t] = Some(e);
            tb_size[t][0] = s;
            if split {
                let (e, s) = EncInfo::parse(ix, lay, d.get(pos..)?, 4, t)?;
                ei[num + t] = Some(e);
                tb_size[t][1] = s;
            }
            pos += lay.num + 1 + (lay.has_pawns && lay.pawns[1] > 0) as usize;
        }
        pos += pos & 1;

        let mut sizes = [[[0usize; 3]; 2]; 4];
        let mut dtz_flags = [0u8; 4];
        for t in 0..num {
            let (pairs, flags, s) = PairsData::parse(d, &mut pos, tb_size[t][0], kind)?;
            ei[t].as_mut()?.pairs = pairs;
            sizes[t][0] = s;
            if kind == Kind::Dtz {
                dtz_flags[t] = flags;
            }
            if split {
                let (pairs, _, s) = PairsData::parse(d, &mut pos, tb_size[t][1], kind)?;
                ei[num + t].as_mut()?.pairs = pairs;
                sizes[t][1] = s;
            }
        }

        let mut dtz_map = 0;
        let mut dtz_map_idx = [[0u16; 4]; 4];
        if kind == Kind::Dtz {
            dtz_map = pos;
            for t in 0..num {
                if dtz_flags[t] & 2 == 0 {
                    continue;
                }
                if dtz_flags[t] & 16 == 0 {
                    for slot in &mut dtz_map_idx[t] {
                        *slot = u16::try_from(pos + 1 - dtz_map).ok()?;
                        pos += 1 + *d.get(pos)? as usize;
                    }
                } else {
                    pos += pos & 1;
                    for slot in &mut dtz_map_idx[t] {
                        *slot = u16::try_from((pos - dtz_map) / 2 + 1).ok()?;
                        pos += 2 + 2 * u16le(d, pos) as usize;
                    }
                }
            }
            pos += pos & 1;
        }

        let parts = if split { 2 } else { 1 };
        for t in 0..num {
            for part in 0..parts {
                ei[t + part * num].as_mut()?.pairs.index_table = pos;
                pos += sizes[t][part][0];
            }
        }
        for t in 0..num {
            for part in 0..parts {
                ei[t + part * num].as_mut()?.pairs.size_table = pos;
                pos += sizes[t][part][1];
            }
        }
        for t in 0..num {
            for part in 0..parts {
                pos = (pos + 0x3f) & !0x3f;
                ei[t + part * num].as_mut()?.pairs.data = pos;
                pos += sizes[t][part][2];
            }
        }
        if pos > d.len() {
            return None;
        }

        let ei: Vec<EncInfo> = ei.into_iter().take(parts * num).collect::<Option<_>>()?;
        Some(Self {
            map,
            kind,
            ei,
            num_tables: num,
            split,
            dtz_flags,
            dtz_map,
            dtz_map_idx,
        })
    }

    /// `probe_table`: the stored value for the position whose pieces `squares_of` lists.
    ///
    /// `side` says how the position maps onto the table, and `wdl` is the position's WDL value
    /// (DTZ only).
    /// `squares_of(code, mirror, out)` writes the squares of the pieces with table code `code`
    /// (colour already flipped), each XORed with `mirror`, and returns how many it wrote.
    pub(super) fn probe(
        &self,
        ix: &Indices,
        lay: &Layout,
        side: Side,
        wdl: i32,
        squares_of: &dyn Fn(u8, usize, &mut [usize]) -> usize,
    ) -> Option<Lookup> {
        let Side {
            flip,
            bside,
            symmetric,
        } = side;
        let d = self.map.bytes();
        let mut p = [0usize; MAX_PIECES];
        let code = |c: u8| if flip { c ^ 8 } else { c };
        let fill = |ei: &EncInfo, mirror: usize, p: &mut [usize; MAX_PIECES], mut i: usize| {
            while i < lay.num {
                i += squares_of(code(ei.pieces[i]), mirror, &mut p[i..]);
            }
        };
        let (ei, t) = if !lay.has_pawns {
            let ei = match self.kind {
                Kind::Wdl if bside && self.split => &self.ei[1],
                Kind::Wdl if bside => return None,
                _ => &self.ei[0],
            };
            if self.kind == Kind::Dtz && (self.dtz_flags[0] & 1 != 0) != bside && !symmetric {
                return Some(Lookup::OtherSide);
            }
            fill(ei, 0, &mut p, 0);
            (ei, 0)
        } else {
            let mirror = if flip { 0x38 } else { 0 };
            let first = &self.ei[0];
            let lead = squares_of(code(first.pieces[0]), mirror, &mut p);
            let t = leading_pawn(&mut p, lay.pawns[0] as usize);
            if self.kind == Kind::Dtz && (self.dtz_flags[t] & 1 != 0) != bside && !symmetric {
                return Some(Lookup::OtherSide);
            }
            let ei = match self.kind {
                Kind::Wdl if bside && self.split => &self.ei[t + self.num_tables],
                Kind::Wdl if bside => return None,
                _ => &self.ei[t],
            };
            fill(ei, mirror, &mut p, lead);
            (ei, t)
        };
        let idx = ei.encode(ix, lay, &mut p);
        let w = ei.pairs.decompress(d, idx);

        if self.kind == Kind::Wdl {
            return Some(Lookup::Value(w[0] as i32 - 2));
        }
        let flags = self.dtz_flags[t];
        let mut v = w[0] as usize + (((w[1] & 0x0f) as usize) << 8);
        let s = (wdl + 2) as usize;
        if flags & 2 != 0 {
            let m = WDL_TO_MAP[s];
            let at = self.dtz_map_idx[t][m] as usize + v;
            v = if flags & 16 == 0 {
                *d.get(self.dtz_map + at)? as usize
            } else {
                u16le(d, self.dtz_map + 2 * at) as usize
            };
        }
        let mut v = v as i32;
        if flags & PA_FLAGS[s] == 0 || wdl & 1 != 0 {
            v *= 2;
        }
        Some(Lookup::Value(v))
    }
}
