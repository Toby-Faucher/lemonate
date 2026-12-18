//! The NNUE kernels: accumulator updates, refreshes, the SCReLU output layer, and the pairwise
//! products and first layer of a v4 net's dense head.
//!
//! Every kernel has a portable version ([`Simd::Scalar`], plain loops the compiler may
//! vectorise) and explicit x86-64 versions chosen at run time ([`Simd::detect`]): SSE4.1 (128-bit,
//! for CPUs without AVX2, such as a Haswell Celeron), AVX2, and AVX-VNNI for the output layer
//! (`vpdpwssd` fuses its multiply-add and add). All of them do the
//! same integer arithmetic: accumulators wrap in i16 (the net's range check keeps the true sums
//! inside i16, so the order of additions does not matter) and each output half sums exactly in
//! i32. So every kernel gives bit-identical results; the tests in `nnue` run each one available
//! against the portable one. The dense-head kernels are exact too: u8 x i8 products of at most
//! `127 * 128`, pairs of them summed in i16 (`vpmaddubsw`, no saturation below 32,767) or
//! quadruples in i32 (`vpdpbusd`), and the rest in i32.
//!
//! `LEMONATE_SIMD` (`scalar`, `sse41`, `avx2`, `avxvnni`) caps the level [`Simd::detect`]
//! returns, to measure or test a lower one on a faster CPU.

use super::{HIDDEN, L1, L2, PAIR_SHIFT, QA};

/// One accumulator, or one feature weight row.
pub type Row = [i16; HIDDEN];

/// Most rows one [`accumulate`] call adds or subtracts: every piece on the board.
pub const MAX_ROWS: usize = 32;

/// The dense head's input: `HIDDEN` activations (u8), aligned for the kernels.
#[repr(C, align(64))]
pub struct Bytes(pub [u8; HIDDEN]);

/// Which kernels to run. Ordered: each level needs the CPU features of the ones before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum Simd {
    /// Portable loops (0, so an all-zero `Network` is valid).
    Scalar = 0,
    /// Explicit SSE4.1 (128-bit; the kernels need SSSE3 too, which every SSE4.1 CPU has).
    Sse41,
    /// Explicit AVX2.
    Avx2,
    /// AVX2, and AVX-VNNI for the output layer.
    AvxVnni,
}

impl Simd {
    /// The fastest kernels this CPU runs, at most the level `LEMONATE_SIMD` names.
    pub fn detect() -> Simd {
        Simd::capped(
            Simd::supported(),
            std::env::var("LEMONATE_SIMD").ok().as_deref(),
        )
    }

    /// `best`, lowered to the level `cap` names (`scalar`, `sse41`, `avx2`); anything else
    /// leaves it.
    fn capped(best: Simd, cap: Option<&str>) -> Simd {
        match cap {
            Some("scalar") => Simd::Scalar.min(best),
            Some("sse41") => Simd::Sse41.min(best),
            Some("avx2") => Simd::Avx2.min(best),
            _ => best,
        }
    }

    /// The fastest kernels this CPU runs.
    fn supported() -> Simd {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                if std::arch::is_x86_feature_detected!("avxvnni") {
                    return Simd::AvxVnni;
                }
                return Simd::Avx2;
            }
            if std::arch::is_x86_feature_detected!("sse4.1")
                && std::arch::is_x86_feature_detected!("ssse3")
            {
                return Simd::Sse41;
            }
        }
        Simd::Scalar
    }

    /// Every level this CPU runs, the portable one first (not capped by `LEMONATE_SIMD`).
    pub fn available() -> Vec<Simd> {
        let best = Simd::supported();
        [Simd::Scalar, Simd::Sse41, Simd::Avx2, Simd::AvxVnni]
            .into_iter()
            .filter(|&s| s <= best)
            .collect()
    }
}

/// `dst[p] = src[p] + sum(adds[p]) - sum(subs[p])` for each of the `P` perspectives, in one
/// pass (wrapping i16).
#[inline(always)]
pub fn apply<const P: usize, const A: usize, const S: usize>(
    simd: Simd,
    dst: [&mut Row; P],
    src: [&Row; P],
    adds: [[&Row; A]; P],
    subs: [[&Row; S]; P],
) {
    match simd {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the CPU has SSE4.1 and SSSE3 (`Simd::detect`).
        Simd::Sse41 => unsafe { x86::apply_sse(dst, src, adds, subs) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `simd` is at least AVX2 only when the CPU has AVX2 (`Simd::detect`).
        Simd::Avx2 | Simd::AvxVnni => unsafe { x86::apply(dst, src, adds, subs) },
        _ => apply_scalar(dst, src, adds, subs),
    }
}

#[inline(always)]
fn apply_scalar<const P: usize, const A: usize, const S: usize>(
    dst: [&mut Row; P],
    src: [&Row; P],
    adds: [[&Row; A]; P],
    subs: [[&Row; S]; P],
) {
    for (p, d) in dst.into_iter().enumerate() {
        for i in 0..HIDDEN {
            let mut v = src[p][i];
            for a in adds[p] {
                v = v.wrapping_add(a[i]);
            }
            for s in subs[p] {
                v = v.wrapping_sub(s[i]);
            }
            d[i] = v;
        }
    }
}

/// [`apply`] on both perspectives, then [`screlu_pair`] on the result: the side to move `stm`
/// (0 White, 1 Black) is `us`. The explicit kernels run the output layer on each register as it
/// is updated, so the new accumulator is not read back for the dot product.
#[inline(always)]
pub fn apply_screlu<const A: usize, const S: usize>(
    simd: Simd,
    dst: [&mut Row; 2],
    src: [&Row; 2],
    adds: [[&Row; A]; 2],
    subs: [[&Row; S]; 2],
    stm: usize,
    w: &[i16; 2 * HIDDEN],
) -> (i32, i32) {
    match simd {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the CPU has AVX2 and AVX-VNNI (`Simd::detect`).
        Simd::AvxVnni => unsafe { x86::apply_screlu_vnni(dst, src, adds, subs, stm, w) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the CPU has AVX2 (`Simd::detect`).
        Simd::Avx2 => unsafe { x86::apply_screlu_avx2(dst, src, adds, subs, stm, w) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the CPU has SSE4.1 and SSSE3 (`Simd::detect`).
        Simd::Sse41 => unsafe { x86::apply_screlu_sse(dst, src, adds, subs, stm, w) },
        _ => {
            let [d0, d1] = dst;
            apply_scalar([&mut *d0, &mut *d1], src, adds, subs);
            let (us, them) = if stm == 0 { (&*d0, &*d1) } else { (&*d1, &*d0) };
            screlu_pair(simd, us, them, w)
        }
    }
}

/// `acc += sum(adds) - sum(subs)` (wrapping i16), any number of rows: refreshes and rebuilds.
#[inline]
pub fn accumulate(simd: Simd, acc: &mut Row, adds: &[&Row], subs: &[&Row]) {
    match simd {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the CPU has SSE4.1 and SSSE3 (`Simd::detect`).
        Simd::Sse41 => unsafe { x86::accumulate_sse(acc, adds, subs) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `simd` is at least AVX2 only when the CPU has AVX2 (`Simd::detect`).
        Simd::Avx2 | Simd::AvxVnni => unsafe { x86::accumulate(acc, adds, subs) },
        _ => accumulate_scalar(acc, adds, subs),
    }
}

fn accumulate_scalar(acc: &mut Row, adds: &[&Row], subs: &[&Row]) {
    for a in adds {
        acc.iter_mut()
            .zip(a.iter())
            .for_each(|(x, w)| *x = x.wrapping_add(*w));
    }
    for s in subs {
        acc.iter_mut()
            .zip(s.iter())
            .for_each(|(x, w)| *x = x.wrapping_sub(*w));
    }
}

/// The two halves of the output layer before scaling: `sum(clamp(x, 0, QA)^2 * w)` for `us`
/// with the first `HIDDEN` weights and for `them` with the rest, each computed as
/// `(c * w) as i16 * c` (exact: |w| <= 127) and summed in i32 (exact: the loader's row bound).
#[inline]
pub fn screlu_pair(simd: Simd, us: &Row, them: &Row, w: &[i16; 2 * HIDDEN]) -> (i32, i32) {
    match simd {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the CPU has AVX2 and AVX-VNNI (`Simd::detect`).
        Simd::AvxVnni => unsafe { x86::screlu_pair_vnni(us, them, w) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the CPU has AVX2 (`Simd::detect`).
        Simd::Avx2 => unsafe { x86::screlu_pair_avx2(us, them, w) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the CPU has SSE4.1 and SSSE3 (`Simd::detect`).
        Simd::Sse41 => unsafe { x86::screlu_pair_sse(us, them, w) },
        _ => {
            let (w_us, w_them) = w.split_at(HIDDEN);
            (screlu_dot_scalar(us, w_us), screlu_dot_scalar(them, w_them))
        }
    }
}

fn screlu_dot_scalar(x: &Row, w: &[i16]) -> i32 {
    x.iter()
        .zip(w)
        .map(|(&v, &w)| {
            let c = i32::from(v).clamp(0, QA);
            i32::from((c * i32::from(w)) as i16) * c
        })
        .sum()
}

/// The dense head's input from the side to move's accumulator `us` and the other one, `them`:
/// for each, `(a * b + 256) >> PAIR_SHIFT` with `a = clamp(x[i], 0, QA)` and
/// `b = clamp(x[i + HIDDEN / 2], 0, QA)` for `i` in `0..HIDDEN / 2` (the product / 512, rounded
/// to nearest, at most 127); `us`'s products first.
#[inline]
pub fn pairwise(simd: Simd, us: &Row, them: &Row, out: &mut Bytes) {
    match simd {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the CPU has SSE4.1 and SSSE3 (`Simd::detect`).
        Simd::Sse41 => unsafe { x86::pairwise_sse(us, them, out) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `simd` is at least AVX2 only when the CPU has AVX2 (`Simd::detect`).
        Simd::Avx2 | Simd::AvxVnni => unsafe { x86::pairwise(us, them, out) },
        _ => pairwise_scalar(us, them, out),
    }
}

fn pairwise_scalar(us: &Row, them: &Row, out: &mut Bytes) {
    const HALF: usize = HIDDEN / 2;
    for (p, acc) in [us, them].into_iter().enumerate() {
        for i in 0..HALF {
            let a = i32::from(acc[i]).clamp(0, QA);
            let b = i32::from(acc[i + HALF]).clamp(0, QA);
            out.0[p * HALF + i] = ((a * b + (1 << (PAIR_SHIFT - 1))) >> PAIR_SHIFT) as u8;
        }
    }
}

/// The dense head's first layer: `bias[j] + sum(x[i] * w[j][i])` for each of the `L1` neurons,
/// exact in i32.
#[inline]
pub fn l1(simd: Simd, x: &Bytes, w: &[[i8; HIDDEN]; L1], bias: &[i32; L1]) -> [i32; L1] {
    match simd {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the CPU has AVX2 and AVX-VNNI (`Simd::detect`).
        Simd::AvxVnni => unsafe { x86::l1_vnni(x, w, bias) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the CPU has AVX2 (`Simd::detect`).
        Simd::Avx2 => unsafe { x86::l1_avx2(x, w, bias) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the CPU has SSE4.1 and SSSE3 (`Simd::detect`).
        Simd::Sse41 => unsafe { x86::l1_sse(x, w, bias) },
        _ => l1_scalar(x, w, bias),
    }
}

fn l1_scalar(x: &Bytes, w: &[[i8; HIDDEN]; L1], bias: &[i32; L1]) -> [i32; L1] {
    std::array::from_fn(|j| {
        bias[j]
            + x.0
                .iter()
                .zip(&w[j])
                .map(|(&x, &w)| i32::from(x) * i32::from(w))
                .sum::<i32>()
    })
}

/// The dense head's second-layer weights arranged for `vpmaddwd`: `[k][r]` holds, for the
/// eight outputs `8r..8r + 8`, their weights from inputs `2k` and `2k + 1` side by side (i16).
pub type L2Pairs = [[[i16; 16]; L2 / 8]; L1 / 2];
const _: () = assert!(L1.is_multiple_of(2) && L2.is_multiple_of(8));

/// `w` (`[L2][L1]`, the file's order) as [`L2Pairs`].
pub fn l2_pairs(w: &[[i8; L1]; L2]) -> L2Pairs {
    std::array::from_fn(|k| {
        std::array::from_fn(|r| {
            std::array::from_fn(|lane| i16::from(w[8 * r + lane / 2][2 * k + lane % 2]))
        })
    })
}

/// The dense head's second layer: `bias[j] + sum(h[i] * w[j][i])` for each of the `L2`
/// neurons, exact in i32 (`w` as [`L2Pairs`]).
#[inline]
pub fn l2(simd: Simd, h: &[u8; L1], w: &L2Pairs, bias: &[i32; L2]) -> [i32; L2] {
    match simd {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the CPU has SSE4.1 and SSSE3 (`Simd::detect`).
        Simd::Sse41 => unsafe { x86::l2_sse(h, w, bias) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `simd` is at least AVX2 only when the CPU has AVX2 (`Simd::detect`).
        Simd::Avx2 | Simd::AvxVnni => unsafe { x86::l2(h, w, bias) },
        _ => l2_scalar(h, w, bias),
    }
}

fn l2_scalar(h: &[u8; L1], w: &L2Pairs, bias: &[i32; L2]) -> [i32; L2] {
    let mut z = *bias;
    for (k, regs) in w.iter().enumerate() {
        for (r, lanes) in regs.iter().enumerate() {
            for m in 0..8 {
                z[8 * r + m] += i32::from(h[2 * k]) * i32::from(lanes[2 * m])
                    + i32::from(h[2 * k + 1]) * i32::from(lanes[2 * m + 1]);
            }
        }
    }
    z
}

/// The x86-64 kernels. Each is an `#[inline(always)]` body without a `target_feature`, entered
/// through a wrapper: when the build already enables the features (`-C target-cpu=native` on an
/// AVX2 machine) the wrapper is `#[inline(always)]` too, so the kernel inlines into the search
/// like the portable code does; otherwise it is a `#[target_feature]` function, a call, chosen
/// at run time. Callers make sure the CPU has the features ([`Simd::detect`]). The `_sse`
/// kernels are the same algorithms on 128-bit registers (`ssse3,sse4.1`, the x86-64-v2 level).
#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{Bytes, HIDDEN, L1, L2, L2Pairs, PAIR_SHIFT, QA, Row};
    use std::arch::x86_64::*;

    /// i16 lanes in a register.
    const LANES: usize = 16;
    /// Registers per row.
    const REGS: usize = HIDDEN / LANES;
    /// Registers [`accumulate`] keeps in flight: half the row, so the sums stay in registers
    /// while the rows stream past.
    const TILE: usize = 8;
    const _: () = assert!(HIDDEN.is_multiple_of(LANES * TILE));

    /// Declares `$name` as the entry point to `$body`: inlined when the build has `$feat`, a
    /// `#[target_feature($feat)]` function otherwise.
    macro_rules! entry {
        ($feat:literal, $cfg:meta, $name:ident <$($g:ident),*> ($($arg:ident: $ty:ty),*) $(-> $ret:ty)?, $body:ident) => {
            #[cfg($cfg)]
            #[inline(always)]
            pub(super) unsafe fn $name<$(const $g: usize),*>($($arg: $ty),*) $(-> $ret)? {
                // SAFETY: the build has the features; the caller checked the CPU.
                unsafe { $body::<$($g),*>($($arg),*) }
            }

            #[cfg(not($cfg))]
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn $name<$(const $g: usize),*>($($arg: $ty),*) $(-> $ret)? {
                // SAFETY: the function has the features; the caller checked the CPU.
                unsafe { $body::<$($g),*>($($arg),*) }
            }
        };
    }

    entry!("avx2", target_feature = "avx2",
        apply<P, A, S>(dst: [&mut Row; P], src: [&Row; P], adds: [[&Row; A]; P], subs: [[&Row; S]; P]),
        apply_body);
    entry!("avx2", target_feature = "avx2",
        apply_screlu_avx2<A, S>(dst: [&mut Row; 2], src: [&Row; 2], adds: [[&Row; A]; 2], subs: [[&Row; S]; 2], stm: usize, w: &[i16; 2 * HIDDEN]) -> (i32, i32),
        apply_screlu_avx2_body);
    entry!("avx2,avxvnni", all(target_feature = "avx2", target_feature = "avxvnni"),
        apply_screlu_vnni<A, S>(dst: [&mut Row; 2], src: [&Row; 2], adds: [[&Row; A]; 2], subs: [[&Row; S]; 2], stm: usize, w: &[i16; 2 * HIDDEN]) -> (i32, i32),
        apply_screlu_vnni_body);
    entry!("avx2", target_feature = "avx2",
        accumulate<>(acc: &mut Row, adds: &[&Row], subs: &[&Row]),
        accumulate_body);
    entry!("avx2", target_feature = "avx2",
        screlu_pair_avx2<>(us: &Row, them: &Row, w: &[i16; 2 * HIDDEN]) -> (i32, i32),
        screlu_pair_avx2_body);
    entry!("avx2,avxvnni", all(target_feature = "avx2", target_feature = "avxvnni"),
        screlu_pair_vnni<>(us: &Row, them: &Row, w: &[i16; 2 * HIDDEN]) -> (i32, i32),
        screlu_pair_vnni_body);
    entry!("avx2", target_feature = "avx2",
        pairwise<>(us: &Row, them: &Row, out: &mut Bytes),
        pairwise_body);
    entry!("avx2", target_feature = "avx2",
        l1_avx2<>(x: &Bytes, w: &[[i8; HIDDEN]; L1], bias: &[i32; L1]) -> [i32; L1],
        l1_avx2_body);
    entry!("avx2", target_feature = "avx2",
        l2<>(h: &[u8; L1], w: &L2Pairs, bias: &[i32; L2]) -> [i32; L2],
        l2_body);
    entry!("avx2,avxvnni", all(target_feature = "avx2", target_feature = "avxvnni"),
        l1_vnni<>(x: &Bytes, w: &[[i8; HIDDEN]; L1], bias: &[i32; L1]) -> [i32; L1],
        l1_vnni_body);

    entry!("ssse3,sse4.1", all(target_feature = "ssse3", target_feature = "sse4.1"),
        apply_sse<P, A, S>(dst: [&mut Row; P], src: [&Row; P], adds: [[&Row; A]; P], subs: [[&Row; S]; P]),
        apply_sse_body);
    entry!("ssse3,sse4.1", all(target_feature = "ssse3", target_feature = "sse4.1"),
        apply_screlu_sse<A, S>(dst: [&mut Row; 2], src: [&Row; 2], adds: [[&Row; A]; 2], subs: [[&Row; S]; 2], stm: usize, w: &[i16; 2 * HIDDEN]) -> (i32, i32),
        apply_screlu_sse_body);
    entry!("ssse3,sse4.1", all(target_feature = "ssse3", target_feature = "sse4.1"),
        accumulate_sse<>(acc: &mut Row, adds: &[&Row], subs: &[&Row]),
        accumulate_sse_body);
    entry!("ssse3,sse4.1", all(target_feature = "ssse3", target_feature = "sse4.1"),
        screlu_pair_sse<>(us: &Row, them: &Row, w: &[i16; 2 * HIDDEN]) -> (i32, i32),
        screlu_pair_sse_body);
    entry!("ssse3,sse4.1", all(target_feature = "ssse3", target_feature = "sse4.1"),
        pairwise_sse<>(us: &Row, them: &Row, out: &mut Bytes),
        pairwise_sse_body);
    entry!("ssse3,sse4.1", all(target_feature = "ssse3", target_feature = "sse4.1"),
        l1_sse<>(x: &Bytes, w: &[[i8; HIDDEN]; L1], bias: &[i32; L1]) -> [i32; L1],
        l1_sse_body);
    entry!("ssse3,sse4.1", all(target_feature = "ssse3", target_feature = "sse4.1"),
        l2_sse<>(h: &[u8; L1], w: &L2Pairs, bias: &[i32; L2]) -> [i32; L2],
        l2_sse_body);

    #[inline(always)]
    unsafe fn load(row: &Row, reg: usize) -> __m256i {
        debug_assert!(reg < REGS);
        // SAFETY: `reg < REGS`, so the 32 bytes are inside `row`; the load is unaligned. AVX2
        // is there (every caller is an AVX2 kernel).
        unsafe { _mm256_loadu_si256(row.as_ptr().add(reg * LANES).cast()) }
    }

    #[inline(always)]
    unsafe fn store(row: &mut Row, reg: usize, v: __m256i) {
        debug_assert!(reg < REGS);
        // SAFETY: as in `load`.
        unsafe { _mm256_storeu_si256(row.as_mut_ptr().add(reg * LANES).cast(), v) }
    }

    #[inline(always)]
    unsafe fn apply_body<const P: usize, const A: usize, const S: usize>(
        dst: [&mut Row; P],
        src: [&Row; P],
        adds: [[&Row; A]; P],
        subs: [[&Row; S]; P],
    ) {
        // Register by register, every perspective in the same iteration: more independent
        // loads in flight.
        for reg in 0..REGS {
            for p in 0..P {
                // SAFETY: `reg < REGS`; the caller has AVX2.
                unsafe {
                    let mut v = load(src[p], reg);
                    for a in adds[p] {
                        v = _mm256_add_epi16(v, load(a, reg));
                    }
                    for s in subs[p] {
                        v = _mm256_sub_epi16(v, load(s, reg));
                    }
                    store(dst[p], reg, v);
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn accumulate_body(acc: &mut Row, adds: &[&Row], subs: &[&Row]) {
        for tile in (0..REGS).step_by(TILE) {
            // SAFETY: `tile + k < REGS` for `k < TILE` (HIDDEN is a multiple of the tile); the
            // caller has AVX2.
            unsafe {
                let mut r = [_mm256_setzero_si256(); TILE];
                for (k, v) in r.iter_mut().enumerate() {
                    *v = load(acc, tile + k);
                }
                for a in adds {
                    for (k, v) in r.iter_mut().enumerate() {
                        *v = _mm256_add_epi16(*v, load(a, tile + k));
                    }
                }
                for s in subs {
                    for (k, v) in r.iter_mut().enumerate() {
                        *v = _mm256_sub_epi16(*v, load(s, tile + k));
                    }
                }
                for (k, v) in r.into_iter().enumerate() {
                    store(acc, tile + k, v);
                }
            }
        }
    }

    /// `(clamp(x, 0, QA) * w, clamp(x, 0, QA))`, the two factors of a SCReLU term: the first
    /// fits i16 because |w| <= 127.
    #[inline(always)]
    unsafe fn screlu_factors(
        x: &Row,
        w: &[i16; 2 * HIDDEN],
        half: usize,
        reg: usize,
    ) -> (__m256i, __m256i) {
        // SAFETY: `reg < REGS`, so the load is in bounds; the caller has AVX2.
        unsafe { screlu_terms(load(x, reg), w, half, reg) }
    }

    /// [`screlu_factors`] of the accumulator register `v` (register `reg` of its row).
    #[inline(always)]
    unsafe fn screlu_terms(
        v: __m256i,
        w: &[i16; 2 * HIDDEN],
        half: usize,
        reg: usize,
    ) -> (__m256i, __m256i) {
        debug_assert!(reg < REGS && half < 2);
        // SAFETY: `reg < REGS` and `half` is 0 or 1, so the load is in bounds; the caller has
        // AVX2.
        unsafe {
            let ww = _mm256_loadu_si256(w.as_ptr().add(half * HIDDEN + reg * LANES).cast());
            let c = _mm256_min_epi16(
                _mm256_max_epi16(v, _mm256_setzero_si256()),
                _mm256_set1_epi16(QA as i16),
            );
            (_mm256_mullo_epi16(c, ww), c)
        }
    }

    /// [`apply_body`] on both perspectives with the output layer fused in: each updated
    /// register is stored for the descendants and, still in its register, fed into the
    /// SCReLU dot product of its half (`stm`'s is `us`). `VNNI` picks `vpdpwssd` or
    /// `vpmaddwd` + `vpaddd`, as in [`screlu_pair_avx2_body`] and [`screlu_pair_vnni_body`].
    #[inline(always)]
    unsafe fn apply_screlu_body<const A: usize, const S: usize, const VNNI: bool>(
        dst: [&mut Row; 2],
        src: [&Row; 2],
        adds: [[&Row; A]; 2],
        subs: [[&Row; S]; 2],
        stm: usize,
        w: &[i16; 2 * HIDDEN],
    ) -> (i32, i32) {
        debug_assert!(stm < 2);
        // SAFETY: `reg < REGS`; the caller has AVX2 (and AVX-VNNI when `VNNI`).
        unsafe {
            let mut sum = [_mm256_setzero_si256(); 2];
            for reg in 0..REGS {
                for p in 0..2 {
                    let mut v = load(src[p], reg);
                    for a in adds[p] {
                        v = _mm256_add_epi16(v, load(a, reg));
                    }
                    for s in subs[p] {
                        v = _mm256_sub_epi16(v, load(s, reg));
                    }
                    store(dst[p], reg, v);
                    let (cw, c) = screlu_terms(v, w, usize::from(p != stm), reg);
                    sum[p] = if VNNI {
                        _mm256_dpwssd_avx_epi32(sum[p], cw, c)
                    } else {
                        _mm256_add_epi32(sum[p], _mm256_madd_epi16(cw, c))
                    };
                }
            }
            (hsum(sum[stm]), hsum(sum[1 - stm]))
        }
    }

    #[inline(always)]
    unsafe fn apply_screlu_avx2_body<const A: usize, const S: usize>(
        dst: [&mut Row; 2],
        src: [&Row; 2],
        adds: [[&Row; A]; 2],
        subs: [[&Row; S]; 2],
        stm: usize,
        w: &[i16; 2 * HIDDEN],
    ) -> (i32, i32) {
        // SAFETY: the caller has AVX2.
        unsafe { apply_screlu_body::<A, S, false>(dst, src, adds, subs, stm, w) }
    }

    #[inline(always)]
    unsafe fn apply_screlu_vnni_body<const A: usize, const S: usize>(
        dst: [&mut Row; 2],
        src: [&Row; 2],
        adds: [[&Row; A]; 2],
        subs: [[&Row; S]; 2],
        stm: usize,
        w: &[i16; 2 * HIDDEN],
    ) -> (i32, i32) {
        // SAFETY: the caller has AVX2 and AVX-VNNI.
        unsafe { apply_screlu_body::<A, S, true>(dst, src, adds, subs, stm, w) }
    }

    #[inline(always)]
    unsafe fn hsum(v: __m256i) -> i32 {
        // SAFETY: register arithmetic; the caller has AVX2.
        unsafe {
            let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
            let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b01_00_11_10));
            let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b10_11_00_01));
            _mm_cvtsi128_si32(s)
        }
    }

    #[inline(always)]
    unsafe fn screlu_pair_avx2_body(us: &Row, them: &Row, w: &[i16; 2 * HIDDEN]) -> (i32, i32) {
        // SAFETY: `reg < REGS`; the caller has AVX2.
        unsafe {
            let (mut a, mut b) = (_mm256_setzero_si256(), _mm256_setzero_si256());
            for reg in 0..REGS {
                let (cw, c) = screlu_factors(us, w, 0, reg);
                a = _mm256_add_epi32(a, _mm256_madd_epi16(cw, c));
                let (cw, c) = screlu_factors(them, w, 1, reg);
                b = _mm256_add_epi32(b, _mm256_madd_epi16(cw, c));
            }
            (hsum(a), hsum(b))
        }
    }

    #[inline(always)]
    unsafe fn screlu_pair_vnni_body(us: &Row, them: &Row, w: &[i16; 2 * HIDDEN]) -> (i32, i32) {
        // SAFETY: `reg < REGS`; the caller has AVX2 and AVX-VNNI. `vpdpwssd` adds the pair
        // products to the i32 lanes without saturation, as `vpmaddwd` + `vpaddd` do.
        unsafe {
            let (mut a, mut b) = (_mm256_setzero_si256(), _mm256_setzero_si256());
            for reg in 0..REGS {
                let (cw, c) = screlu_factors(us, w, 0, reg);
                a = _mm256_dpwssd_avx_epi32(a, cw, c);
                let (cw, c) = screlu_factors(them, w, 1, reg);
                b = _mm256_dpwssd_avx_epi32(b, cw, c);
            }
            (hsum(a), hsum(b))
        }
    }

    /// Products per register: 32 u8 outputs from two registers of 16 accumulators per half.
    const PAIR_STEP: usize = 2 * LANES;
    const _: () = assert!((HIDDEN / 2).is_multiple_of(PAIR_STEP));
    /// u8 lanes in a register.
    const BYTE_LANES: usize = 32;
    /// Neurons [`l1_body`] sums together (one `vphaddd` tree).
    const L1_GROUP: usize = 4;
    const _: () = assert!(HIDDEN.is_multiple_of(BYTE_LANES) && L1.is_multiple_of(L1_GROUP));

    /// Register `reg` of `row` clamped to `[0, QA]`.
    #[inline(always)]
    unsafe fn clamped(row: &Row, reg: usize) -> __m256i {
        // SAFETY: as in `load`; the caller has AVX2.
        unsafe {
            _mm256_min_epi16(
                _mm256_max_epi16(load(row, reg), _mm256_setzero_si256()),
                _mm256_set1_epi16(QA as i16),
            )
        }
    }

    #[inline(always)]
    unsafe fn pairwise_body(us: &Row, them: &Row, out: &mut Bytes) {
        const HALF: usize = HIDDEN / 2;
        // SAFETY: every load is register `reg < REGS` of a row and every store 32 bytes at
        // `p * HALF + k * PAIR_STEP + 32 <= HIDDEN`; the caller has AVX2.
        unsafe {
            for (p, acc) in [us, them].into_iter().enumerate() {
                for k in 0..HALF / PAIR_STEP {
                    let reg = k * PAIR_STEP / LANES;
                    let (a0, a1) = (clamped(acc, reg), clamped(acc, reg + 1));
                    let (b0, b1) = (
                        clamped(acc, reg + HALF / LANES),
                        clamped(acc, reg + HALF / LANES + 1),
                    );
                    // `vpmulhrsw` gives ((a << 6) * b + 2^14) >> 15 = (a * b + 256) >> 9:
                    // a << 6 <= 16,320 fits i16 and the product is exact in its i32.
                    const _: () = assert!(PAIR_SHIFT == 9);
                    let p0 = _mm256_mulhrs_epi16(_mm256_slli_epi16::<6>(a0), b0);
                    let p1 = _mm256_mulhrs_epi16(_mm256_slli_epi16::<6>(a1), b1);
                    // `vpackuswb` interleaves the 128-bit lanes (p0 lo, p1 lo, p0 hi, p1 hi);
                    // the permute puts the 8-byte quarters back in order.
                    let packed =
                        _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packus_epi16(p0, p1));
                    _mm256_storeu_si256(
                        out.0.as_mut_ptr().add(p * HALF + k * PAIR_STEP).cast(),
                        packed,
                    );
                }
            }
        }
    }

    /// The `L1` sums of [`super::l1`]: each group of four neurons keeps one i32 register per
    /// neuron over the input, then one `vphaddd` tree gives the four totals. `VNNI` picks
    /// `vpdpbusd` or `vpmaddubsw` + `vpmaddwd` (by 1) + `vpaddd`.
    #[inline(always)]
    unsafe fn l1_body<const VNNI: bool>(
        x: &Bytes,
        w: &[[i8; HIDDEN]; L1],
        bias: &[i32; L1],
    ) -> [i32; L1] {
        let mut out = [0i32; L1];
        // SAFETY: every load is 32 bytes at `r * BYTE_LANES + 32 <= HIDDEN` of a row of
        // `HIDDEN` bytes, and every 16-byte bias load and store at `g + 4 <= L1`; the caller has
        // AVX2 (and AVX-VNNI when `VNNI`).
        unsafe {
            let ones = _mm256_set1_epi16(1);
            for g in (0..L1).step_by(L1_GROUP) {
                let mut s = [_mm256_setzero_si256(); L1_GROUP];
                for r in 0..HIDDEN / BYTE_LANES {
                    let xv = _mm256_load_si256(x.0.as_ptr().add(r * BYTE_LANES).cast());
                    for (k, s) in s.iter_mut().enumerate() {
                        let wv = _mm256_loadu_si256(w[g + k].as_ptr().add(r * BYTE_LANES).cast());
                        *s = if VNNI {
                            _mm256_dpbusd_avx_epi32(*s, xv, wv)
                        } else {
                            _mm256_add_epi32(
                                *s,
                                _mm256_madd_epi16(_mm256_maddubs_epi16(xv, wv), ones),
                            )
                        };
                    }
                }
                // Per 128-bit lane: [s0, s1, s2, s3] partial sums, then the two lanes added.
                let s01 = _mm256_hadd_epi32(s[0], s[1]);
                let s23 = _mm256_hadd_epi32(s[2], s[3]);
                let s = _mm256_hadd_epi32(s01, s23);
                let sum =
                    _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s));
                let sum = _mm_add_epi32(sum, _mm_loadu_si128(bias.as_ptr().add(g).cast()));
                _mm_storeu_si128(out.as_mut_ptr().add(g).cast(), sum);
            }
        }
        out
    }

    #[inline(always)]
    unsafe fn l1_avx2_body(x: &Bytes, w: &[[i8; HIDDEN]; L1], bias: &[i32; L1]) -> [i32; L1] {
        // SAFETY: the caller has AVX2.
        unsafe { l1_body::<false>(x, w, bias) }
    }

    #[inline(always)]
    unsafe fn l1_vnni_body(x: &Bytes, w: &[[i8; HIDDEN]; L1], bias: &[i32; L1]) -> [i32; L1] {
        // SAFETY: the caller has AVX2 and AVX-VNNI.
        unsafe { l1_body::<true>(x, w, bias) }
    }

    /// [`super::l2`]: per input pair, the pair broadcast as one i32 (two i16) and one
    /// `vpmaddwd` per eight outputs.
    #[inline(always)]
    unsafe fn l2_body(h: &[u8; L1], w: &L2Pairs, bias: &[i32; L2]) -> [i32; L2] {
        let mut out = [0i32; L2];
        // SAFETY: the loads and stores are the 32 bytes of `w[k][r]` and of `bias` and `out` at
        // `8r < L2`; the caller has AVX2.
        unsafe {
            let mut acc: [__m256i; L2 / 8] =
                std::array::from_fn(|r| _mm256_loadu_si256(bias.as_ptr().add(8 * r).cast()));
            for (k, regs) in w.iter().enumerate() {
                let pair = i32::from(h[2 * k]) | (i32::from(h[2 * k + 1]) << 16);
                let hv = _mm256_set1_epi32(pair);
                for (a, lanes) in acc.iter_mut().zip(regs) {
                    let wv = _mm256_loadu_si256(lanes.as_ptr().cast());
                    *a = _mm256_add_epi32(*a, _mm256_madd_epi16(hv, wv));
                }
            }
            for (r, a) in acc.into_iter().enumerate() {
                _mm256_storeu_si256(out.as_mut_ptr().add(8 * r).cast(), a);
            }
        }
        out
    }

    // ---- The 128-bit kernels (SSE4.1 / SSSE3) ----

    /// i16 lanes in a 128-bit register.
    const LANES_SSE: usize = 8;
    /// 128-bit registers per row.
    const REGS_SSE: usize = HIDDEN / LANES_SSE;
    /// Registers [`accumulate_sse_body`] keeps in flight (16 xmm registers exist).
    const TILE_SSE: usize = 8;
    /// Products per iteration of [`pairwise_sse_body`]: 16 u8 outputs from two registers of
    /// eight accumulators per half.
    const PAIR_STEP_SSE: usize = 2 * LANES_SSE;
    /// u8 lanes in a 128-bit register.
    const BYTE_LANES_SSE: usize = 16;
    const _: () = assert!(HIDDEN.is_multiple_of(LANES_SSE * TILE_SSE));
    const _: () = assert!((HIDDEN / 2).is_multiple_of(PAIR_STEP_SSE));
    const _: () = assert!(HIDDEN.is_multiple_of(BYTE_LANES_SSE) && L2.is_multiple_of(4));

    #[inline(always)]
    unsafe fn load_sse(row: &Row, reg: usize) -> __m128i {
        debug_assert!(reg < REGS_SSE);
        // SAFETY: `reg < REGS_SSE`, so the 16 bytes are inside `row`; the load is unaligned.
        unsafe { _mm_loadu_si128(row.as_ptr().add(reg * LANES_SSE).cast()) }
    }

    #[inline(always)]
    unsafe fn store_sse(row: &mut Row, reg: usize, v: __m128i) {
        debug_assert!(reg < REGS_SSE);
        // SAFETY: as in `load_sse`.
        unsafe { _mm_storeu_si128(row.as_mut_ptr().add(reg * LANES_SSE).cast(), v) }
    }

    /// Register `reg` of `src` plus that of each of `adds` minus that of each of `subs`
    /// (wrapping i16).
    #[inline(always)]
    unsafe fn sum_rows_sse<const A: usize, const S: usize>(
        src: &Row,
        adds: [&Row; A],
        subs: [&Row; S],
        reg: usize,
    ) -> __m128i {
        // SAFETY: `reg < REGS_SSE`; the caller has SSE2.
        unsafe {
            let mut v = load_sse(src, reg);
            for a in adds {
                v = _mm_add_epi16(v, load_sse(a, reg));
            }
            for s in subs {
                v = _mm_sub_epi16(v, load_sse(s, reg));
            }
            v
        }
    }

    #[inline(always)]
    unsafe fn apply_sse_body<const P: usize, const A: usize, const S: usize>(
        dst: [&mut Row; P],
        src: [&Row; P],
        adds: [[&Row; A]; P],
        subs: [[&Row; S]; P],
    ) {
        for reg in 0..REGS_SSE {
            for p in 0..P {
                // SAFETY: `reg < REGS_SSE`; the caller has SSE4.1.
                unsafe {
                    let v = sum_rows_sse(src[p], adds[p], subs[p], reg);
                    store_sse(dst[p], reg, v);
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn accumulate_sse_body(acc: &mut Row, adds: &[&Row], subs: &[&Row]) {
        for tile in (0..REGS_SSE).step_by(TILE_SSE) {
            // SAFETY: `tile + k < REGS_SSE` for `k < TILE_SSE` (HIDDEN is a multiple of the
            // tile); the caller has SSE4.1.
            unsafe {
                let mut r = [_mm_setzero_si128(); TILE_SSE];
                for (k, v) in r.iter_mut().enumerate() {
                    *v = load_sse(acc, tile + k);
                }
                for a in adds {
                    for (k, v) in r.iter_mut().enumerate() {
                        *v = _mm_add_epi16(*v, load_sse(a, tile + k));
                    }
                }
                for s in subs {
                    for (k, v) in r.iter_mut().enumerate() {
                        *v = _mm_sub_epi16(*v, load_sse(s, tile + k));
                    }
                }
                for (k, v) in r.into_iter().enumerate() {
                    store_sse(acc, tile + k, v);
                }
            }
        }
    }

    /// `clamp(v, 0, QA)` per i16 lane.
    #[inline(always)]
    unsafe fn clamp_sse(v: __m128i) -> __m128i {
        // SAFETY: register arithmetic; the caller has SSE2.
        unsafe {
            _mm_min_epi16(
                _mm_max_epi16(v, _mm_setzero_si128()),
                _mm_set1_epi16(QA as i16),
            )
        }
    }

    /// The SCReLU term pair of accumulator register `v` (register `reg` of its row) for
    /// weight half `half`, as [`screlu_terms`]: `(clamp(v) * w, clamp(v))`.
    #[inline(always)]
    unsafe fn screlu_terms_sse(
        v: __m128i,
        w: &[i16; 2 * HIDDEN],
        half: usize,
        reg: usize,
    ) -> (__m128i, __m128i) {
        debug_assert!(reg < REGS_SSE && half < 2);
        // SAFETY: `reg < REGS_SSE` and `half` is 0 or 1, so the load is in bounds; the caller
        // has SSE2.
        unsafe {
            let ww = _mm_loadu_si128(w.as_ptr().add(half * HIDDEN + reg * LANES_SSE).cast());
            let c = clamp_sse(v);
            (_mm_mullo_epi16(c, ww), c)
        }
    }

    #[inline(always)]
    unsafe fn hsum_sse(v: __m128i) -> i32 {
        // SAFETY: register arithmetic; the caller has SSE2.
        unsafe {
            let s = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0b01_00_11_10));
            let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b10_11_00_01));
            _mm_cvtsi128_si32(s)
        }
    }

    #[inline(always)]
    unsafe fn apply_screlu_sse_body<const A: usize, const S: usize>(
        dst: [&mut Row; 2],
        src: [&Row; 2],
        adds: [[&Row; A]; 2],
        subs: [[&Row; S]; 2],
        stm: usize,
        w: &[i16; 2 * HIDDEN],
    ) -> (i32, i32) {
        debug_assert!(stm < 2);
        // SAFETY: `reg < REGS_SSE`; the caller has SSE4.1.
        unsafe {
            let mut sum = [_mm_setzero_si128(); 2];
            for reg in 0..REGS_SSE {
                for p in 0..2 {
                    let v = sum_rows_sse(src[p], adds[p], subs[p], reg);
                    store_sse(dst[p], reg, v);
                    let (cw, c) = screlu_terms_sse(v, w, usize::from(p != stm), reg);
                    sum[p] = _mm_add_epi32(sum[p], _mm_madd_epi16(cw, c));
                }
            }
            (hsum_sse(sum[stm]), hsum_sse(sum[1 - stm]))
        }
    }

    #[inline(always)]
    unsafe fn screlu_pair_sse_body(us: &Row, them: &Row, w: &[i16; 2 * HIDDEN]) -> (i32, i32) {
        // SAFETY: `reg < REGS_SSE`; the caller has SSE4.1.
        unsafe {
            let (mut a, mut b) = (_mm_setzero_si128(), _mm_setzero_si128());
            for reg in 0..REGS_SSE {
                let (cw, c) = screlu_terms_sse(load_sse(us, reg), w, 0, reg);
                a = _mm_add_epi32(a, _mm_madd_epi16(cw, c));
                let (cw, c) = screlu_terms_sse(load_sse(them, reg), w, 1, reg);
                b = _mm_add_epi32(b, _mm_madd_epi16(cw, c));
            }
            (hsum_sse(a), hsum_sse(b))
        }
    }

    #[inline(always)]
    unsafe fn pairwise_sse_body(us: &Row, them: &Row, out: &mut Bytes) {
        const HALF: usize = HIDDEN / 2;
        // SAFETY: every load is register `reg < REGS_SSE` of a row and every store 16 bytes at
        // `p * HALF + k * PAIR_STEP_SSE + 16 <= HIDDEN`; the caller has SSSE3.
        unsafe {
            for (p, acc) in [us, them].into_iter().enumerate() {
                for k in 0..HALF / PAIR_STEP_SSE {
                    let reg = k * PAIR_STEP_SSE / LANES_SSE;
                    let a0 = clamp_sse(load_sse(acc, reg));
                    let a1 = clamp_sse(load_sse(acc, reg + 1));
                    let b0 = clamp_sse(load_sse(acc, reg + HALF / LANES_SSE));
                    let b1 = clamp_sse(load_sse(acc, reg + HALF / LANES_SSE + 1));
                    // `pmulhrsw` as in [`pairwise_body`]: ((a << 6) * b + 2^14) >> 15.
                    const _: () = assert!(PAIR_SHIFT == 9);
                    let p0 = _mm_mulhrs_epi16(_mm_slli_epi16::<6>(a0), b0);
                    let p1 = _mm_mulhrs_epi16(_mm_slli_epi16::<6>(a1), b1);
                    // No lane interleave at 128 bits: `packuswb` keeps the order.
                    _mm_storeu_si128(
                        out.0.as_mut_ptr().add(p * HALF + k * PAIR_STEP_SSE).cast(),
                        _mm_packus_epi16(p0, p1),
                    );
                }
            }
        }
    }

    /// [`l1_body`] on 128-bit registers: per group of four neurons one i32 register each over
    /// the input (`pmaddubsw` + `pmaddwd` by 1 + `paddd`), then one `phaddd` tree.
    #[inline(always)]
    unsafe fn l1_sse_body(x: &Bytes, w: &[[i8; HIDDEN]; L1], bias: &[i32; L1]) -> [i32; L1] {
        let mut out = [0i32; L1];
        // SAFETY: every load is 16 bytes at `r * BYTE_LANES_SSE + 16 <= HIDDEN` of a row of
        // `HIDDEN` bytes (`x` is 64-aligned), and every bias load and store 16 bytes at
        // `g + 4 <= L1`; the caller has SSSE3.
        unsafe {
            let ones = _mm_set1_epi16(1);
            for g in (0..L1).step_by(L1_GROUP) {
                let mut s = [_mm_setzero_si128(); L1_GROUP];
                for r in 0..HIDDEN / BYTE_LANES_SSE {
                    let xv = _mm_load_si128(x.0.as_ptr().add(r * BYTE_LANES_SSE).cast());
                    for (k, s) in s.iter_mut().enumerate() {
                        let wv = _mm_loadu_si128(w[g + k].as_ptr().add(r * BYTE_LANES_SSE).cast());
                        *s = _mm_add_epi32(*s, _mm_madd_epi16(_mm_maddubs_epi16(xv, wv), ones));
                    }
                }
                let s01 = _mm_hadd_epi32(s[0], s[1]);
                let s23 = _mm_hadd_epi32(s[2], s[3]);
                let sum = _mm_hadd_epi32(s01, s23);
                let sum = _mm_add_epi32(sum, _mm_loadu_si128(bias.as_ptr().add(g).cast()));
                _mm_storeu_si128(out.as_mut_ptr().add(g).cast(), sum);
            }
        }
        out
    }

    /// [`l2_body`] on 128-bit registers: two `pmaddwd` per eight outputs.
    #[inline(always)]
    unsafe fn l2_sse_body(h: &[u8; L1], w: &L2Pairs, bias: &[i32; L2]) -> [i32; L2] {
        let mut out = [0i32; L2];
        // SAFETY: the loads and stores are the 32 bytes of `w[k][r]` (two halves) and the 16
        // bytes at `4i < L2` of `bias` and `out`; the caller has SSE2.
        unsafe {
            let mut acc: [__m128i; L2 / 4] =
                std::array::from_fn(|i| _mm_loadu_si128(bias.as_ptr().add(4 * i).cast()));
            for (k, regs) in w.iter().enumerate() {
                let pair = i32::from(h[2 * k]) | (i32::from(h[2 * k + 1]) << 16);
                let hv = _mm_set1_epi32(pair);
                for (r, lanes) in regs.iter().enumerate() {
                    for half in 0..2 {
                        let wv = _mm_loadu_si128(lanes.as_ptr().add(8 * half).cast());
                        let a = &mut acc[2 * r + half];
                        *a = _mm_add_epi32(*a, _mm_madd_epi16(hv, wv));
                    }
                }
            }
            for (i, a) in acc.into_iter().enumerate() {
                _mm_storeu_si128(out.as_mut_ptr().add(4 * i).cast(), a);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::Simd;

    #[test]
    fn the_cap_only_lowers_the_level() {
        let all = [Simd::Scalar, Simd::Sse41, Simd::Avx2, Simd::AvxVnni];
        for best in all {
            assert_eq!(Simd::capped(best, None), best);
            assert_eq!(Simd::capped(best, Some("bogus")), best);
            assert_eq!(Simd::capped(best, Some("scalar")), Simd::Scalar);
            assert_eq!(Simd::capped(best, Some("sse41")), best.min(Simd::Sse41));
            assert_eq!(Simd::capped(best, Some("avx2")), best.min(Simd::Avx2));
        }
        assert_eq!(Simd::capped(Simd::AvxVnni, Some("sse41")), Simd::Sse41);
        assert_eq!(Simd::capped(Simd::Scalar, Some("avx2")), Simd::Scalar);
    }
}
