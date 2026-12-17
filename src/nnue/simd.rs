//! The NNUE kernels: accumulator updates, refreshes and the SCReLU output layer.
//!
//! Every kernel has a portable version ([`Simd::Scalar`], plain loops the compiler may
//! vectorise) and explicit x86-64 versions chosen at run time ([`Simd::detect`]): AVX2, and
//! AVX-VNNI for the output layer (`vpdpwssd` fuses its multiply-add and add). All of them do the
//! same integer arithmetic: accumulators wrap in i16 (the net's range check keeps the true sums
//! inside i16, so the order of additions does not matter) and each output half sums exactly in
//! i32. So every kernel gives bit-identical results; the tests in `nnue` run each one available
//! against the portable one.

use super::{HIDDEN, QA};

/// One accumulator, or one feature weight row.
pub type Row = [i16; HIDDEN];

/// Most rows one [`accumulate`] call adds or subtracts: every piece on the board.
pub const MAX_ROWS: usize = 32;

/// Which kernels to run. Ordered: each level needs the CPU features of the ones before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum Simd {
    /// Portable loops (0, so an all-zero `Network` is valid).
    Scalar = 0,
    /// Explicit AVX2.
    Avx2,
    /// AVX2, and AVX-VNNI for the output layer.
    AvxVnni,
}

impl Simd {
    /// The fastest kernels this CPU runs.
    pub fn detect() -> Simd {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                if std::arch::is_x86_feature_detected!("avxvnni") {
                    return Simd::AvxVnni;
                }
                return Simd::Avx2;
            }
        }
        Simd::Scalar
    }

    /// Every level this CPU runs, the portable one first.
    pub fn available() -> Vec<Simd> {
        let best = Simd::detect();
        [Simd::Scalar, Simd::Avx2, Simd::AvxVnni]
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

/// The x86-64 kernels. Each is an `#[inline(always)]` body without a `target_feature`, entered
/// through a wrapper: when the build already enables the features (`-C target-cpu=native` on an
/// AVX2 machine) the wrapper is `#[inline(always)]` too, so the kernel inlines into the search
/// like the portable code does; otherwise it is a `#[target_feature]` function, a call, chosen
/// at run time. Callers make sure the CPU has the features ([`Simd::detect`]).
#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{HIDDEN, QA, Row};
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
}
