//! The trainer's kernels: adding the active features' weight rows into an accumulator (forward
//! pass) and adding a gradient into those rows (backward pass), and the SCReLU output layer of
//! [`LANES`] samples at once.
//!
//! Each kernel has a portable version (the plain loops) and an AVX2 one chosen at run time
//! ([`Kernels::detect`]). The AVX2 row kernels walk a row in blocks of [`BLOCK`] floats and keep
//! a block in registers across all the rows, where the plain loops load and store the whole
//! accumulator once per row. Every float still gets the same additions in the same order (the
//! bias, then the rows in the order given), and every output the same chain of additions as the
//! plain loop (see [`screlu_dots`]), so both versions give the same bits; the tests check each
//! available version against the portable one.

use super::{H, screlu};

/// Floats per register block of the AVX2 kernels: 8 registers of 8 floats.
const BLOCK: usize = 64;
const _: () = assert!(H.is_multiple_of(BLOCK));

/// Which kernels to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernels {
    /// Plain loops.
    Portable,
    /// Explicit AVX2 (x86-64 only).
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    Avx2,
}

impl Kernels {
    /// The fastest kernels this CPU runs.
    pub fn detect() -> Kernels {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            return Kernels::Avx2;
        }
        Kernels::Portable
    }

    /// Every version this CPU runs, the portable one first.
    #[cfg(test)]
    pub fn available() -> Vec<Kernels> {
        let mut v = vec![Kernels::Portable];
        if Kernels::detect() == Kernels::Avx2 {
            v.push(Kernels::Avx2);
        }
        v
    }
}

/// Panics unless every row `f` of `features` (`H` floats from `f * H`) lies inside `len`
/// floats.
fn check_rows(len: usize, features: &[u16]) {
    let last = features.iter().max().map_or(0, |&f| usize::from(f) + 1);
    assert!(
        last * H <= len,
        "feature row {} outside the weights",
        last - 1
    );
}

/// `acc = bias + w[f1] + w[f2] + ...` for the features of `features` in order, adding into each
/// float one row at a time; `w[f]` is row `f` (`H` floats from `f * H`) of `w`.
pub fn add_rows(k: Kernels, w: &[f32], bias: &[f32], features: &[u16], acc: &mut [f32]) {
    assert_eq!(bias.len(), H);
    assert_eq!(acc.len(), H);
    check_rows(w.len(), features);
    match k {
        Kernels::Portable => {
            acc.copy_from_slice(bias);
            for &f in features {
                let row = &w[usize::from(f) * H..][..H];
                acc.iter_mut().zip(row).for_each(|(a, x)| *a += x);
            }
        }
        // SAFETY: `Avx2` is only chosen on a CPU with AVX2 (`detect`); the lengths and rows are
        // checked above.
        #[cfg(target_arch = "x86_64")]
        Kernels::Avx2 => unsafe { x86::add_rows(w, bias, features, acc) },
        #[cfg(not(target_arch = "x86_64"))]
        Kernels::Avx2 => unreachable!("AVX2 kernels on a CPU without AVX2"),
    }
}

/// `g[f] += d` for each feature `f` of `features` in order; `g[f]` is row `f` (`H` floats from
/// `f * H`) of `g`.
pub fn scatter_rows(k: Kernels, g: &mut [f32], features: &[u16], d: &[f32]) {
    assert_eq!(d.len(), H);
    check_rows(g.len(), features);
    match k {
        Kernels::Portable => {
            for &f in features {
                let row = &mut g[usize::from(f) * H..][..H];
                row.iter_mut().zip(d).for_each(|(gw, x)| *gw += x);
            }
        }
        // SAFETY: as in `add_rows`.
        #[cfg(target_arch = "x86_64")]
        Kernels::Avx2 => unsafe { x86::scatter_rows(g, features, d) },
        #[cfg(not(target_arch = "x86_64"))]
        Kernels::Avx2 => unreachable!("AVX2 kernels on a CPU without AVX2"),
    }
}

/// Samples per [`screlu_dots`] call: one per lane of an AVX2 register.
pub const LANES: usize = 8;

/// The output layer of `LANES` samples: for each sample `j`, `bias[j]` plus the products
/// `screlu(acc[j][i]) * w[j][i]`, added one at a time in index order, the plain loop's chain of
/// additions. The AVX2 kernel computes the products of 8 indices of all the samples, transposes
/// them so each register holds one index of every sample, and adds those registers in index
/// order: lane `j` gets sample `j`'s chain. Every `acc[j]` and `w[j]` has the same length, a
/// multiple of 8.
pub fn screlu_dots(
    k: Kernels,
    acc: [&[f32]; LANES],
    w: [&[f32]; LANES],
    bias: [f32; LANES],
) -> [f32; LANES] {
    let n = acc[0].len();
    assert!(n.is_multiple_of(8));
    assert!(acc.iter().chain(&w).all(|x| x.len() == n));
    match k {
        Kernels::Portable => {
            let mut out = bias;
            for i in 0..n {
                for j in 0..LANES {
                    out[j] += screlu(acc[j][i]) * w[j][i];
                }
            }
            out
        }
        // SAFETY: as in `add_rows`.
        #[cfg(target_arch = "x86_64")]
        Kernels::Avx2 => unsafe { x86::screlu_dots(acc, w, bias) },
        #[cfg(not(target_arch = "x86_64"))]
        Kernels::Avx2 => unreachable!("AVX2 kernels on a CPU without AVX2"),
    }
}

/// The AVX2 kernels. Callers check the lengths and rows first (see [`add_rows`]).
#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{BLOCK, H};
    use std::arch::x86_64::*;

    /// Registers per block.
    const REGS: usize = BLOCK / 8;

    /// [`super::add_rows`]. Needs AVX2, `bias` and `acc` of `H` floats, and every row inside `w`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn add_rows(w: &[f32], bias: &[f32], features: &[u16], acc: &mut [f32]) {
        let w = w.as_ptr();
        for c in (0..H).step_by(BLOCK) {
            // SAFETY: `c + BLOCK <= H`, so every access is inside `bias`, `acc` and a row.
            unsafe {
                let mut r = [_mm256_setzero_ps(); REGS];
                for (j, r) in r.iter_mut().enumerate() {
                    *r = _mm256_loadu_ps(bias.as_ptr().add(c + 8 * j));
                }
                for &f in features {
                    let row = w.add(usize::from(f) * H + c);
                    for (j, r) in r.iter_mut().enumerate() {
                        *r = _mm256_add_ps(*r, _mm256_loadu_ps(row.add(8 * j)));
                    }
                }
                for (j, r) in r.iter().enumerate() {
                    _mm256_storeu_ps(acc.as_mut_ptr().add(c + 8 * j), *r);
                }
            }
        }
    }

    /// [`super::scatter_rows`]. Needs AVX2, `d` of `H` floats, and every row inside `g`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn scatter_rows(g: &mut [f32], features: &[u16], d: &[f32]) {
        let g = g.as_mut_ptr();
        for c in (0..H).step_by(BLOCK) {
            // SAFETY: `c + BLOCK <= H`, so every access is inside `d` and a row. A feature listed
            // twice reads its row after the earlier store, as the portable loop does.
            unsafe {
                let mut v = [_mm256_setzero_ps(); REGS];
                for (j, v) in v.iter_mut().enumerate() {
                    *v = _mm256_loadu_ps(d.as_ptr().add(c + 8 * j));
                }
                for &f in features {
                    let row = g.add(usize::from(f) * H + c);
                    for (j, v) in v.iter().enumerate() {
                        let p = row.add(8 * j);
                        _mm256_storeu_ps(p, _mm256_add_ps(_mm256_loadu_ps(p), *v));
                    }
                }
            }
        }
    }

    /// [`super::screlu_dots`]. Needs AVX2, and `acc` and `w` of one length, a multiple of 8.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn screlu_dots(acc: [&[f32]; 8], w: [&[f32]; 8], bias: [f32; 8]) -> [f32; 8] {
        let (zero, one) = (_mm256_setzero_ps(), _mm256_set1_ps(1.0));
        // SAFETY: `bias` is 8 floats.
        let mut out = unsafe { _mm256_loadu_ps(bias.as_ptr()) };
        for i in (0..acc[0].len()).step_by(8) {
            // Products of indices `i..i + 8`, one register per sample. `f32::clamp(x, 0, 1)` as
            // `max` and `min` with `x` second: those keep the second operand when the two are
            // equal (`-0.0` stays `-0.0`) or one is NaN (NaN stays NaN), as `clamp` does.
            let mut p = [zero; 8];
            for (j, p) in p.iter_mut().enumerate() {
                // SAFETY: `i + 8 <= len` for every `acc[j]` and `w[j]`.
                let (a, x) = unsafe {
                    (
                        _mm256_loadu_ps(acc[j].as_ptr().add(i)),
                        _mm256_loadu_ps(w[j].as_ptr().add(i)),
                    )
                };
                let c = _mm256_min_ps(one, _mm256_max_ps(zero, a));
                *p = _mm256_mul_ps(_mm256_mul_ps(c, c), x);
            }
            // Transpose: register `m` gets index `i + m` of every sample (lane `j`, sample `j`).
            let t0 = _mm256_unpacklo_ps(p[0], p[1]);
            let t1 = _mm256_unpackhi_ps(p[0], p[1]);
            let t2 = _mm256_unpacklo_ps(p[2], p[3]);
            let t3 = _mm256_unpackhi_ps(p[2], p[3]);
            let t4 = _mm256_unpacklo_ps(p[4], p[5]);
            let t5 = _mm256_unpackhi_ps(p[4], p[5]);
            let t6 = _mm256_unpacklo_ps(p[6], p[7]);
            let t7 = _mm256_unpackhi_ps(p[6], p[7]);
            let u0 = _mm256_shuffle_ps::<0x44>(t0, t2);
            let u1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
            let u2 = _mm256_shuffle_ps::<0x44>(t1, t3);
            let u3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
            let u4 = _mm256_shuffle_ps::<0x44>(t4, t6);
            let u5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
            let u6 = _mm256_shuffle_ps::<0x44>(t5, t7);
            let u7 = _mm256_shuffle_ps::<0xEE>(t5, t7);
            let by_index = [
                _mm256_permute2f128_ps::<0x20>(u0, u4),
                _mm256_permute2f128_ps::<0x20>(u1, u5),
                _mm256_permute2f128_ps::<0x20>(u2, u6),
                _mm256_permute2f128_ps::<0x20>(u3, u7),
                _mm256_permute2f128_ps::<0x31>(u0, u4),
                _mm256_permute2f128_ps::<0x31>(u1, u5),
                _mm256_permute2f128_ps::<0x31>(u2, u6),
                _mm256_permute2f128_ps::<0x31>(u3, u7),
            ];
            for x in by_index {
                out = _mm256_add_ps(out, x);
            }
        }
        let mut r = [0f32; 8];
        // SAFETY: `r` is 8 floats.
        unsafe { _mm256_storeu_ps(r.as_mut_ptr(), out) };
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Rng;

    /// Random floats in `[-1, 1)` with a spread of exponents, so the order of additions shows in
    /// the low bits.
    fn floats(rng: &mut Rng, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| (rng.uniform() * 2.0 - 1.0) * (1u32 << (rng.next() % 12)) as f32 / 2048.0)
            .collect()
    }

    /// Feature lists of every length up to 32, some with a feature listed twice.
    fn feature_lists(rng: &mut Rng, rows: usize) -> Vec<Vec<u16>> {
        (0..=32)
            .map(|n| {
                let mut f: Vec<u16> = (0..n).map(|_| (rng.next() % rows as u64) as u16).collect();
                if n >= 2 {
                    f[n - 1] = f[0];
                }
                f
            })
            .collect()
    }

    #[test]
    fn add_rows_gives_the_portable_bits() {
        let mut rng = Rng(5);
        let rows = 40;
        let w = floats(&mut rng, rows * H);
        let bias = floats(&mut rng, H);
        for features in feature_lists(&mut rng, rows) {
            let mut want = vec![0f32; H];
            add_rows(Kernels::Portable, &w, &bias, &features, &mut want);
            // The portable kernel is the definition: bias, then each row in order.
            let naive: Vec<f32> = (0..H)
                .map(|i| {
                    features
                        .iter()
                        .fold(bias[i], |a, &f| a + w[usize::from(f) * H + i])
                })
                .collect();
            assert_eq!(want, naive);
            for k in Kernels::available() {
                let mut got = vec![f32::NAN; H];
                add_rows(k, &w, &bias, &features, &mut got);
                let same = got
                    .iter()
                    .zip(&want)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same, "{k:?} with {} features", features.len());
            }
        }
    }

    #[test]
    fn scatter_rows_gives_the_portable_bits() {
        let mut rng = Rng(6);
        let rows = 40;
        let start = floats(&mut rng, rows * H);
        let d = floats(&mut rng, H);
        for features in feature_lists(&mut rng, rows) {
            let mut want = start.clone();
            scatter_rows(Kernels::Portable, &mut want, &features, &d);
            let mut naive = start.clone();
            for &f in &features {
                let row = &mut naive[usize::from(f) * H..][..H];
                row.iter_mut().zip(&d).for_each(|(a, x)| *a += x);
            }
            assert_eq!(want, naive);
            for k in Kernels::available() {
                let mut got = start.clone();
                scatter_rows(k, &mut got, &features, &d);
                let same = got
                    .iter()
                    .zip(&want)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same, "{k:?} with {} features", features.len());
            }
        }
    }

    #[test]
    fn screlu_dots_give_the_portable_bits() {
        let mut rng = Rng(7);
        let n = 2 * H;
        // Accumulators across SCReLU's range: below 0, inside (0, 1), above 1, and its edges.
        let edges = [0.0, -0.0, 1.0, f32::MIN_POSITIVE, 1.0 - f32::EPSILON];
        let acc: Vec<Vec<f32>> = (0..LANES)
            .map(|_| {
                (0..n)
                    .map(|i| match rng.next() % 8 {
                        0 => edges[i % edges.len()],
                        _ => rng.uniform() * 3.0 - 1.0,
                    })
                    .collect()
            })
            .collect();
        let w: Vec<Vec<f32>> = (0..LANES).map(|_| floats(&mut rng, n)).collect();
        let bias: [f32; LANES] = std::array::from_fn(|_| rng.uniform() - 0.5);
        let acc: [&[f32]; LANES] = std::array::from_fn(|j| &acc[j][..]);
        let w: [&[f32]; LANES] = std::array::from_fn(|j| &w[j][..]);
        let want = screlu_dots(Kernels::Portable, acc, w, bias);
        // The portable kernel is the definition: each sample's own chain in index order.
        for j in 0..LANES {
            let one = (0..n).fold(bias[j], |o, i| o + screlu(acc[j][i]) * w[j][i]);
            assert_eq!(want[j].to_bits(), one.to_bits(), "sample {j}");
        }
        for k in Kernels::available() {
            let got = screlu_dots(k, acc, w, bias);
            let bits = |x: [f32; LANES]| x.map(f32::to_bits);
            assert_eq!(bits(got), bits(want), "{k:?}");
        }
    }

    #[test]
    #[should_panic(expected = "feature row 40 outside the weights")]
    fn a_row_outside_the_weights_panics() {
        let w = vec![0f32; 40 * H];
        let mut acc = vec![0f32; H];
        add_rows(Kernels::detect(), &w, &[0.0; H], &[3, 40], &mut acc);
    }
}
