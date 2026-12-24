//! Zero-padding strictly orthogonal random rotation.
//!
//! Transforms vectors in `R^d` for any `d >= 1` using `O(d log d)` time,
//! zero matrix storage, and zero dimension padding:
//!
//! Each round applies:
//! 1. Deterministic `±1` diagonal sign flips (`D_r`, strictly orthogonal).
//! 2. Blocked normalized Fast Walsh-Hadamard Transform (`H`, decomposing `d`
//!    into maximal power-of-2 blocks, each scaled by `1 / sqrt(block_len)`).
//! 3. Deterministic cyclic coordinate rotation (`P_r`, strictly orthogonal) to
//!    mix energy across block boundaries without allocating a scratch buffer.
//!
//! Because every factor is strictly orthogonal (`M^T M = I`), the composite
//! transform `Q` preserves all norms (`||Qx|| == ||x||`) and inner products
//! (`dot(Qx, Qy) == dot(x, y)`) to within floating-point rounding (`~1e-5`),
//! while dispersing outlier coordinates uniformly across all `d` dimensions.

/// Number of sign-flip + FWHT rounds for power-of-2 dimensions.
const ROUNDS_POW2: usize = 3;
/// Number of rounds for non-power-of-2 dimensions (extra round ensures full
/// cross-block energy mixing even for prime dimensions or `3 * 2^k` dims like
/// 384, 768, 1536).
const ROUNDS_NON_POW2: usize = 4;

/// Deterministic zero-padding orthogonal rotator derived solely from `(dim, seed)`.
#[derive(Debug, Clone)]
pub struct Rotator {
    dim: usize,
    seed: u64,
    rounds: Vec<Round>,
}

#[derive(Debug, Clone)]
struct Round {
    /// 1 bit per coordinate: `1` => negate (`-1.0`), `0` => keep (`+1.0`).
    sign_bits: Vec<u64>,
    /// Cyclic left-shift applied after the blocked FWHT (`0..dim`).
    shift: usize,
}

#[inline]
fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl Rotator {
    /// Create a deterministic orthogonal rotator for dimension `dim` and `seed`.
    pub fn new(dim: usize, seed: u64) -> Self {
        if dim == 0 {
            return Self {
                dim: 0,
                seed,
                rounds: Vec::new(),
            };
        }

        let num_rounds = if dim.is_power_of_two() {
            ROUNDS_POW2
        } else {
            ROUNDS_NON_POW2
        };

        let words_per_round = dim.div_ceil(64);
        let mut state = splitmix64(seed ^ (dim as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
        let mut rounds = Vec::with_capacity(num_rounds);

        // Spread shifts across distinct fractions of `dim` so every power-of-2
        // block overlaps every other block across rounds.
        let shift_fracs: [(usize, usize); 4] = [(1, 3), (1, 2), (2, 5), (3, 7)];

        for r in 0..num_rounds {
            let mut sign_bits = Vec::with_capacity(words_per_round);
            for _ in 0..words_per_round {
                state = splitmix64(state);
                sign_bits.push(state);
            }

            let shift = if dim <= 1 || r + 1 == num_rounds {
                0
            } else {
                let (num, den) = shift_fracs[r % shift_fracs.len()];
                let mut s = (dim.saturating_mul(num) / den).clamp(1, dim - 1);
                // Mix odd/even parity when `dim` is even and > 2 so blocks
                // align across distinct butterfly strides.
                if dim > 2 && dim.is_multiple_of(2) && s.is_multiple_of(2) {
                    s = if s + 1 < dim { s + 1 } else { s - 1 };
                }
                s
            };

            rounds.push(Round { sign_bits, shift });
        }

        Self { dim, seed, rounds }
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Apply `v <- Q * v` in place.
    ///
    /// If `v.len() != self.dim`, rotates the prefix `min(v.len(), self.dim)`
    /// cleanly without panicking.
    pub fn rotate_in_place(&self, v: &mut [f32]) {
        let d = self.dim.min(v.len());
        if d == 0 {
            return;
        }
        let slice = &mut v[..d];

        for round in &self.rounds {
            apply_signs(slice, &round.sign_bits);
            blocked_fwht(slice);
            if round.shift > 0 && round.shift < d {
                slice.rotate_left(round.shift);
            }
        }
    }

    /// Copy `src` into `dst` and apply `dst <- Q * src`.
    pub fn rotate_into(&self, src: &[f32], dst: &mut [f32]) {
        let d = self.dim.min(src.len()).min(dst.len());
        dst[..d].copy_from_slice(&src[..d]);
        self.rotate_in_place(&mut dst[..d]);
    }

    /// Apply the exact inverse `v <- Q^T * v` in place.
    pub fn inverse_rotate_in_place(&self, v: &mut [f32]) {
        let d = self.dim.min(v.len());
        if d == 0 {
            return;
        }
        let slice = &mut v[..d];

        for round in self.rounds.iter().rev() {
            if round.shift > 0 && round.shift < d {
                slice.rotate_right(round.shift);
            }
            // Normalized FWHT is symmetric and self-inverse: H^T = H^{-1} = H.
            blocked_fwht(slice);
            // Diagonal ±1 sign flip is self-inverse.
            apply_signs(slice, &round.sign_bits);
        }
    }
}

/// Apply diagonal `±1` sign flips encoded in `sign_bits`.
#[inline]
fn apply_signs(v: &mut [f32], sign_bits: &[u64]) {
    let mut idx = 0usize;
    for &word in sign_bits {
        let remaining = v.len().saturating_sub(idx);
        if remaining == 0 {
            break;
        }
        let count = remaining.min(64);
        let mut w = word;
        let chunk = &mut v[idx..idx + count];
        for slot in chunk.iter_mut() {
            if (w & 1) != 0 {
                *slot = -*slot;
            }
            w >>= 1;
        }
        idx += count;
    }
}

/// Apply normalized FWHT across maximal power-of-2 blocks covering `v`.
#[inline]
fn blocked_fwht(v: &mut [f32]) {
    let len = v.len();
    let mut offset = 0usize;
    while offset < len {
        let rem = len - offset;
        let blk = 1usize << (usize::BITS - 1 - rem.leading_zeros());
        if blk > 1 {
            fwht_pow2(&mut v[offset..offset + blk]);
        }
        offset += blk;
    }
}

/// In-place normalized Fast Walsh-Hadamard Transform on a power-of-2 slice.
#[inline]
fn fwht_pow2(block: &mut [f32]) {
    let n = block.len();
    debug_assert!(n.is_power_of_two());

    // Base stride 1: unrolled pairwise butterfly.
    for pair in block.chunks_exact_mut(2) {
        let a = pair[0];
        let b = pair[1];
        pair[0] = a + b;
        pair[1] = a - b;
    }

    // Stride 2: 4-element radix-2 step.
    if n >= 4 {
        for quad in block.chunks_exact_mut(4) {
            let a0 = quad[0];
            let a1 = quad[1];
            let b0 = quad[2];
            let b1 = quad[3];
            quad[0] = a0 + b0;
            quad[1] = a1 + b1;
            quad[2] = a0 - b0;
            quad[3] = a1 - b1;
        }
    }

    // Higher strides: `h >= 4`.
    let mut h = 4usize;
    while h < n {
        let step = h << 1;
        for chunk in block.chunks_exact_mut(step) {
            let (left, right) = chunk.split_at_mut(h);
            for (x, y) in left.iter_mut().zip(right.iter_mut()) {
                let a = *x;
                let b = *y;
                *x = a + b;
                *y = a - b;
            }
        }
        h = step;
    }

    let inv_sqrt_n = (n as f32).sqrt().recip();
    for x in block.iter_mut() {
        *x *= inv_sqrt_n;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::simd;

    fn pseudo(seed: u64, dim: usize) -> Vec<f32> {
        let mut s = splitmix64(seed);
        (0..dim)
            .map(|_| {
                s = splitmix64(s);
                ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            })
            .collect()
    }

    #[test]
    fn preserves_norm_and_dot_across_dimensions() {
        let dims = [1usize, 2, 3, 5, 17, 64, 128, 384, 768, 1024, 1536];
        for &dim in &dims {
            let rot = Rotator::new(dim, 0xCAFE_BABE_1234_5678);
            let x = pseudo(0x1111 + dim as u64, dim);
            let y = pseudo(0x2222 + dim as u64, dim);

            let mut qx = x.clone();
            let mut qy = y.clone();
            rot.rotate_in_place(&mut qx);
            rot.rotate_in_place(&mut qy);

            let norm_x = simd::norm_sq(&x).sqrt();
            let norm_qx = simd::norm_sq(&qx).sqrt();
            let tol = 1e-4 * norm_x.max(1.0);
            assert!(
                (norm_x - norm_qx).abs() <= tol,
                "dim={dim}: ||x||={norm_x}, ||Qx||={norm_qx}"
            );

            let dot_xy = simd::dot(&x, &y);
            let dot_qxy = simd::dot(&qx, &qy);
            let dot_tol = 1e-4 * (norm_x * simd::norm_sq(&y).sqrt()).max(1.0);
            assert!(
                (dot_xy - dot_qxy).abs() <= dot_tol,
                "dim={dim}: dot(x,y)={dot_xy}, dot(Qx,Qy)={dot_qxy}"
            );

            // Inverse recovers original vector.
            let mut recovered = qx.clone();
            rot.inverse_rotate_in_place(&mut recovered);
            for i in 0..dim {
                assert!(
                    (recovered[i] - x[i]).abs() <= 1e-4,
                    "dim={dim} idx={i}: orig={} recovered={}",
                    x[i],
                    recovered[i]
                );
            }
        }
    }

    #[test]
    fn disperses_outlier_energy_across_all_coordinates() {
        for &dim in &[17usize, 384, 768, 1024, 1536] {
            let rot = Rotator::new(dim, 0xDEAD_BEEF);
            // Worst-case 1-hot outlier at coordinate 0 and at last coordinate.
            for &spike_idx in &[0usize, dim - 1] {
                let mut v = vec![0.0f32; dim];
                v[spike_idx] = 1.0;
                rot.rotate_in_place(&mut v);

                let norm_sq = simd::norm_sq(&v);
                assert!((norm_sq - 1.0).abs() < 1e-4, "dim={dim} norm_sq={norm_sq}");

                // Peak coordinate should drop drastically from 1.0 toward O(sqrt(log d / d)).
                let max_abs = v.iter().fold(0.0f32, |acc, &x| acc.max(x.abs()));
                let bound = if dim >= 384 { 0.35 } else { 0.75 };
                assert!(
                    max_abs < bound,
                    "dim={dim} spike={spike_idx}: max_abs={max_abs} did not disperse"
                );
            }
        }
    }

    #[test]
    fn zero_dim_is_safe() {
        let rot = Rotator::new(0, 42);
        let mut empty: Vec<f32> = Vec::new();
        rot.rotate_in_place(&mut empty);
        rot.inverse_rotate_in_place(&mut empty);
    }
}
