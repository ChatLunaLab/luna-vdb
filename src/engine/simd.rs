//! Distance kernels, hand-written per architecture.
//!
//! # Why this exists
//!
//! The previous implementation used `a.iter().zip(b).fold(0.0, |acc, (x, y)|
//! acc + x * y)`. That is a *serial dependent* chain: every multiply-add waits
//! for the previous one's result, so throughput is bounded by FMA latency
//! (~4 cycles on most cores), not by width. At 4 cycles per element a 1024-d
//! vector costs ~4096 cycles ≈ 1.7 µs, and it cannot be fixed by the compiler
//! because floating-point addition is not associative — auto-vectorisation of
//! a plain sum is illegal without `-ffast-math`.
//!
//! Each kernel here uses **multiple independent accumulators** so the FMA
//! units stay saturated, and reads a contiguous `&[f32]`, which is only
//! possible because [`crate::engine::types::VectorStore`] keeps rows in one
//! flat buffer.
//!
//! # Backends
//!
//! | target                              | backend      |
//! |-------------------------------------|--------------|
//! | `wasm32` + `-C target-feature=+simd128` | `wasm-simd128` |
//! | `x86_64` with AVX2+FMA (runtime-detected) | `avx2`   |
//! | `aarch64`                           | `neon`       |
//! | anything else                       | `scalar`     |
//!
//! [`backend_name`] (`simd_backend()` in the crate root) reports which one is
//! live.
//!
//! # Accuracy
//!
//! All backends compute the same mathematical quantity; only the summation
//! order differs. Results are therefore *not* bit-identical across backends,
//! which is why the test suite compares scores with a tolerance rather than
//! for equality across targets. Within one build the order is deterministic,
//! so a snapshot round-trip is exact.

/// Which kernel is actually running. See the module docs.
///
/// Each backend module reports its own name, so the label cannot disagree with
/// the code that runs: on x86_64 the answer comes from the same runtime check
/// that selects AVX2 or the scalar fallback, and a build that routed the
/// SIMD128 configuration to the scalar kernels would say `"scalar"`.
pub fn backend_name() -> &'static str {
    imp::name()
}

// ---------------------------------------------------------------------------
// Scalar reference
// ---------------------------------------------------------------------------

/// Four independent accumulators.
///
/// With a single accumulator the loop is latency-bound at ~4 cycles per
/// element. Four accumulators let the core issue one FMA per cycle, so the
/// same code runs roughly 3-4x faster with no SIMD at all — this is the floor
/// every other backend is measured against.
#[inline]
pub fn scalar_dot(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len().min(b.len());
    let a = &a[..len];
    let b = &b[..len];

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    let (chunks, a_rest) = a.as_chunks::<4>();
    let (b_chunks, b_rest) = b.as_chunks::<4>();

    for (x, y) in chunks.iter().zip(b_chunks) {
        acc0 += x[0] * y[0];
        acc1 += x[1] * y[1];
        acc2 += x[2] * y[2];
        acc3 += x[3] * y[3];
    }

    let mut total = (acc0 + acc1) + (acc2 + acc3);
    for (x, y) in a_rest.iter().zip(b_rest) {
        total += x * y;
    }
    total
}

#[inline]
pub fn scalar_l2_sq(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len().min(b.len());
    let a = &a[..len];
    let b = &b[..len];

    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    let (chunks, a_rest) = a.as_chunks::<4>();
    let (b_chunks, b_rest) = b.as_chunks::<4>();

    for (x, y) in chunks.iter().zip(b_chunks) {
        let d0 = x[0] - y[0];
        let d1 = x[1] - y[1];
        let d2 = x[2] - y[2];
        let d3 = x[3] - y[3];
        acc0 += d0 * d0;
        acc1 += d1 * d1;
        acc2 += d2 * d2;
        acc3 += d3 * d3;
    }

    let mut total = (acc0 + acc1) + (acc2 + acc3);
    for (x, y) in a_rest.iter().zip(b_rest) {
        let d = x - y;
        total += d * d;
    }
    total
}

#[inline]
pub fn scalar_norm_sq(a: &[f32]) -> f32 {
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;

    let (chunks, rest) = a.as_chunks::<4>();
    for x in chunks {
        acc0 += x[0] * x[0];
        acc1 += x[1] * x[1];
        acc2 += x[2] * x[2];
        acc3 += x[3] * x[3];
    }

    let mut total = (acc0 + acc1) + (acc2 + acc3);
    for &x in rest {
        total += x * x;
    }
    total
}

/// Scalar 1×4 dot product: computes `[dot(q, v0), dot(q, v1), dot(q, v2), dot(q, v3)]`.
#[inline]
pub fn scalar_dot_1x4(q: &[f32], v0: &[f32], v1: &[f32], v2: &[f32], v3: &[f32]) -> [f32; 4] {
    if v0.len() != v1.len() || v1.len() != v2.len() || v2.len() != v3.len() {
        return [
            scalar_dot(q, v0),
            scalar_dot(q, v1),
            scalar_dot(q, v2),
            scalar_dot(q, v3),
        ];
    }
    let len = q.len().min(v0.len());
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;

    for i in 0..len {
        let qv = q[i];
        a0 += qv * v0[i];
        a1 += qv * v1[i];
        a2 += qv * v2[i];
        a3 += qv * v3[i];
    }
    [a0, a1, a2, a3]
}

/// Scalar 1×4 squared L2 distance.
#[inline]
pub fn scalar_l2_sq_1x4(q: &[f32], v0: &[f32], v1: &[f32], v2: &[f32], v3: &[f32]) -> [f32; 4] {
    if v0.len() != v1.len() || v1.len() != v2.len() || v2.len() != v3.len() {
        return [
            scalar_l2_sq(q, v0),
            scalar_l2_sq(q, v1),
            scalar_l2_sq(q, v2),
            scalar_l2_sq(q, v3),
        ];
    }
    let len = q.len().min(v0.len());
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;

    for i in 0..len {
        let qv = q[i];
        let d0 = qv - v0[i];
        let d1 = qv - v1[i];
        let d2 = qv - v2[i];
        let d3 = qv - v3[i];
        a0 += d0 * d0;
        a1 += d1 * d1;
        a2 += d2 * d2;
        a3 += d3 * d3;
    }
    [a0, a1, a2, a3]
}

/// Scalar quantized dot product `sum((q[i] as i32) * (v[i] as i32))`.
#[inline]
pub fn scalar_sq8_dot(q: &[i16], v: &[i8]) -> i32 {
    let len = q.len().min(v.len());
    let mut acc0 = 0i32;
    let mut acc1 = 0i32;
    let mut acc2 = 0i32;
    let mut acc3 = 0i32;

    let (q_chunks, q_rest) = q[..len].as_chunks::<4>();
    let (v_chunks, v_rest) = v[..len].as_chunks::<4>();

    for (x, y) in q_chunks.iter().zip(v_chunks) {
        acc0 = acc0.wrapping_add((x[0] as i32) * (y[0] as i32));
        acc1 = acc1.wrapping_add((x[1] as i32) * (y[1] as i32));
        acc2 = acc2.wrapping_add((x[2] as i32) * (y[2] as i32));
        acc3 = acc3.wrapping_add((x[3] as i32) * (y[3] as i32));
    }

    let mut total = acc0
        .wrapping_add(acc1)
        .wrapping_add(acc2.wrapping_add(acc3));
    for (&x, &y) in q_rest.iter().zip(v_rest) {
        total = total.wrapping_add((x as i32) * (y as i32));
    }
    total
}

/// Scalar 1×4 quantized dot product.
#[inline]
pub fn scalar_sq8_dot_1x4(q: &[i16], v0: &[i8], v1: &[i8], v2: &[i8], v3: &[i8]) -> [i32; 4] {
    if v0.len() != v1.len() || v1.len() != v2.len() || v2.len() != v3.len() {
        return [
            scalar_sq8_dot(q, v0),
            scalar_sq8_dot(q, v1),
            scalar_sq8_dot(q, v2),
            scalar_sq8_dot(q, v3),
        ];
    }
    let len = q.len().min(v0.len());
    let mut a0 = 0i32;
    let mut a1 = 0i32;
    let mut a2 = 0i32;
    let mut a3 = 0i32;

    for i in 0..len {
        let qv = q[i] as i32;
        a0 = a0.wrapping_add(qv * (v0[i] as i32));
        a1 = a1.wrapping_add(qv * (v1[i] as i32));
        a2 = a2.wrapping_add(qv * (v2[i] as i32));
        a3 = a3.wrapping_add(qv * (v3[i] as i32));
    }
    [a0, a1, a2, a3]
}

// ---------------------------------------------------------------------------
// wasm32 + simd128
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod imp {
    // Imported under distinct names on purpose. Naming them `add`/`sub`/`mul`
    // and then wrapping them is how this module first shipped, and the wrappers
    // resolved to *themselves* rather than the intrinsics: an infinitely
    // recursive `mul` that the scalar build never compiles, so nothing caught
    // it until the SIMD target was actually exercised.
    //
    // In `core::arch::wasm32` these are ordinary safe functions — the compiler
    // emits the SIMD instruction directly — so the kernel bodies need no
    // `unsafe` at all.
    use core::arch::wasm32::{
        f32x4_add, f32x4_extract_lane, f32x4_mul, f32x4_splat, f32x4_sub, i16x8_extend_high_i8x16,
        i16x8_extend_low_i8x16, i32x4_add, i32x4_dot_i16x8, i32x4_extract_lane, i32x4_splat, v128,
        v128_load,
    };

    pub fn name() -> &'static str {
        "wasm-simd128"
    }

    /// Horizontal sum of four f32 lanes.
    #[inline]
    fn hadd(v: v128) -> f32 {
        let hi = f32x4_extract_lane::<2>(v) + f32x4_extract_lane::<3>(v);
        let lo = f32x4_extract_lane::<0>(v) + f32x4_extract_lane::<1>(v);
        lo + hi
    }

    /// Horizontal sum of four i32 lanes.
    #[inline]
    fn hadd_i32(v: v128) -> i32 {
        let lo = i32x4_extract_lane::<0>(v).wrapping_add(i32x4_extract_lane::<1>(v));
        let hi = i32x4_extract_lane::<2>(v).wrapping_add(i32x4_extract_lane::<3>(v));
        lo.wrapping_add(hi)
    }

    /// Load four f32 as one `v128`.
    #[inline]
    fn load16(ptr: *const f32) -> v128 {
        // SAFETY: caller guarantees 16 readable bytes at `ptr`.
        unsafe { v128_load(ptr as *const v128) }
    }

    /// Load 16 bytes (`[i8; 16]` or `[i16; 8]`) as one `v128`.
    #[inline]
    fn load_bytes16<T>(ptr: *const T) -> v128 {
        // SAFETY: caller guarantees 16 readable bytes at `ptr`.
        unsafe { v128_load(ptr as *const v128) }
    }

    #[inline]
    fn mul(a: v128, b: v128) -> v128 {
        f32x4_mul(a, b)
    }

    #[inline]
    fn add(a: v128, b: v128) -> v128 {
        f32x4_add(a, b)
    }

    #[inline]
    fn sub(a: v128, b: v128) -> v128 {
        f32x4_sub(a, b)
    }

    #[inline]
    fn zero() -> v128 {
        f32x4_splat(0.0)
    }

    #[inline]
    pub fn dot(a: &[f32], b: &[f32]) -> f32 {
        let len = a.len().min(b.len());
        let mut acc0 = zero();
        let mut acc1 = zero();
        let mut acc2 = zero();
        let mut acc3 = zero();

        let (chunks, a_rest) = a[..len].as_chunks::<16>();
        let (b_chunks, b_rest) = b[..len].as_chunks::<16>();

        for (x, y) in chunks.iter().zip(b_chunks) {
            // SAFETY: each chunk is exactly 16 f32 and offsets 0/4/8/12 stay
            // inside it, so all four 16-byte loads are in bounds. The pointer
            // offsets themselves are the only unsafe arithmetic here; the
            // SIMD intrinsics are safe functions on wasm.
            unsafe {
                acc0 = add(acc0, mul(load16(x.as_ptr()), load16(y.as_ptr())));
                acc1 = add(
                    acc1,
                    mul(load16(x.as_ptr().add(4)), load16(y.as_ptr().add(4))),
                );
                acc2 = add(
                    acc2,
                    mul(load16(x.as_ptr().add(8)), load16(y.as_ptr().add(8))),
                );
                acc3 = add(
                    acc3,
                    mul(load16(x.as_ptr().add(12)), load16(y.as_ptr().add(12))),
                );
            }
        }

        let mut total = hadd(add(add(acc0, acc1), add(acc2, acc3)));
        for (x, y) in a_rest.iter().zip(b_rest) {
            total += x * y;
        }
        total
    }

    #[inline]
    pub fn l2_sq(a: &[f32], b: &[f32]) -> f32 {
        let len = a.len().min(b.len());
        let mut acc0 = zero();
        let mut acc1 = zero();
        let mut acc2 = zero();
        let mut acc3 = zero();

        let (chunks, a_rest) = a[..len].as_chunks::<16>();
        let (b_chunks, b_rest) = b[..len].as_chunks::<16>();

        for (x, y) in chunks.iter().zip(b_chunks) {
            // SAFETY: each chunk is 16 f32; offsets 0/4/8/12 stay in bounds.
            unsafe {
                let d0 = sub(load16(x.as_ptr()), load16(y.as_ptr()));
                acc0 = add(acc0, mul(d0, d0));

                let d1 = sub(load16(x.as_ptr().add(4)), load16(y.as_ptr().add(4)));
                acc1 = add(acc1, mul(d1, d1));

                let d2 = sub(load16(x.as_ptr().add(8)), load16(y.as_ptr().add(8)));
                acc2 = add(acc2, mul(d2, d2));

                let d3 = sub(load16(x.as_ptr().add(12)), load16(y.as_ptr().add(12)));
                acc3 = add(acc3, mul(d3, d3));
            }
        }

        let mut total = hadd(add(add(acc0, acc1), add(acc2, acc3)));
        for (x, y) in a_rest.iter().zip(b_rest) {
            let d = x - y;
            total += d * d;
        }
        total
    }

    #[inline]
    pub fn norm_sq(a: &[f32]) -> f32 {
        let mut acc0 = zero();
        let mut acc1 = zero();
        let mut acc2 = zero();
        let mut acc3 = zero();

        let (chunks, rest) = a.as_chunks::<16>();
        for x in chunks {
            // SAFETY: each chunk is 16 f32; offsets 0/4/8/12 stay in bounds.
            unsafe {
                let v0 = load16(x.as_ptr());
                acc0 = add(acc0, mul(v0, v0));

                let v1 = load16(x.as_ptr().add(4));
                acc1 = add(acc1, mul(v1, v1));

                let v2 = load16(x.as_ptr().add(8));
                acc2 = add(acc2, mul(v2, v2));

                let v3 = load16(x.as_ptr().add(12));
                acc3 = add(acc3, mul(v3, v3));
            }
        }

        let mut total = hadd(add(add(acc0, acc1), add(acc2, acc3)));
        for &x in rest {
            total += x * x;
        }
        total
    }

    #[inline]
    pub fn dot_1x4(q: &[f32], v0: &[f32], v1: &[f32], v2: &[f32], v3: &[f32]) -> [f32; 4] {
        if v0.len() != v1.len() || v1.len() != v2.len() || v2.len() != v3.len() {
            return [dot(q, v0), dot(q, v1), dot(q, v2), dot(q, v3)];
        }
        let len = q.len().min(v0.len());
        let mut acc0 = zero();
        let mut acc1 = zero();
        let mut acc2 = zero();
        let mut acc3 = zero();

        let (q_chunks, q_rest) = q[..len].as_chunks::<4>();
        let (c0, r0) = v0[..len].as_chunks::<4>();
        let (c1, r1) = v1[..len].as_chunks::<4>();
        let (c2, r2) = v2[..len].as_chunks::<4>();
        let (c3, r3) = v3[..len].as_chunks::<4>();

        for i in 0..q_chunks.len() {
            let qv = load16(q_chunks[i].as_ptr());
            acc0 = add(acc0, mul(qv, load16(c0[i].as_ptr())));
            acc1 = add(acc1, mul(qv, load16(c1[i].as_ptr())));
            acc2 = add(acc2, mul(qv, load16(c2[i].as_ptr())));
            acc3 = add(acc3, mul(qv, load16(c3[i].as_ptr())));
        }

        let mut out = [hadd(acc0), hadd(acc1), hadd(acc2), hadd(acc3)];
        for i in 0..q_rest.len() {
            let qv = q_rest[i];
            out[0] += qv * r0[i];
            out[1] += qv * r1[i];
            out[2] += qv * r2[i];
            out[3] += qv * r3[i];
        }
        out
    }

    #[inline]
    pub fn l2_sq_1x4(q: &[f32], v0: &[f32], v1: &[f32], v2: &[f32], v3: &[f32]) -> [f32; 4] {
        if v0.len() != v1.len() || v1.len() != v2.len() || v2.len() != v3.len() {
            return [l2_sq(q, v0), l2_sq(q, v1), l2_sq(q, v2), l2_sq(q, v3)];
        }
        let len = q.len().min(v0.len());
        let mut acc0 = zero();
        let mut acc1 = zero();
        let mut acc2 = zero();
        let mut acc3 = zero();

        let (q_chunks, q_rest) = q[..len].as_chunks::<4>();
        let (c0, r0) = v0[..len].as_chunks::<4>();
        let (c1, r1) = v1[..len].as_chunks::<4>();
        let (c2, r2) = v2[..len].as_chunks::<4>();
        let (c3, r3) = v3[..len].as_chunks::<4>();

        for i in 0..q_chunks.len() {
            let qv = load16(q_chunks[i].as_ptr());
            let d0 = sub(qv, load16(c0[i].as_ptr()));
            let d1 = sub(qv, load16(c1[i].as_ptr()));
            let d2 = sub(qv, load16(c2[i].as_ptr()));
            let d3 = sub(qv, load16(c3[i].as_ptr()));
            acc0 = add(acc0, mul(d0, d0));
            acc1 = add(acc1, mul(d1, d1));
            acc2 = add(acc2, mul(d2, d2));
            acc3 = add(acc3, mul(d3, d3));
        }

        let mut out = [hadd(acc0), hadd(acc1), hadd(acc2), hadd(acc3)];
        for i in 0..q_rest.len() {
            let qv = q_rest[i];
            let d0 = qv - r0[i];
            let d1 = qv - r1[i];
            let d2 = qv - r2[i];
            let d3 = qv - r3[i];
            out[0] += d0 * d0;
            out[1] += d1 * d1;
            out[2] += d2 * d2;
            out[3] += d3 * d3;
        }
        out
    }

    #[inline]
    pub fn sq8_dot(q: &[i16], v: &[i8]) -> i32 {
        let len = q.len().min(v.len());
        let mut acc0 = i32x4_splat(0);
        let mut acc1 = i32x4_splat(0);

        let (q_chunks, q_rest) = q[..len].as_chunks::<16>();
        let (v_chunks, v_rest) = v[..len].as_chunks::<16>();

        for (qc, vc) in q_chunks.iter().zip(v_chunks) {
            let vb = load_bytes16(vc.as_ptr());
            let v_lo = i16x8_extend_low_i8x16(vb);
            let v_hi = i16x8_extend_high_i8x16(vb);
            let q_lo = load_bytes16(qc.as_ptr());
            // SAFETY: `qc` has 16 i16; offset 8 points to the upper 8 i16.
            let q_hi = load_bytes16(unsafe { qc.as_ptr().add(8) });
            acc0 = i32x4_add(acc0, i32x4_dot_i16x8(q_lo, v_lo));
            acc1 = i32x4_add(acc1, i32x4_dot_i16x8(q_hi, v_hi));
        }

        let mut total = hadd_i32(i32x4_add(acc0, acc1));
        for (&x, &y) in q_rest.iter().zip(v_rest) {
            total = total.wrapping_add((x as i32) * (y as i32));
        }
        total
    }

    #[inline]
    pub fn sq8_dot_1x4(q: &[i16], v0: &[i8], v1: &[i8], v2: &[i8], v3: &[i8]) -> [i32; 4] {
        if v0.len() != v1.len() || v1.len() != v2.len() || v2.len() != v3.len() {
            return [
                sq8_dot(q, v0),
                sq8_dot(q, v1),
                sq8_dot(q, v2),
                sq8_dot(q, v3),
            ];
        }
        let len = q.len().min(v0.len());
        let mut acc0 = i32x4_splat(0);
        let mut acc1 = i32x4_splat(0);
        let mut acc2 = i32x4_splat(0);
        let mut acc3 = i32x4_splat(0);

        let (q_chunks, q_rest) = q[..len].as_chunks::<16>();
        let (c0, r0) = v0[..len].as_chunks::<16>();
        let (c1, r1) = v1[..len].as_chunks::<16>();
        let (c2, r2) = v2[..len].as_chunks::<16>();
        let (c3, r3) = v3[..len].as_chunks::<16>();

        for i in 0..q_chunks.len() {
            let q_lo = load_bytes16(q_chunks[i].as_ptr());
            // SAFETY: `q_chunks[i]` has 16 i16; offset 8 is in bounds.
            let q_hi = load_bytes16(unsafe { q_chunks[i].as_ptr().add(8) });

            let b0 = load_bytes16(c0[i].as_ptr());
            acc0 = i32x4_add(acc0, i32x4_dot_i16x8(q_lo, i16x8_extend_low_i8x16(b0)));
            acc0 = i32x4_add(acc0, i32x4_dot_i16x8(q_hi, i16x8_extend_high_i8x16(b0)));

            let b1 = load_bytes16(c1[i].as_ptr());
            acc1 = i32x4_add(acc1, i32x4_dot_i16x8(q_lo, i16x8_extend_low_i8x16(b1)));
            acc1 = i32x4_add(acc1, i32x4_dot_i16x8(q_hi, i16x8_extend_high_i8x16(b1)));

            let b2 = load_bytes16(c2[i].as_ptr());
            acc2 = i32x4_add(acc2, i32x4_dot_i16x8(q_lo, i16x8_extend_low_i8x16(b2)));
            acc2 = i32x4_add(acc2, i32x4_dot_i16x8(q_hi, i16x8_extend_high_i8x16(b2)));

            let b3 = load_bytes16(c3[i].as_ptr());
            acc3 = i32x4_add(acc3, i32x4_dot_i16x8(q_lo, i16x8_extend_low_i8x16(b3)));
            acc3 = i32x4_add(acc3, i32x4_dot_i16x8(q_hi, i16x8_extend_high_i8x16(b3)));
        }

        let mut out = [
            hadd_i32(acc0),
            hadd_i32(acc1),
            hadd_i32(acc2),
            hadd_i32(acc3),
        ];
        for i in 0..q_rest.len() {
            let qv = q_rest[i] as i32;
            out[0] = out[0].wrapping_add(qv * (r0[i] as i32));
            out[1] = out[1].wrapping_add(qv * (r1[i] as i32));
            out[2] = out[2].wrapping_add(qv * (r2[i] as i32));
            out[3] = out[3].wrapping_add(qv * (r3[i] as i32));
        }
        out
    }
}

// ---------------------------------------------------------------------------
// x86_64: AVX2 + FMA, selected at runtime
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "x86_64", not(target_arch = "wasm32")))]
mod imp {
    use std::sync::atomic::{AtomicU8, Ordering};

    const UNKNOWN: u8 = 0;
    const SCALAR: u8 = 1;
    const AVX2: u8 = 2;

    /// Cached CPU capability. `is_x86_feature_detected!` reads an atomic and a
    /// cached bitset after the first call, but this avoids even that on the
    /// per-row hot path.
    static LEVEL: AtomicU8 = AtomicU8::new(UNKNOWN);

    #[inline]
    fn level() -> u8 {
        let cached = LEVEL.load(Ordering::Relaxed);
        if cached != UNKNOWN {
            return cached;
        }

        // AVX2 gives 8-wide f32; FMA halves the instruction count again. Both
        // are required — AVX2 alone still helps, but the FMA path is the one
        // that gets us near peak FLOPs.
        let detected = if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            AVX2
        } else {
            SCALAR
        };
        LEVEL.store(detected, Ordering::Relaxed);
        detected
    }

    pub fn name() -> &'static str {
        if level() == AVX2 { "avx2" } else { "scalar" }
    }

    #[inline]
    pub fn dot(a: &[f32], b: &[f32]) -> f32 {
        if level() == AVX2 {
            // SAFETY: guarded by the runtime AVX2+FMA check above.
            unsafe { avx2_dot(a, b) }
        } else {
            super::scalar_dot(a, b)
        }
    }

    #[inline]
    pub fn l2_sq(a: &[f32], b: &[f32]) -> f32 {
        if level() == AVX2 {
            // SAFETY: guarded by the runtime AVX2+FMA check above.
            unsafe { avx2_l2_sq(a, b) }
        } else {
            super::scalar_l2_sq(a, b)
        }
    }

    #[inline]
    pub fn norm_sq(a: &[f32]) -> f32 {
        if level() == AVX2 {
            // SAFETY: guarded by the runtime AVX2+FMA check above.
            unsafe { avx2_norm_sq(a) }
        } else {
            super::scalar_norm_sq(a)
        }
    }

    #[inline]
    pub fn dot_1x4(q: &[f32], v0: &[f32], v1: &[f32], v2: &[f32], v3: &[f32]) -> [f32; 4] {
        if level() == AVX2 {
            // SAFETY: guarded by the runtime AVX2+FMA check above.
            unsafe { avx2_dot_1x4(q, v0, v1, v2, v3) }
        } else {
            super::scalar_dot_1x4(q, v0, v1, v2, v3)
        }
    }

    #[inline]
    pub fn l2_sq_1x4(q: &[f32], v0: &[f32], v1: &[f32], v2: &[f32], v3: &[f32]) -> [f32; 4] {
        if level() == AVX2 {
            // SAFETY: guarded by the runtime AVX2+FMA check above.
            unsafe { avx2_l2_sq_1x4(q, v0, v1, v2, v3) }
        } else {
            super::scalar_l2_sq_1x4(q, v0, v1, v2, v3)
        }
    }

    #[inline]
    pub fn sq8_dot(q: &[i16], v: &[i8]) -> i32 {
        if level() == AVX2 {
            // SAFETY: guarded by the runtime AVX2+FMA check above.
            unsafe { avx2_sq8_dot(q, v) }
        } else {
            super::scalar_sq8_dot(q, v)
        }
    }

    #[inline]
    pub fn sq8_dot_1x4(q: &[i16], v0: &[i8], v1: &[i8], v2: &[i8], v3: &[i8]) -> [i32; 4] {
        if level() == AVX2 {
            // SAFETY: guarded by the runtime AVX2+FMA check above.
            unsafe { avx2_sq8_dot_1x4(q, v0, v1, v2, v3) }
        } else {
            super::scalar_sq8_dot_1x4(q, v0, v1, v2, v3)
        }
    }

    // -----------------------------------------------------------------
    // Safe wrappers around the intrinsics.
    //
    // Rust 2024 turned `unsafe_op_in_unsafe_fn` into a lint, and this crate
    // denies warnings in CI. Rather than sprinkling `unsafe {}` through the
    // kernels — which would bury the actual vector logic in noise and make it
    // easy to lose track of which pointer arithmetic is justified — each
    // intrinsic gets a `#[inline]` safe wrapper holding exactly one `unsafe`
    // block. The kernels below are then ordinary safe Rust, and the safety
    // argument lives in one place per operation.
    //
    // The wrappers are `#[target_feature(enable = "avx2")]`, so they are only
    // callable from a context that already enabled AVX2. Callers reach them
    // exclusively through `level() == AVX2`, and a `#[target_feature]` fn may
    // only call another of the same feature set, so the guarantee propagates
    // through the type system rather than by convention. Calling one when the
    // CPU lacks AVX2 would be UB, which is why `level()` is the only gate.
    // -----------------------------------------------------------------

    #[inline]
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn loadu(ptr: *const f32) -> std::arch::x86_64::__m256 {
        // SAFETY: caller guarantees 8 readable f32 at `ptr`. This is the single
        // place that assumption is expressed.
        unsafe { std::arch::x86_64::_mm256_loadu_ps(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn fmadd(
        a: std::arch::x86_64::__m256,
        b: std::arch::x86_64::__m256,
        c: std::arch::x86_64::__m256,
    ) -> std::arch::x86_64::__m256 {
        // SAFETY: pure register arithmetic; `fma` is enabled by the attribute.
        std::arch::x86_64::_mm256_fmadd_ps(a, b, c)
    }

    #[inline]
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn sub(
        a: std::arch::x86_64::__m256,
        b: std::arch::x86_64::__m256,
    ) -> std::arch::x86_64::__m256 {
        // SAFETY: pure register arithmetic.
        std::arch::x86_64::_mm256_sub_ps(a, b)
    }

    #[inline]
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn add(
        a: std::arch::x86_64::__m256,
        b: std::arch::x86_64::__m256,
    ) -> std::arch::x86_64::__m256 {
        // SAFETY: pure register arithmetic.
        std::arch::x86_64::_mm256_add_ps(a, b)
    }

    #[inline]
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn zero() -> std::arch::x86_64::__m256 {
        // SAFETY: `setzero_ps` has no preconditions.
        std::arch::x86_64::_mm256_setzero_ps()
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn avx2_dot(a: &[f32], b: &[f32]) -> f32 {
        // SAFETY: every call below is to a `#[target_feature(enable = "avx2")]`
        // helper reached only from a context that enabled AVX2, and every load
        // reads within a chunk proven to hold 32 f32.
        unsafe {
            let len = a.len().min(b.len());
            let mut acc0 = zero();
            let mut acc1 = zero();
            let mut acc2 = zero();
            let mut acc3 = zero();

            let (chunks, a_rest) = a[..len].as_chunks::<32>();
            let (b_chunks, b_rest) = b[..len].as_chunks::<32>();

            for (x, y) in chunks.iter().zip(b_chunks) {
                let xp = x.as_ptr();
                let yp = y.as_ptr();

                acc0 = fmadd(loadu(xp), loadu(yp), acc0);
                acc1 = fmadd(loadu(xp.add(8)), loadu(yp.add(8)), acc1);
                acc2 = fmadd(loadu(xp.add(16)), loadu(yp.add(16)), acc2);
                acc3 = fmadd(loadu(xp.add(24)), loadu(yp.add(24)), acc3);
            }

            let combined = add(add(acc0, acc1), add(acc2, acc3));
            let mut total = hsum_ps(combined);
            for (x, y) in a_rest.iter().zip(b_rest) {
                total += x * y;
            }
            total
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn avx2_l2_sq(a: &[f32], b: &[f32]) -> f32 {
        // SAFETY: as in `avx2_dot` — AVX2-enabled context, reads within a
        // proven 32-element chunk.
        unsafe {
            let len = a.len().min(b.len());
            let mut acc0 = zero();
            let mut acc1 = zero();
            let mut acc2 = zero();
            let mut acc3 = zero();

            let (chunks, a_rest) = a[..len].as_chunks::<32>();
            let (b_chunks, b_rest) = b[..len].as_chunks::<32>();

            for (x, y) in chunks.iter().zip(b_chunks) {
                let xp = x.as_ptr();
                let yp = y.as_ptr();

                // Written out rather than looped over a `(index, offset)` table:
                // the table version needed a `match` to pick the accumulator on
                // each iteration, which defeats the whole point of having four
                // independent accumulators — the compiler could not keep them in
                // registers.
                let d0 = sub(loadu(xp), loadu(yp));
                acc0 = fmadd(d0, d0, acc0);

                let d1 = sub(loadu(xp.add(8)), loadu(yp.add(8)));
                acc1 = fmadd(d1, d1, acc1);

                let d2 = sub(loadu(xp.add(16)), loadu(yp.add(16)));
                acc2 = fmadd(d2, d2, acc2);

                let d3 = sub(loadu(xp.add(24)), loadu(yp.add(24)));
                acc3 = fmadd(d3, d3, acc3);
            }

            let combined = add(add(acc0, acc1), add(acc2, acc3));
            let mut total = hsum_ps(combined);
            for (x, y) in a_rest.iter().zip(b_rest) {
                let d = x - y;
                total += d * d;
            }
            total
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn avx2_norm_sq(a: &[f32]) -> f32 {
        // SAFETY: AVX2-enabled context, reads within a proven 32-element chunk.
        unsafe {
            let mut acc0 = zero();
            let mut acc1 = zero();
            let mut acc2 = zero();
            let mut acc3 = zero();

            let (chunks, rest) = a.as_chunks::<32>();
            for x in chunks {
                let xp = x.as_ptr();

                let v0 = loadu(xp);
                acc0 = fmadd(v0, v0, acc0);
                let v1 = loadu(xp.add(8));
                acc1 = fmadd(v1, v1, acc1);
                let v2 = loadu(xp.add(16));
                acc2 = fmadd(v2, v2, acc2);
                let v3 = loadu(xp.add(24));
                acc3 = fmadd(v3, v3, acc3);
            }

            let combined = add(add(acc0, acc1), add(acc2, acc3));
            let mut total = hsum_ps(combined);
            for &x in rest {
                total += x * x;
            }
            total
        }
    }

    /// Horizontal sum of eight lanes: fold 256→128, then 128→scalar.
    #[inline]
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn hsum_ps(v: std::arch::x86_64::__m256) -> f32 {
        use std::arch::x86_64::*;

        // SAFETY: pure register shuffles and adds.
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let sum128 = _mm_add_ps(hi, lo);
        let shuf = _mm_movehdup_ps(sum128);
        let sums = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_movehl_ps(sums, sums);
        let total = _mm_add_ss(sums, shuf2);
        _mm_cvtss_f32(total)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum_epi32(v: std::arch::x86_64::__m256i) -> i32 {
        use std::arch::x86_64::*;

        let hi = _mm256_extracti128_si256(v, 1);
        let lo = _mm256_castsi256_si128(v);
        let sum128 = _mm_add_epi32(lo, hi);
        let shuf = _mm_shuffle_epi32(sum128, 0b01_00_11_10);
        let sum64 = _mm_add_epi32(sum128, shuf);
        let shuf2 = _mm_shuffle_epi32(sum64, 0b00_00_00_01);
        let total = _mm_add_epi32(sum64, shuf2);
        _mm_cvtsi128_si32(total)
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn avx2_dot_1x4(q: &[f32], v0: &[f32], v1: &[f32], v2: &[f32], v3: &[f32]) -> [f32; 4] {
        unsafe {
            if v0.len() != v1.len() || v1.len() != v2.len() || v2.len() != v3.len() {
                return [
                    avx2_dot(q, v0),
                    avx2_dot(q, v1),
                    avx2_dot(q, v2),
                    avx2_dot(q, v3),
                ];
            }
            let len = q.len().min(v0.len());
            let mut acc0 = zero();
            let mut acc1 = zero();
            let mut acc2 = zero();
            let mut acc3 = zero();

            let (q_chunks, q_rest) = q[..len].as_chunks::<8>();
            let (c0, r0) = v0[..len].as_chunks::<8>();
            let (c1, r1) = v1[..len].as_chunks::<8>();
            let (c2, r2) = v2[..len].as_chunks::<8>();
            let (c3, r3) = v3[..len].as_chunks::<8>();

            for i in 0..q_chunks.len() {
                let qv = loadu(q_chunks[i].as_ptr());
                acc0 = fmadd(qv, loadu(c0[i].as_ptr()), acc0);
                acc1 = fmadd(qv, loadu(c1[i].as_ptr()), acc1);
                acc2 = fmadd(qv, loadu(c2[i].as_ptr()), acc2);
                acc3 = fmadd(qv, loadu(c3[i].as_ptr()), acc3);
            }

            let mut out = [hsum_ps(acc0), hsum_ps(acc1), hsum_ps(acc2), hsum_ps(acc3)];
            for i in 0..q_rest.len() {
                let qv = q_rest[i];
                out[0] += qv * r0[i];
                out[1] += qv * r1[i];
                out[2] += qv * r2[i];
                out[3] += qv * r3[i];
            }
            out
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn avx2_l2_sq_1x4(
        q: &[f32],
        v0: &[f32],
        v1: &[f32],
        v2: &[f32],
        v3: &[f32],
    ) -> [f32; 4] {
        unsafe {
            if v0.len() != v1.len() || v1.len() != v2.len() || v2.len() != v3.len() {
                return [
                    avx2_l2_sq(q, v0),
                    avx2_l2_sq(q, v1),
                    avx2_l2_sq(q, v2),
                    avx2_l2_sq(q, v3),
                ];
            }
            let len = q.len().min(v0.len());
            let mut acc0 = zero();
            let mut acc1 = zero();
            let mut acc2 = zero();
            let mut acc3 = zero();

            let (q_chunks, q_rest) = q[..len].as_chunks::<8>();
            let (c0, r0) = v0[..len].as_chunks::<8>();
            let (c1, r1) = v1[..len].as_chunks::<8>();
            let (c2, r2) = v2[..len].as_chunks::<8>();
            let (c3, r3) = v3[..len].as_chunks::<8>();

            for i in 0..q_chunks.len() {
                let qv = loadu(q_chunks[i].as_ptr());
                let d0 = sub(qv, loadu(c0[i].as_ptr()));
                acc0 = fmadd(d0, d0, acc0);
                let d1 = sub(qv, loadu(c1[i].as_ptr()));
                acc1 = fmadd(d1, d1, acc1);
                let d2 = sub(qv, loadu(c2[i].as_ptr()));
                acc2 = fmadd(d2, d2, acc2);
                let d3 = sub(qv, loadu(c3[i].as_ptr()));
                acc3 = fmadd(d3, d3, acc3);
            }

            let mut out = [hsum_ps(acc0), hsum_ps(acc1), hsum_ps(acc2), hsum_ps(acc3)];
            for i in 0..q_rest.len() {
                let qv = q_rest[i];
                let d0 = qv - r0[i];
                let d1 = qv - r1[i];
                let d2 = qv - r2[i];
                let d3 = qv - r3[i];
                out[0] += d0 * d0;
                out[1] += d1 * d1;
                out[2] += d2 * d2;
                out[3] += d3 * d3;
            }
            out
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn avx2_sq8_dot(q: &[i16], v: &[i8]) -> i32 {
        use std::arch::x86_64::*;

        unsafe {
            let len = q.len().min(v.len());
            let mut acc0 = _mm256_setzero_si256();
            let mut acc1 = _mm256_setzero_si256();

            let (q_chunks, q_rest) = q[..len].as_chunks::<32>();
            let (v_chunks, v_rest) = v[..len].as_chunks::<32>();

            for (qc, vc) in q_chunks.iter().zip(v_chunks) {
                let q0 = _mm256_loadu_si256(qc.as_ptr() as *const __m256i);
                let v0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(vc.as_ptr() as *const __m128i));
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(q0, v0));

                let q1 = _mm256_loadu_si256(qc.as_ptr().add(16) as *const __m256i);
                let v1 =
                    _mm256_cvtepi8_epi16(_mm_loadu_si128(vc.as_ptr().add(16) as *const __m128i));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(q1, v1));
            }

            let mut total = hsum_epi32(_mm256_add_epi32(acc0, acc1));
            for (&x, &y) in q_rest.iter().zip(v_rest) {
                total = total.wrapping_add((x as i32) * (y as i32));
            }
            total
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn avx2_sq8_dot_1x4(q: &[i16], v0: &[i8], v1: &[i8], v2: &[i8], v3: &[i8]) -> [i32; 4] {
        use std::arch::x86_64::*;

        unsafe {
            if v0.len() != v1.len() || v1.len() != v2.len() || v2.len() != v3.len() {
                return [
                    avx2_sq8_dot(q, v0),
                    avx2_sq8_dot(q, v1),
                    avx2_sq8_dot(q, v2),
                    avx2_sq8_dot(q, v3),
                ];
            }
            let len = q.len().min(v0.len());
            let mut acc0 = _mm256_setzero_si256();
            let mut acc1 = _mm256_setzero_si256();
            let mut acc2 = _mm256_setzero_si256();
            let mut acc3 = _mm256_setzero_si256();

            let (q_chunks, q_rest) = q[..len].as_chunks::<16>();
            let (c0, r0) = v0[..len].as_chunks::<16>();
            let (c1, r1) = v1[..len].as_chunks::<16>();
            let (c2, r2) = v2[..len].as_chunks::<16>();
            let (c3, r3) = v3[..len].as_chunks::<16>();

            for i in 0..q_chunks.len() {
                let qv = _mm256_loadu_si256(q_chunks[i].as_ptr() as *const __m256i);

                let b0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(c0[i].as_ptr() as *const __m128i));
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(qv, b0));

                let b1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(c1[i].as_ptr() as *const __m128i));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(qv, b1));

                let b2 = _mm256_cvtepi8_epi16(_mm_loadu_si128(c2[i].as_ptr() as *const __m128i));
                acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(qv, b2));

                let b3 = _mm256_cvtepi8_epi16(_mm_loadu_si128(c3[i].as_ptr() as *const __m128i));
                acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(qv, b3));
            }

            let mut out = [
                hsum_epi32(acc0),
                hsum_epi32(acc1),
                hsum_epi32(acc2),
                hsum_epi32(acc3),
            ];
            for i in 0..q_rest.len() {
                let qv = q_rest[i] as i32;
                out[0] = out[0].wrapping_add(qv * (r0[i] as i32));
                out[1] = out[1].wrapping_add(qv * (r1[i] as i32));
                out[2] = out[2].wrapping_add(qv * (r2[i] as i32));
                out[3] = out[3].wrapping_add(qv * (r3[i] as i32));
            }
            out
        }
    }
}

// ---------------------------------------------------------------------------
// aarch64: NEON (mandatory on the architecture, so no runtime check needed)
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "aarch64", not(target_arch = "wasm32")))]
mod imp {
    use core::arch::aarch64::*;

    pub fn name() -> &'static str {
        "neon"
    }

    #[inline]
    fn hadd(v: float32x4_t) -> f32 {
        // SAFETY: pure register arithmetic, no memory access.
        unsafe {
            let pair = vpaddq_f32(v, v);
            let quad = vpaddq_f32(pair, pair);
            vgetq_lane_f32::<0>(quad)
        }
    }

    #[inline]
    pub fn dot(a: &[f32], b: &[f32]) -> f32 {
        let len = a.len().min(b.len());
        let mut acc0 = unsafe { vdupq_n_f32(0.0) };
        let mut acc1 = unsafe { vdupq_n_f32(0.0) };
        let mut acc2 = unsafe { vdupq_n_f32(0.0) };
        let mut acc3 = unsafe { vdupq_n_f32(0.0) };

        let (chunks, a_rest) = a[..len].as_chunks::<16>();
        let (b_chunks, b_rest) = b[..len].as_chunks::<16>();

        for (x, y) in chunks.iter().zip(b_chunks) {
            // SAFETY: 16 f32 = 64 bytes available in each chunk.
            unsafe {
                acc0 = vfmaq_f32(acc0, vld1q_f32(x.as_ptr()), vld1q_f32(y.as_ptr()));
                acc1 = vfmaq_f32(
                    acc1,
                    vld1q_f32(x.as_ptr().add(4)),
                    vld1q_f32(y.as_ptr().add(4)),
                );
                acc2 = vfmaq_f32(
                    acc2,
                    vld1q_f32(x.as_ptr().add(8)),
                    vld1q_f32(y.as_ptr().add(8)),
                );
                acc3 = vfmaq_f32(
                    acc3,
                    vld1q_f32(x.as_ptr().add(12)),
                    vld1q_f32(y.as_ptr().add(12)),
                );
            }
        }

        // SAFETY: register arithmetic only.
        let mut total = unsafe { hadd(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3))) };
        for (x, y) in a_rest.iter().zip(b_rest) {
            total += x * y;
        }
        total
    }

    #[inline]
    pub fn l2_sq(a: &[f32], b: &[f32]) -> f32 {
        let len = a.len().min(b.len());
        let mut acc0 = unsafe { vdupq_n_f32(0.0) };
        let mut acc1 = unsafe { vdupq_n_f32(0.0) };
        let mut acc2 = unsafe { vdupq_n_f32(0.0) };
        let mut acc3 = unsafe { vdupq_n_f32(0.0) };

        let (chunks, a_rest) = a[..len].as_chunks::<16>();
        let (b_chunks, b_rest) = b[..len].as_chunks::<16>();

        for (x, y) in chunks.iter().zip(b_chunks) {
            // SAFETY: 16 f32 = 64 bytes available in each chunk.
            unsafe {
                let d0 = vsubq_f32(vld1q_f32(x.as_ptr()), vld1q_f32(y.as_ptr()));
                acc0 = vfmaq_f32(acc0, d0, d0);
                let d1 = vsubq_f32(vld1q_f32(x.as_ptr().add(4)), vld1q_f32(y.as_ptr().add(4)));
                acc1 = vfmaq_f32(acc1, d1, d1);
                let d2 = vsubq_f32(vld1q_f32(x.as_ptr().add(8)), vld1q_f32(y.as_ptr().add(8)));
                acc2 = vfmaq_f32(acc2, d2, d2);
                let d3 = vsubq_f32(vld1q_f32(x.as_ptr().add(12)), vld1q_f32(y.as_ptr().add(12)));
                acc3 = vfmaq_f32(acc3, d3, d3);
            }
        }

        // SAFETY: register arithmetic only.
        let mut total = unsafe { hadd(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3))) };
        for (x, y) in a_rest.iter().zip(b_rest) {
            let d = x - y;
            total += d * d;
        }
        total
    }

    #[inline]
    pub fn norm_sq(a: &[f32]) -> f32 {
        let mut acc0 = unsafe { vdupq_n_f32(0.0) };
        let mut acc1 = unsafe { vdupq_n_f32(0.0) };
        let mut acc2 = unsafe { vdupq_n_f32(0.0) };
        let mut acc3 = unsafe { vdupq_n_f32(0.0) };

        let (chunks, rest) = a.as_chunks::<16>();
        for x in chunks {
            // SAFETY: 16 f32 = 64 bytes available in this chunk.
            unsafe {
                let v0 = vld1q_f32(x.as_ptr());
                acc0 = vfmaq_f32(acc0, v0, v0);
                let v1 = vld1q_f32(x.as_ptr().add(4));
                acc1 = vfmaq_f32(acc1, v1, v1);
                let v2 = vld1q_f32(x.as_ptr().add(8));
                acc2 = vfmaq_f32(acc2, v2, v2);
                let v3 = vld1q_f32(x.as_ptr().add(12));
                acc3 = vfmaq_f32(acc3, v3, v3);
            }
        }

        // SAFETY: register arithmetic only.
        let mut total = unsafe { hadd(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3))) };
        for &x in rest {
            total += x * x;
        }
        total
    }

    #[inline]
    pub fn dot_1x4(q: &[f32], v0: &[f32], v1: &[f32], v2: &[f32], v3: &[f32]) -> [f32; 4] {
        if v0.len() != v1.len() || v1.len() != v2.len() || v2.len() != v3.len() {
            return [dot(q, v0), dot(q, v1), dot(q, v2), dot(q, v3)];
        }
        let len = q.len().min(v0.len());
        let mut acc0 = unsafe { vdupq_n_f32(0.0) };
        let mut acc1 = unsafe { vdupq_n_f32(0.0) };
        let mut acc2 = unsafe { vdupq_n_f32(0.0) };
        let mut acc3 = unsafe { vdupq_n_f32(0.0) };

        let (q_chunks, q_rest) = q[..len].as_chunks::<4>();
        let (c0, r0) = v0[..len].as_chunks::<4>();
        let (c1, r1) = v1[..len].as_chunks::<4>();
        let (c2, r2) = v2[..len].as_chunks::<4>();
        let (c3, r3) = v3[..len].as_chunks::<4>();

        for i in 0..q_chunks.len() {
            // SAFETY: each chunk holds 4 f32.
            unsafe {
                let qv = vld1q_f32(q_chunks[i].as_ptr());
                acc0 = vfmaq_f32(acc0, qv, vld1q_f32(c0[i].as_ptr()));
                acc1 = vfmaq_f32(acc1, qv, vld1q_f32(c1[i].as_ptr()));
                acc2 = vfmaq_f32(acc2, qv, vld1q_f32(c2[i].as_ptr()));
                acc3 = vfmaq_f32(acc3, qv, vld1q_f32(c3[i].as_ptr()));
            }
        }

        let mut out = [hadd(acc0), hadd(acc1), hadd(acc2), hadd(acc3)];
        for i in 0..q_rest.len() {
            let qv = q_rest[i];
            out[0] += qv * r0[i];
            out[1] += qv * r1[i];
            out[2] += qv * r2[i];
            out[3] += qv * r3[i];
        }
        out
    }

    #[inline]
    pub fn l2_sq_1x4(q: &[f32], v0: &[f32], v1: &[f32], v2: &[f32], v3: &[f32]) -> [f32; 4] {
        if v0.len() != v1.len() || v1.len() != v2.len() || v2.len() != v3.len() {
            return [l2_sq(q, v0), l2_sq(q, v1), l2_sq(q, v2), l2_sq(q, v3)];
        }
        let len = q.len().min(v0.len());
        let mut acc0 = unsafe { vdupq_n_f32(0.0) };
        let mut acc1 = unsafe { vdupq_n_f32(0.0) };
        let mut acc2 = unsafe { vdupq_n_f32(0.0) };
        let mut acc3 = unsafe { vdupq_n_f32(0.0) };

        let (q_chunks, q_rest) = q[..len].as_chunks::<4>();
        let (c0, r0) = v0[..len].as_chunks::<4>();
        let (c1, r1) = v1[..len].as_chunks::<4>();
        let (c2, r2) = v2[..len].as_chunks::<4>();
        let (c3, r3) = v3[..len].as_chunks::<4>();

        for i in 0..q_chunks.len() {
            // SAFETY: each chunk holds 4 f32.
            unsafe {
                let qv = vld1q_f32(q_chunks[i].as_ptr());
                let d0 = vsubq_f32(qv, vld1q_f32(c0[i].as_ptr()));
                acc0 = vfmaq_f32(acc0, d0, d0);
                let d1 = vsubq_f32(qv, vld1q_f32(c1[i].as_ptr()));
                acc1 = vfmaq_f32(acc1, d1, d1);
                let d2 = vsubq_f32(qv, vld1q_f32(c2[i].as_ptr()));
                acc2 = vfmaq_f32(acc2, d2, d2);
                let d3 = vsubq_f32(qv, vld1q_f32(c3[i].as_ptr()));
                acc3 = vfmaq_f32(acc3, d3, d3);
            }
        }

        let mut out = [hadd(acc0), hadd(acc1), hadd(acc2), hadd(acc3)];
        for i in 0..q_rest.len() {
            let qv = q_rest[i];
            let d0 = qv - r0[i];
            let d1 = qv - r1[i];
            let d2 = qv - r2[i];
            let d3 = qv - r3[i];
            out[0] += d0 * d0;
            out[1] += d1 * d1;
            out[2] += d2 * d2;
            out[3] += d3 * d3;
        }
        out
    }

    #[inline]
    pub fn sq8_dot(q: &[i16], v: &[i8]) -> i32 {
        let len = q.len().min(v.len());
        let mut acc0 = unsafe { vdupq_n_s32(0) };
        let mut acc1 = unsafe { vdupq_n_s32(0) };

        let (q_chunks, q_rest) = q[..len].as_chunks::<16>();
        let (v_chunks, v_rest) = v[..len].as_chunks::<16>();

        for (qc, vc) in q_chunks.iter().zip(v_chunks) {
            // SAFETY: `qc` has 16 i16, `vc` has 16 i8.
            unsafe {
                let vb = vld1q_s8(vc.as_ptr());
                let v_lo = vmovl_s8(vget_low_s8(vb));
                let v_hi = vmovl_high_s8(vb);
                let q_lo = vld1q_s16(qc.as_ptr());
                let q_hi = vld1q_s16(qc.as_ptr().add(8));

                acc0 = vmlal_s16(acc0, vget_low_s16(q_lo), vget_low_s16(v_lo));
                acc0 = vmlal_high_s16(acc0, q_lo, v_lo);
                acc1 = vmlal_s16(acc1, vget_low_s16(q_hi), vget_low_s16(v_hi));
                acc1 = vmlal_high_s16(acc1, q_hi, v_hi);
            }
        }

        // SAFETY: register arithmetic only.
        let mut total = unsafe { vaddvq_s32(vaddq_s32(acc0, acc1)) };
        for (&x, &y) in q_rest.iter().zip(v_rest) {
            total = total.wrapping_add((x as i32) * (y as i32));
        }
        total
    }

    #[inline]
    pub fn sq8_dot_1x4(q: &[i16], v0: &[i8], v1: &[i8], v2: &[i8], v3: &[i8]) -> [i32; 4] {
        if v0.len() != v1.len() || v1.len() != v2.len() || v2.len() != v3.len() {
            return [
                sq8_dot(q, v0),
                sq8_dot(q, v1),
                sq8_dot(q, v2),
                sq8_dot(q, v3),
            ];
        }
        let len = q.len().min(v0.len());
        let mut acc0 = unsafe { vdupq_n_s32(0) };
        let mut acc1 = unsafe { vdupq_n_s32(0) };
        let mut acc2 = unsafe { vdupq_n_s32(0) };
        let mut acc3 = unsafe { vdupq_n_s32(0) };

        let (q_chunks, q_rest) = q[..len].as_chunks::<16>();
        let (c0, r0) = v0[..len].as_chunks::<16>();
        let (c1, r1) = v1[..len].as_chunks::<16>();
        let (c2, r2) = v2[..len].as_chunks::<16>();
        let (c3, r3) = v3[..len].as_chunks::<16>();

        for i in 0..q_chunks.len() {
            // SAFETY: each chunk holds 16 elements.
            unsafe {
                let q_lo = vld1q_s16(q_chunks[i].as_ptr());
                let q_hi = vld1q_s16(q_chunks[i].as_ptr().add(8));
                let q_lo_low = vget_low_s16(q_lo);
                let q_hi_low = vget_low_s16(q_hi);

                let b0 = vld1q_s8(c0[i].as_ptr());
                let b0_lo = vmovl_s8(vget_low_s8(b0));
                let b0_hi = vmovl_high_s8(b0);
                acc0 = vmlal_s16(acc0, q_lo_low, vget_low_s16(b0_lo));
                acc0 = vmlal_high_s16(acc0, q_lo, b0_lo);
                acc0 = vmlal_s16(acc0, q_hi_low, vget_low_s16(b0_hi));
                acc0 = vmlal_high_s16(acc0, q_hi, b0_hi);

                let b1 = vld1q_s8(c1[i].as_ptr());
                let b1_lo = vmovl_s8(vget_low_s8(b1));
                let b1_hi = vmovl_high_s8(b1);
                acc1 = vmlal_s16(acc1, q_lo_low, vget_low_s16(b1_lo));
                acc1 = vmlal_high_s16(acc1, q_lo, b1_lo);
                acc1 = vmlal_s16(acc1, q_hi_low, vget_low_s16(b1_hi));
                acc1 = vmlal_high_s16(acc1, q_hi, b1_hi);

                let b2 = vld1q_s8(c2[i].as_ptr());
                let b2_lo = vmovl_s8(vget_low_s8(b2));
                let b2_hi = vmovl_high_s8(b2);
                acc2 = vmlal_s16(acc2, q_lo_low, vget_low_s16(b2_lo));
                acc2 = vmlal_high_s16(acc2, q_lo, b2_lo);
                acc2 = vmlal_s16(acc2, q_hi_low, vget_low_s16(b2_hi));
                acc2 = vmlal_high_s16(acc2, q_hi, b2_hi);

                let b3 = vld1q_s8(c3[i].as_ptr());
                let b3_lo = vmovl_s8(vget_low_s8(b3));
                let b3_hi = vmovl_high_s8(b3);
                acc3 = vmlal_s16(acc3, q_lo_low, vget_low_s16(b3_lo));
                acc3 = vmlal_high_s16(acc3, q_lo, b3_lo);
                acc3 = vmlal_s16(acc3, q_hi_low, vget_low_s16(b3_hi));
                acc3 = vmlal_high_s16(acc3, q_hi, b3_hi);
            }
        }

        // SAFETY: register arithmetic only.
        let mut out = unsafe {
            [
                vaddvq_s32(acc0),
                vaddvq_s32(acc1),
                vaddvq_s32(acc2),
                vaddvq_s32(acc3),
            ]
        };
        for i in 0..q_rest.len() {
            let qv = q_rest[i] as i32;
            out[0] = out[0].wrapping_add(qv * (r0[i] as i32));
            out[1] = out[1].wrapping_add(qv * (r1[i] as i32));
            out[2] = out[2].wrapping_add(qv * (r2[i] as i32));
            out[3] = out[3].wrapping_add(qv * (r3[i] as i32));
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Generic scalar fallback (covers wasm32 without simd128, and everything else)
// ---------------------------------------------------------------------------

#[cfg(not(any(
    all(target_arch = "wasm32", target_feature = "simd128"),
    all(target_arch = "x86_64", not(target_arch = "wasm32")),
    all(target_arch = "aarch64", not(target_arch = "wasm32")),
)))]
mod imp {
    pub fn name() -> &'static str {
        "scalar"
    }

    #[inline]
    pub fn dot(a: &[f32], b: &[f32]) -> f32 {
        super::scalar_dot(a, b)
    }

    #[inline]
    pub fn l2_sq(a: &[f32], b: &[f32]) -> f32 {
        super::scalar_l2_sq(a, b)
    }

    #[inline]
    pub fn norm_sq(a: &[f32]) -> f32 {
        super::scalar_norm_sq(a)
    }

    #[inline]
    pub fn dot_1x4(q: &[f32], v0: &[f32], v1: &[f32], v2: &[f32], v3: &[f32]) -> [f32; 4] {
        super::scalar_dot_1x4(q, v0, v1, v2, v3)
    }

    #[inline]
    pub fn l2_sq_1x4(q: &[f32], v0: &[f32], v1: &[f32], v2: &[f32], v3: &[f32]) -> [f32; 4] {
        super::scalar_l2_sq_1x4(q, v0, v1, v2, v3)
    }

    #[inline]
    pub fn sq8_dot(q: &[i16], v: &[i8]) -> i32 {
        super::scalar_sq8_dot(q, v)
    }

    #[inline]
    pub fn sq8_dot_1x4(q: &[i16], v0: &[i8], v1: &[i8], v2: &[i8], v3: &[i8]) -> [i32; 4] {
        super::scalar_sq8_dot_1x4(q, v0, v1, v2, v3)
    }
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Dot product of `a` and `b`, stopping at the shorter of the two.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    imp::dot(a, b)
}

/// Batched 1×4 dot product: `[dot(q, v0), dot(q, v1), dot(q, v2), dot(q, v3)]`.
/// Keeps `q` in SIMD registers across all four rows.
#[inline]
pub fn dot_1x4(q: &[f32], v0: &[f32], v1: &[f32], v2: &[f32], v3: &[f32]) -> [f32; 4] {
    imp::dot_1x4(q, v0, v1, v2, v3)
}

/// Squared Euclidean distance, `sum((a_i - b_i)^2)`.
///
/// Used instead of the old `|a|^2 + |b|^2 - 2·a·b` expansion. That form has
/// two problems: it loses precision through cancellation when `a ≈ b` (exactly
/// the case that matters for a nearest-neighbour search), and it overflows to
/// `inf`/`NaN` for large-magnitude components such as `f32::MAX`. The direct
/// form costs one extra subtract per element and is immune to both.
#[inline]
pub fn l2_sq(a: &[f32], b: &[f32]) -> f32 {
    imp::l2_sq(a, b)
}

/// Batched 1×4 squared Euclidean distance.
#[inline]
pub fn l2_sq_1x4(q: &[f32], v0: &[f32], v1: &[f32], v2: &[f32], v3: &[f32]) -> [f32; 4] {
    imp::l2_sq_1x4(q, v0, v1, v2, v3)
}

/// `sum(v_i^2)`, i.e. the squared L2 norm.
#[inline]
pub fn norm_sq(v: &[f32]) -> f32 {
    imp::norm_sq(v)
}

/// Quantized SQ8 dot product: `sum((q[i] as i32) * (v[i] as i32))`.
#[inline]
pub fn sq8_dot(q: &[i16], v: &[i8]) -> i32 {
    imp::sq8_dot(q, v)
}

/// Batched 1×4 quantized SQ8 dot product.
#[inline]
pub fn sq8_dot_1x4(q: &[i16], v0: &[i8], v1: &[i8], v2: &[i8], v3: &[i8]) -> [i32; 4] {
    imp::sq8_dot_1x4(q, v0, v1, v2, v3)
}

/// Euclidean distance, `sqrt(l2_sq(a, b))`.
///
/// No `.max(0.0)` before the root: `l2_sq` is a sum of squares and cannot be
/// negative, and `f32::max` returns the *other* operand for a NaN — so the
/// clamp did nothing except turn a NaN distance into 0.0, a perfect match.
#[inline]
pub fn l2(a: &[f32], b: &[f32]) -> f32 {
    l2_sq(a, b).sqrt()
}

/// All three metrics in one call. `cache_a`/`cache_b` are the precomputed
/// `norm_sq` values from [`crate::engine::types::VectorStore::cache_attr`].
///
/// Returns the **score** to be minimised: smaller is closer, for every metric.
/// `DotProduct` is negated so a single ordering comparison works everywhere.
#[inline]
pub fn score(
    distance: crate::engine::types::Distance,
    a: &[f32],
    b: &[f32],
    cache_a: f32,
    cache_b: f32,
) -> f32 {
    match distance {
        crate::engine::types::Distance::Euclidean => l2(a, b),
        crate::engine::types::Distance::DotProduct => -dot(a, b),
        crate::engine::types::Distance::Cosine => {
            // Cache holds the squared norm, so the magnitude is its sqrt.
            let denom = cache_a.max(0.0).sqrt() * cache_b.max(0.0).sqrt();
            if denom.is_nan() || denom <= f32::MIN_POSITIVE {
                // A zero vector has no direction; treat everything as maximally
                // distant rather than producing a NaN that would poison the
                // ordering.
                1.0
            } else {
                let value = 1.0 - dot(a, b) / denom;
                // `inf / inf` when the norms overflow; `clamp` passes NaN
                // through, so it has to be caught first.
                if value.is_nan() {
                    1.0
                } else {
                    value.clamp(0.0, 2.0)
                }
            }
        }
    }
}

/// Scale `v` to unit length in place. A zero vector is left untouched rather
/// than being turned into NaNs.
///
/// The vector is first divided by its largest component, so the sum of squares
/// lies in `[1, len]` whatever the input magnitude. Squaring the raw values
/// overflowed to `inf` above about `1.8e19` per component — and `1 / inf`
/// then zeroed the vector — and underflowed to `0` below about `1e-23`, which
/// left the vector un-normalised.
pub fn normalize_in_place(v: &mut [f32]) {
    let largest = v.iter().fold(0.0f32, |acc, x| acc.max(x.abs()));
    if largest == 0.0 || !largest.is_finite() {
        return;
    }

    for value in v.iter_mut() {
        *value /= largest;
    }

    let magnitude = norm_sq(v).sqrt();
    if magnitude > 0.0 && magnitude.is_finite() {
        let inv = 1.0 / magnitude;
        for value in v.iter_mut() {
            *value *= inv;
        }
    }
}

/// Unit-length copy of `v`. Prefer [`normalize_in_place`] when you own the
/// buffer — this allocates.
pub fn normalize(v: &[f32]) -> Vec<f32> {
    let mut out = v.to_vec();
    normalize_in_place(&mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic xorshift so the tests do not need `getrandom` on wasm.
    fn pseudo(seed: u64, len: usize) -> Vec<f32> {
        let mut state = seed | 1;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                ((state >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            })
            .collect()
    }

    /// Every backend must agree with the scalar reference to within f32
    /// rounding. The tolerance scales with `len` because summation order
    /// differs; relative error grows like `sqrt(len) * eps`.
    fn assert_close(got: f32, want: f32, len: usize) {
        let tolerance = (len as f32).sqrt() * f32::EPSILON * want.abs().max(1.0) * 8.0;
        assert!(
            (got - want).abs() <= tolerance,
            "got {got}, want {want} (tol {tolerance})"
        );
    }

    #[test]
    fn matches_scalar_across_lengths() {
        // Lengths chosen to exercise every remainder path: 0..3 (no vector),
        // 4..7, 8..15, 16..31, and the aligned cases.
        for len in [
            0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 127, 1024,
        ] {
            let a = pseudo(0x1234_5678, len);
            let b = pseudo(0x9ABC_DEF0, len);

            assert_close(dot(&a, &b), scalar_dot(&a, &b), len.max(1));
            assert_close(l2_sq(&a, &b), scalar_l2_sq(&a, &b), len.max(1));
            assert_close(norm_sq(&a), scalar_norm_sq(&a), len.max(1));
        }
    }

    #[test]
    fn self_consistency() {
        let a = pseudo(7, 128);
        // l2_sq(v, v) == 0 exactly: the same subtraction in the same lanes
        // yields exact zero, which is the property the old expansion lost.
        assert_eq!(l2_sq(&a, &a), 0.0);
        assert_close(dot(&a, &a), norm_sq(&a), 128);
    }

    #[test]
    fn handles_extremes_without_nan() {
        let max = vec![f32::MAX; 16];
        let min = vec![f32::MIN; 16];
        let zero = vec![0.0f32; 16];

        // These all overflow to +inf (which is the mathematically right answer
        // for f32) but must never be NaN, which is what the old
        // `|a|^2 + |b|^2 - 2ab` form produced.
        assert!(!l2_sq(&max, &min).is_nan());
        assert_eq!(l2_sq(&max, &max), 0.0);
        assert_eq!(l2_sq(&zero, &zero), 0.0);
        assert!(!dot(&max, &max).is_nan());
    }

    #[test]
    fn degenerate_inputs_do_not_panic() {
        assert_eq!(dot(&[], &[]), 0.0);
        assert_eq!(l2_sq(&[], &[]), 0.0);
        assert_eq!(norm_sq(&[]), 0.0);
        // Mismatched lengths truncate to the shorter one instead of panicking.
        assert_eq!(dot(&[1.0, 2.0, 3.0], &[1.0]), 1.0);
        assert_eq!(l2_sq(&[1.0], &[]), 0.0);
    }

    #[test]
    fn normalize_handles_zero_vector() {
        let mut zero = vec![0.0f32; 8];
        normalize_in_place(&mut zero);
        assert!(zero.iter().all(|v| *v == 0.0));

        let mut v = vec![3.0f32, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        normalize_in_place(&mut v);
        assert_close(norm_sq(&v), 1.0, 8);
    }

    #[test]
    fn normalize_survives_extreme_magnitudes() {
        // REGRESSION: squaring 3e19 overflowed, `1 / inf` zeroed the vector,
        // and a Cosine row lost its direction entirely.
        let mut huge = vec![3e19f32, 4e19, 0.0, 0.0];
        normalize_in_place(&mut huge);
        assert_close(huge[0], 0.6, 4);
        assert_close(huge[1], 0.8, 4);

        // REGRESSION: squaring 1e-23 underflowed to 0 and the vector was left
        // as it was.
        let mut tiny = vec![3e-23f32, 4e-23, 0.0, 0.0];
        normalize_in_place(&mut tiny);
        assert_close(norm_sq(&tiny), 1.0, 4);
    }

    #[test]
    fn nan_distance_is_not_a_perfect_match() {
        // REGRESSION: `l2_sq(..).max(0.0)` mapped NaN to 0.0.
        let a = [f32::NAN, 0.0, 0.0, 0.0];
        let b = [0.0f32; 4];
        assert!(l2(&a, &b).is_nan());

        use crate::engine::types::Distance;
        let big = vec![2e19f32, 0.0, 0.0, 0.0];
        let s = score(Distance::Cosine, &big, &big, norm_sq(&big), norm_sq(&big));
        assert!(!s.is_nan());
    }

    #[test]
    fn backend_name_is_known() {
        assert!(["wasm-simd128", "avx2", "neon", "scalar"].contains(&backend_name()));
    }

    #[test]
    fn cosine_never_returns_nan() {
        use crate::engine::types::Distance;

        let zero = vec![0.0f32; 8];
        let other = vec![1.0f32; 8];
        let s = score(
            Distance::Cosine,
            &zero,
            &other,
            norm_sq(&zero),
            norm_sq(&other),
        );
        assert_eq!(s, 1.0);

        let s = score(
            Distance::Cosine,
            &other,
            &other,
            norm_sq(&other),
            norm_sq(&other),
        );
        assert_close(s, 0.0, 8);
    }

    #[test]
    fn dot_is_negated_for_ranking() {
        use crate::engine::types::Distance;
        let a = vec![1.0f32, 0.0, 0.0, 0.0];
        let b = vec![2.0f32, 0.0, 0.0, 0.0];
        let s = score(Distance::DotProduct, &a, &b, 0.0, 0.0);
        assert_eq!(s, -2.0);
    }

    #[test]
    fn batched_1x4_matches_scalar_across_lengths() {
        for len in [
            0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 127, 384, 1024,
        ] {
            let q = pseudo(0x1111_2222, len);
            let v0 = pseudo(0x3333_4444, len);
            let v1 = pseudo(0x5555_6666, len);
            let v2 = pseudo(0x7777_8888, len);
            let v3 = pseudo(0x9999_AAAA, len);

            let got_dot = dot_1x4(&q, &v0, &v1, &v2, &v3);
            let want_dot = scalar_dot_1x4(&q, &v0, &v1, &v2, &v3);
            let got_l2 = l2_sq_1x4(&q, &v0, &v1, &v2, &v3);
            let want_l2 = scalar_l2_sq_1x4(&q, &v0, &v1, &v2, &v3);

            for lane in 0..4 {
                assert_close(got_dot[lane], want_dot[lane], len.max(1));
                assert_close(got_l2[lane], want_l2[lane], len.max(1));
            }
        }
    }

    #[test]
    fn sq8_dot_and_1x4_are_exact_against_scalar() {
        fn pseudo_i16(seed: u64, len: usize) -> Vec<i16> {
            let mut state = seed | 1;
            (0..len)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    ((state >> 48) as i16) % 256 - 128
                })
                .collect()
        }

        fn pseudo_i8(seed: u64, len: usize) -> Vec<i8> {
            let mut state = seed | 1;
            (0..len)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    (state >> 56) as i8
                })
                .collect()
        }

        for len in [
            0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 127, 384, 1024,
        ] {
            let q = pseudo_i16(0xA1B2_C3D4, len);
            let v0 = pseudo_i8(0x1001, len);
            let v1 = pseudo_i8(0x2002, len);
            let v2 = pseudo_i8(0x3003, len);
            let v3 = pseudo_i8(0x4004, len);

            assert_eq!(sq8_dot(&q, &v0), scalar_sq8_dot(&q, &v0), "len={len}");
            assert_eq!(
                sq8_dot_1x4(&q, &v0, &v1, &v2, &v3),
                scalar_sq8_dot_1x4(&q, &v0, &v1, &v2, &v3),
                "1x4 len={len}"
            );
        }

        // Extremes: full i8 range (-128..=127) with wide i16 values.
        let q_ext = vec![
            -1000i16, 1000, -127, 127, 300, -300, 0, 1, -1, 512, -512, 255, -255, 128, -128, 42,
            -99,
        ];
        let v_ext = vec![
            -128i8, 127, -128, 127, -1, 1, 127, -128, 127, -128, 127, -128, 127, -128, 127, -128,
            127,
        ];
        assert_eq!(sq8_dot(&q_ext, &v_ext), scalar_sq8_dot(&q_ext, &v_ext));
        assert_eq!(
            sq8_dot_1x4(&q_ext, &v_ext, &v_ext, &v_ext, &v_ext),
            scalar_sq8_dot_1x4(&q_ext, &v_ext, &v_ext, &v_ext, &v_ext)
        );
    }
}
