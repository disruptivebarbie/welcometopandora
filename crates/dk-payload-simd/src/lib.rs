//! CPU payload kernels shared by condensation, symbolic sparse prompts and the
//! notebook. Portable wide vectors use native SIMD where available. No AVX-512
//! requirement, unsafe code, tensor runtime or second cache implementation.
use wide::{f32x8, u8x32};
pub const CHUNK_BYTES: usize = 4096;
/// Scan a bounded printable ASCII prefix. Controls and UTF-8 go to the existing
/// incremental terminal parser, preserving escape/fragmentation semantics.
pub fn printable_prefix(bytes: &[u8]) -> usize {
    let bytes = &bytes[..bytes.len().min(CHUNK_BYTES)];
    let mut at = 0;
    for block in bytes.chunks_exact(32) {
        let v = u8x32::from(<[u8; 32]>::try_from(block).unwrap());
        if v.reduce_min() < 32 || v.reduce_max() > 126 {
            break;
        }
        at += 32;
    }
    at + bytes[at..]
        .iter()
        .take_while(|b| **b >= 32 && **b <= 126)
        .count()
}
/// Weighted rolling-T reduction over selected n-sparse latent token slots.
/// Each row contains n_sparse * dimension continuous coordinates; token IDs
/// are never averaged. Caller chooses the rolling window and frozen weights.
/// Two stripes of eight independent 256-bit accumulators = 512 bytes/step,
/// eight steps per 4096-byte chunk (vector width is bits, chunk width is bytes).
pub fn sparse_window(
    rows: &[&[f32]],
    weights: &[f32],
    n_sparse: usize,
    dimension: usize,
) -> Result<Vec<f32>, &'static str> {
    let width = n_sparse.checked_mul(dimension).ok_or("shape overflow")?;
    if rows.is_empty()
        || rows.len() != weights.len()
        || rows.len() > 4096
        || width == 0
        || width > 1_048_576
        || width
            .checked_mul(rows.len())
            .is_none_or(|elements| elements > 16_777_216)
        || rows
            .iter()
            .any(|r| r.len() != width || r.iter().any(|x| !x.is_finite()))
        || weights.iter().any(|w| !w.is_finite() || *w < 0.)
    {
        return Err("invalid sparse window");
    }
    let total: f64 = weights.iter().map(|w| *w as f64).sum();
    if total <= 0. || !total.is_finite() {
        return Err("invalid weights");
    }
    let mut output = vec![0.; width];
    let mut base = 0;
    while base + 128 <= width {
        let mut accum = [f32x8::ZERO; 16];
        for (row, weight) in rows.iter().zip(weights) {
            let weight = f32x8::splat((*weight as f64 / total) as f32);
            for stripe in 0..2 {
                for lane in 0..8 {
                    let k = stripe * 8 + lane;
                    let start = base + k * 8;
                    accum[k] +=
                        f32x8::from(<[f32; 8]>::try_from(&row[start..start + 8]).unwrap()) * weight;
                }
            }
        }
        for (k, v) in accum.into_iter().enumerate() {
            output[base + k * 8..base + (k + 1) * 8].copy_from_slice(&v.to_array());
        }
        base += 128;
    }
    for i in base..width {
        output[i] = rows
            .iter()
            .zip(weights)
            .map(|(r, w)| r[i] as f64 * (*w as f64 / total))
            .sum::<f64>() as f32;
    }
    if output.iter().any(|x| !x.is_finite()) {
        return Err("reduction overflow");
    }
    Ok(output)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn vector_tail_matches_scalar() {
        for width in [1, 7, 127, 128, 129, 1024, 1025, 4096] {
            let a: Vec<_> = (0..width).map(|k| k as f32 * 0.1).collect();
            let b: Vec<_> = a.iter().map(|x| x * 2.).collect();
            let out = sparse_window(&[&a, &b], &[1., 3.], 1, width).unwrap();
            for (x, y) in out.iter().zip(a) {
                assert!((x - y * 1.75).abs() < 1e-4 * (1. + y.abs()));
            }
        }
    }
    #[test]
    fn ascii_all_boundaries() {
        for stop in 0..4097 {
            let mut bytes = vec![b'a'; 4097];
            bytes[stop] = 27;
            assert_eq!(printable_prefix(&bytes), stop.min(4096));
        }
        for b in 0..=255 {
            assert_eq!(
                printable_prefix(&[b; 32]),
                if (32..=126).contains(&b) { 32 } else { 0 }
            );
        }
    }
    #[test]
    fn rejects_nonfinite_and_malformed() {
        assert!(sparse_window(&[&[f32::NAN]], &[1.], 1, 1).is_err());
        assert!(sparse_window(&[&[1.]], &[0.], 1, 1).is_err());
        assert!(sparse_window(&[&[1.]], &[1.], usize::MAX, 2).is_err());
    }
}
