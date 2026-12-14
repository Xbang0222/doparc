//! Spectral lookup shared with the Python search path. The caller owns summation.

use ndarray::{Array2, Array3, ArrayView1, ArrayView2};

pub type Samples = (Array3<f32>, Array2<i64>);

/// Quantize in double precision. Missing bins contribute neither power nor count.
/// Strided views are valid, including negative frequency strides.
pub fn gather(
    ratios: ArrayView2<'_, f64>,
    frequencies: ArrayView1<'_, f64>,
    power: ArrayView2<'_, f32>,
    first_hz: f64,
    spacing: f64,
) -> Result<Samples, &'static str> {
    let (points, times) = ratios.dim();
    let pitches = frequencies.len();
    if times == 0
        || pitches == 0
        || times != power.ncols()
        || power.nrows() == 0
        || !spacing.is_finite()
        || spacing <= 0.0
        || !first_hz.is_finite()
        || ratios.len() > (8 << 20) / pitches
    {
        return Err("invalid or oversized power lookup");
    }
    let mut values = Array3::<f32>::zeros((points, pitches, times));
    let mut counts = Array2::<i64>::zeros((points, pitches));
    for (p, row) in ratios.outer_iter().enumerate() {
        for (s, &f) in frequencies.iter().enumerate() {
            let mut count = 0_i64;
            for (t, &r) in row.iter().enumerate() {
                let bin = ((r * f - first_hz) / spacing).round_ties_even();
                if bin >= 0.0 && bin < power.nrows() as f64 {
                    values[[p, s, t]] = power[[bin as usize, t]];
                    count += 1;
                }
            }
            counts[[p, s]] = count;
        }
    }
    Ok((values, counts))
}

#[cfg(test)]
mod tests {
    use super::gather;
    use ndarray::array;

    #[test]
    fn round_even_and_reject_unobserved_bins() {
        let signal = array![
            [1., 1., 1., 1., 1.],
            [2., 2., 2., 2., 2.],
            [3., 3., 3., 3., 3.]
        ];
        let ratio = array![[0.5, 1.5, 2.5, f64::NAN, -3.0]];
        let tones = array![1.0];
        let (v, c) = gather(ratio.view(), tones.view(), signal.view(), 0.0, 1.0).unwrap();
        assert_eq!(v, array![[[1., 3., 3., 0., 0.]]]);
        assert_eq!(c, array![[3]]);
        assert!(gather(ratio.view(), tones.view(), signal.view(), 0.0, 0.0).is_err());
    }
}
