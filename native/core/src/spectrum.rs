//! Fixed 0.5 s Hann windows every 0.25 s. Endpoint samples stay out of the fit.

use rustfft::{num_complex::Complex32, FftPlanner};

use crate::SAMPLE_RATE;

pub(crate) const HOP: usize = SAMPLE_RATE / 4;
pub(crate) const FFT: usize = 8192;
const N: usize = 2 * HOP;
const FIRST: usize = (25 * FFT).div_ceil(SAMPLE_RATE);
const LAST: usize = 2600 * FFT / SAMPLE_RATE;
pub(crate) const BINS: usize = LAST - FIRST + 1;
pub(crate) const DF: f64 = SAMPLE_RATE as f64 / FFT as f64;
pub(crate) const F0: f64 = FIRST as f64 * DF;

pub(crate) struct Power {
    // A whole spectrum is contiguous. The decoders visit frames from left to right.
    pub values: Vec<f32>,
    pub first: f64,
    pub frames: usize,
}

/// All input values are finite. Use the same even-length median as NumPy.
pub(crate) fn median(data: &mut [f32]) -> f32 {
    let n = data.len();
    let (left, upper, _) = data.select_nth_unstable_by(n / 2, f32::total_cmp);
    if n % 2 == 0 {
        (left.iter().copied().fold(f32::NEG_INFINITY, f32::max) + *upper) * 0.5
    } else {
        *upper
    }
}

// Half-sample symmetric extension, equivalent to ndimage's "reflect" mode.
pub(crate) fn reflect(at: isize, len: usize) -> usize {
    let period = (2 * len) as isize;
    let i = at.rem_euclid(period) as usize;
    i.min(2 * len - 1 - i)
}

pub(crate) struct Blur {
    kernel: Vec<f64>,
    pad: Vec<f64>,
    sum: Vec<f64>,
}

impl Blur {
    pub fn new(len: usize, sigma: f64) -> Self {
        let radius = (4.0 * sigma).round() as usize;
        let mut kernel: Vec<_> = (0..=radius)
            .map(|i| (-0.5 * (i as f64 / sigma).powi(2)).exp())
            .collect();
        let norm = 1.0 + 2.0 * kernel[1..].iter().sum::<f64>();
        kernel.iter_mut().for_each(|k| *k /= norm);
        Self {
            kernel,
            pad: vec![0.; len + 2 * radius],
            sum: vec![0.; len],
        }
    }

    pub fn apply(&mut self, input: &[f32], out: &mut [f32]) {
        let n = input.len();
        let radius = self.kernel.len() - 1;
        for (i, x) in input.iter().enumerate() {
            self.pad[radius + i] = *x as f64;
            self.sum[i] = *x as f64 * self.kernel[0];
        }
        for i in 0..radius {
            self.pad[i] = input[reflect(i as isize - radius as isize, n)] as f64;
            self.pad[radius + n + i] = input[reflect((n + i) as isize, n)] as f64;
        }
        // Neighbouring bins can accumulate in parallel. Keep the reduction
        // order for each output fixed, outermost pair through innermost.
        for k in (1..=radius).rev() {
            let w = self.kernel[k];
            let a = &self.pad[radius - k..radius - k + n];
            let b = &self.pad[radius + k..radius + k + n];
            for ((v, left), right) in self.sum.iter_mut().zip(a).zip(b) {
                *v += (left + right) * w;
            }
        }
        for (dst, v) in out.iter_mut().zip(&self.sum) {
            *dst = *v as f32;
        }
    }
}

pub(crate) fn train(samples: &[f32]) -> Power {
    let frames = (samples.len() - N) / HOP + 1;
    // Keep 15% of each end and another second of separation out of all statistics.
    let trim = (0.15 * (frames - 1) as f64 + 4.).floor() as usize + 1;
    let count = frames - 2 * trim;
    let window: Vec<_> = (0..N)
        .map(|i| (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / N as f64).cos()) as f32)
        .collect();
    let fft = FftPlanner::<f32>::new().plan_fft_forward(FFT);
    let mut data = vec![Complex32::default(); FFT];
    let mut scratch = vec![Complex32::default(); fft.get_inplace_scratch_len()];
    let mut values = Vec::with_capacity(count * BINS);
    for frame in trim..frames - trim {
        let pos = frame * HOP;
        for ((z, x), w) in data.iter_mut().zip(&samples[pos..pos + N]).zip(&window) {
            *z = Complex32::new(x * w, 0.);
        }
        data[N..].fill(Complex32::default());
        fft.process_with_scratch(&mut data, &mut scratch);
        for z in &data[FIRST..=LAST] {
            let amplitude = *z * (2.0 / N as f32);
            values.push(10. * (amplitude.norm_sqr() + 1e-14).log10());
        }
    }
    let mut column = vec![0.; count];
    for k in 0..BINS {
        for (t, x) in column.iter_mut().enumerate() {
            *x = values[t * BINS + k];
        }
        let floor = median(&mut column);
        for row in values.chunks_exact_mut(BINS) {
            row[k] -= floor;
        }
    }
    let mut broad = Blur::new(BINS, 45. / DF);
    let mut sharp = Blur::new(BINS, 2.5 / DF);
    let mut tmp = vec![0.; BINS];
    for row in values.chunks_exact_mut(BINS) {
        broad.apply(row, &mut tmp);
        for (x, floor) in row.iter().zip(&mut tmp) {
            *floor = (x - *floor).clamp(0., 30.);
        }
        sharp.apply(&tmp, row);
        row.iter_mut().for_each(|x| *x = x.min(20.));
    }
    Power {
        values,
        first: (trim + 1) as f64 * 0.25,
        frames: count,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn even_median_and_reflected_boundaries() {
        assert_eq!(median(&mut [4., 2., 1., 3.]), 2.5);
        let indices: Vec<_> = (-3..6).map(|i| reflect(i, 3)).collect();
        assert_eq!(indices, [2, 1, 0, 0, 1, 2, 2, 1, 0]);
        let mut out = vec![0.; 8];
        Blur::new(8, 3.0).apply(&[2.; 8], &mut out);
        assert_eq!(out, [2.; 8]);
    }

    #[test]
    fn held_out_endpoints_cannot_change_training_power() {
        let mut x = vec![0.; 10 * SAMPLE_RATE];
        let a = train(&x);
        x[..2 * SAMPLE_RATE].fill(1.);
        x[8 * SAMPLE_RATE..].fill(-1.);
        let b = train(&x);
        assert_eq!(a.frames, 19);
        assert_eq!(a.first, 2.75);
        assert_eq!(a.values, b.values);
    }
}
