//! Time-varying spectral evidence on a log-frequency grid.

use crate::ridge::ridge_path;
use crate::spectrum::{median, reflect, Blur, Power, BINS, DF, F0};

const DRIFT: [i32; 12] = [-1, 0, 1, 2, 3, 5, 7, 10, 14, 19, 26, 34];
const OCTAVE: f64 = 384.;
const LOW: f64 = 55.;
const HIGH: f64 = 2500.;

pub(crate) struct Evidence {
    pub hz: Vec<f64>,
    pub local: Vec<f32>,
    pub coherent: Vec<f32>,
    pub harmonic: Vec<f32>,
}

/// Remove the level per frequency and attenuate short broadband bursts.
fn contrast(power: &mut Power) {
    let mut floor = vec![0f64; BINS];
    for row in power.values.chunks_exact(BINS) {
        for (f, x) in floor.iter_mut().zip(row) {
            *f += *x as f64;
        }
    }
    let floor: Vec<_> = floor
        .iter()
        .map(|x| (x / power.frames as f64) as f32)
        .collect();
    let width = (40. / DF).round() as usize;
    let half = width / 2;
    let mut padded = vec![0f64; BINS + width];
    let mut rms = Vec::with_capacity(power.frames);
    for row in power.values.chunks_exact_mut(BINS) {
        for (x, f) in row.iter_mut().zip(&floor) {
            *x -= f;
        }
        for (i, value) in padded.iter_mut().enumerate() {
            *value = row[reflect(i as isize - half as isize, BINS)] as f64;
        }
        let mut window: f64 = padded[..width].iter().sum();
        let mut level = 0.;
        for (i, v) in row.iter_mut().enumerate() {
            *v -= 0.45 * (window / width as f64) as f32;
            level += (*v as f64).powi(2);
            window += padded[i + width] - padded[i];
        }
        rms.push((level / BINS as f64).sqrt() as f32);
    }
    let typical = median(&mut rms.clone());
    for (row, level) in power.values.chunks_exact_mut(BINS).zip(&rms) {
        let scale = (typical / (level + 0.01)).clamp(0.48, 1.18);
        for x in row {
            *x = (*x * scale).clamp(-4., 14.);
        }
    }
}

/// Add a shifted frame without wrapping around either edge.
fn add(target: &mut [f32], other: &[f32], delta: i32) {
    let size = target.len().saturating_sub(delta.unsigned_abs() as usize);
    if size == 0 {
        return;
    }
    let start = (-delta).max(0) as usize;
    let from = delta.max(0) as usize;
    for (x, y) in target[start..start + size]
        .iter_mut()
        .zip(&other[from..from + size])
    {
        *x += *y;
    }
}

fn moving_support(local: &[f32], bins: usize, frames: usize) -> Vec<f32> {
    let mut support = vec![0f32; local.len()];
    let mut row = vec![0.; bins];
    for t in 0..frames {
        let left = t.min(3) as i32;
        let right = (frames - 1 - t).min(3) as i32;
        let slice = t * bins..(t + 1) * bins;
        let center = &local[slice.clone()];
        let best = &mut support[slice];
        for rate in DRIFT {
            row.copy_from_slice(center);
            // Source time is t-offset, source pitch is pitch+offset*rate.
            for offset in -right..=left {
                if offset == 0 {
                    continue;
                }
                let from = (t as i32 - offset) as usize * bins;
                add(&mut row, &local[from..from + bins], offset * rate);
            }
            for (peak, value) in best.iter_mut().zip(&row) {
                *peak = peak.max(*value);
            }
        }
        let scale = (1 + left + right) as f32;
        for (peak, v) in best.iter_mut().zip(center) {
            *peak = (v.max(0.) * (*peak / scale - 0.7).max(0.)).sqrt();
        }
    }
    support
}

fn harmonics(coherent: &[f32], bins: usize) -> Vec<f32> {
    let mut harmonic = vec![0f32; coherent.len()];
    let mut blur = Blur::new(bins, 1.5);
    let mut smooth = vec![0.; bins];
    let steps =
        [2f64, 0.5, 1.5, 2. / 3., 3., 1. / 3.].map(|ratio| (OCTAVE * ratio.log2()).round() as i32);
    for (row, related) in coherent
        .chunks_exact(bins)
        .zip(harmonic.chunks_exact_mut(bins))
    {
        blur.apply(row, &mut smooth);
        for shift in steps {
            let start = (-shift).max(0) as usize;
            let from = shift.max(0) as usize;
            for (x, y) in related[start..].iter_mut().zip(&smooth[from..]) {
                *x = x.max(*y);
            }
        }
    }
    harmonic
}

impl Evidence {
    pub fn new(mut power: Power) -> Self {
        contrast(&mut power);
        let bins = (OCTAVE * (HIGH / LOW).log2()) as usize + 1;
        let hz: Vec<_> = (0..bins)
            .map(|k| LOW * (k as f64 / OCTAVE).exp2())
            .collect();
        let interp: Vec<_> = hz
            .iter()
            .map(|f| {
                let k = (f - F0) / DF;
                (k as usize, k.fract() as f32)
            })
            .collect();
        let mut local = Vec::with_capacity(bins * power.frames);
        for row in power.values.chunks_exact(BINS) {
            for &(k, w) in &interp {
                local.push(row[k] + w * (row[k + 1] - row[k]));
            }
        }
        let coherent = moving_support(&local, bins, power.frames);
        let harmonic = harmonics(&coherent, bins);
        Self {
            hz,
            local,
            coherent,
            harmonic,
        }
    }

    pub fn weights(&self) -> Vec<f32> {
        self.coherent
            .iter()
            .zip(&self.harmonic)
            .zip(&self.local)
            .map(|((&x, &y), &local)| (x + 0.26 * x.min(y)).min(12.) + 0.15 * local)
            .collect()
    }

    pub fn path(&self, weights: &[f32]) -> Result<Vec<usize>, &'static str> {
        ridge_path(
            weights,
            self.hz.len(),
            &DRIFT,
            &DRIFT.map(|r| 0.025 * (r - 1).abs() as f32),
            0.48,
        )
    }

    pub fn interpolate(&self, t: usize, bin: usize) -> f64 {
        let n = self.hz.len();
        let i = t * n + bin.clamp(1, n - 2);
        let (a, b, c) = (self.local[i - 1], self.local[i], self.local[i + 1]);
        let offset = (0.5 * (a - c) / (a + c - 2. * b).min(-1e-5)).clamp(-0.5, 0.5);
        self.hz[bin] * (offset / OCTAVE as f32).exp2() as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supports_both_ends_of_a_falling_line() {
        let mut local = vec![0.; 8 * 16];
        for t in 0..8 {
            local[t * 16 + 9 - t] = 5.;
        }
        let score = moving_support(&local, 16, 8);
        for t in 0..8 {
            assert!(score[t * 16 + 9 - t] > 4.6);
            assert_eq!(score[t * 16], 0.);
        }
    }
}
