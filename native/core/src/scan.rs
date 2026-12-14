//! Acoustic screening only. The output contains no place, flight identifier or absolute clock.

use crate::{
    fit::{fit, Fit},
    spectrum::train,
    tones::Evidence,
};
use serde::Serialize;
use std::ops::Range;

pub const SAMPLE_RATE: usize = 8000;
const MIN_QUALITY: f64 = 2.;
const MAX_WINDOW: usize = 210 * SAMPLE_RATE;

/// Disjoint, nearly equal windows. An explicitly pre-cut batch preserves clips
/// up to 210 s each, as in the Python scan. No discarded tail.
pub fn windows(samples: usize, batch: bool) -> impl Iterator<Item = Range<usize>> {
    let count = if samples < 10 * SAMPLE_RATE {
        0
    } else if batch && samples <= MAX_WINDOW {
        1
    } else {
        samples.div_ceil(90 * SAMPLE_RATE)
    };
    let split = move |i: usize| ((i as u128 * samples as u128) / count as u128) as usize;
    (0..count).map(move |i| split(i)..split(i + 1))
}

#[derive(Debug, Serialize)]
pub struct Track {
    pub first_hz: f64,
    pub last_hz: f64,
    pub fall: f64,
    pub supported_frames: usize,
    pub frames: usize,
    pub strength: f64,
    pub continuity: f64,
    pub harmonic_fraction: f64,
    pub quality: f64,
    pub curve_quality: f64,
    pub fit: Option<Fit>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub frequency_hz: Vec<f64>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub observed: Vec<bool>,
}

#[derive(Debug, Serialize)]
pub struct Scan {
    pub duration_s: f64,
    pub first_frame_s: f64,
    pub frame_step_s: f64,
    pub candidate: bool,
    pub quality: f64,
    pub local_start_s: Option<f64>,
    pub tracks: Vec<Track>,
}

impl Scan {
    /// Omit reconstructible frequency series from a shareable summary.
    pub fn omit_curves(&mut self) {
        for t in &mut self.tracks {
            t.frequency_hz.clear();
            t.observed.clear();
        }
    }
}

fn middle(data: &[f64]) -> f64 {
    let mut v = data.to_vec();
    v.sort_unstable_by(f64::total_cmp);
    (v[v.len() / 2] + v[(v.len() - 1) / 2]) * 0.5
}

fn describe(data: &Evidence, path: &[usize], first: f64) -> Track {
    let frames = path.len();
    let n = data.hz.len();
    let mut strength = 0.;
    let mut harmonics = 0;
    let mut observations = Vec::new();
    let mut frequency_hz = Vec::with_capacity(frames);
    let mut observed = Vec::with_capacity(frames);
    for (t, &bin) in path.iter().enumerate() {
        let i = t * n + bin;
        let hz = data.interpolate(t, bin);
        let ok = data.coherent[i] >= 2. && data.local[i] > 1.5;
        frequency_hz.push(hz);
        observed.push(ok);
        if ok {
            observations.push((first + t as f64 * 0.25, hz));
            harmonics += usize::from(data.harmonic[i] >= 3.);
        }
        strength += data.coherent[i].min(10.) as f64;
    }
    strength /= frames as f64;
    let harmonic_fraction = harmonics as f64 / frames as f64;
    let span = (frames / 8).max(1);
    let fall = 1. - middle(&frequency_hz[frames - span..]) / middle(&frequency_hz[..span]);
    let groups = frames.min(6);
    let mut start = 0;
    let mut sustained = 0;
    for block in 0..groups {
        let len = frames / groups + usize::from(block < frames % groups);
        let hits = observed[start..start + len].iter().filter(|x| **x).count();
        sustained += usize::from(hits * 5 >= len * 2);
        start += len;
    }
    let continuity = sustained as f64 / groups as f64;
    let quality = strength
        * continuity
        * ((fall - 0.015) / 0.09).clamp(0., 1.)
        * (1. + 0.3 * harmonic_fraction);
    let mut curve_quality = 0.;
    let matched = if observations.len() >= 8 && fall >= 0.025 && continuity >= 0.5 {
        let fit = fit(&observations);
        let (t0, t1) = (observations[0].0, observations[observations.len() - 1].0);
        let edge = (t0 - fit.arrival_cpa_s).max(fit.arrival_cpa_s - t1).max(0.);
        curve_quality = quality
            / (1. + (fit.relative_rms / 0.016).powi(2))
            / (1. + 2. * edge / (t1 - t0).max(1.));
        Some(fit)
    } else {
        None
    };
    Track {
        first_hz: frequency_hz[0],
        last_hz: frequency_hz[frames - 1],
        fall,
        supported_frames: observations.len(),
        frames,
        strength,
        continuity,
        harmonic_fraction,
        quality,
        curve_quality,
        fit: matched,
        frequency_hz,
        observed,
    }
}

fn analyze(samples: &[f32]) -> Result<Scan, &'static str> {
    let power = train(samples);
    let first = power.first;
    let data = Evidence::new(power);
    let mut weights = data.weights();
    let primary = describe(&data, &data.path(&weights)?, first);
    let mut tracks = vec![primary];
    if tracks[0].strength >= 0.5 {
        for (frame, &hz) in weights
            .chunks_exact_mut(data.hz.len())
            .zip(&tracks[0].frequency_hz)
        {
            for (&bin, value) in data.hz.iter().zip(frame) {
                if (bin - hz).abs() < (0.016 * hz).max(7.) {
                    *value *= 0.05;
                }
            }
        }
        let second = describe(&data, &data.path(&weights)?, first);
        tracks.push(second);
        tracks.sort_by(|a, b| {
            b.curve_quality
                .total_cmp(&a.curve_quality)
                .then(b.quality.total_cmp(&a.quality))
        });
    }
    let quality = tracks[0].curve_quality;
    Ok(Scan {
        duration_s: samples.len() as f64 / SAMPLE_RATE as f64,
        first_frame_s: first,
        frame_step_s: 0.25,
        candidate: quality >= MIN_QUALITY,
        quality,
        local_start_s: None,
        tracks,
    })
}

/// Analyze one finite 10–210 second mono window, supplied as normalized PCM.
/// A candidate indicates a falling tone worth checking against external data.
/// It does not confirm a flight. The bounds keep allocations independent of file length.
pub fn scan(samples: &[f32], recover_short: bool) -> Result<Scan, &'static str> {
    if !(10 * SAMPLE_RATE..=MAX_WINDOW).contains(&samples.len()) {
        return Err("expected a 10–210 second mono window at 8000 Hz");
    }
    if samples.iter().any(|s| !s.is_finite() || s.abs() > 1e6) {
        return Err("invalid audio sample");
    }
    let mut best = analyze(samples)?;
    if !recover_short || best.candidate || samples.len() < 40 * SAMPLE_RATE {
        return Ok(best);
    }
    let span = 30 * SAMPLE_RATE;
    let center = (samples.len() - span) / 2;
    let shift = 15 * SAMPLE_RATE;
    let wide = [center.saturating_sub(shift), center, center + shift];
    let offsets = if samples.len() >= 80 * SAMPLE_RATE {
        &wide[..]
    } else {
        &wide[1..2]
    };
    let first = best.first_frame_s;
    let last = first + (best.tracks[0].frames - 1) as f64 * 0.25;
    for &offset in offsets {
        let mut local = analyze(&samples[offset..offset + span])?;
        let start = offset as f64 / SAMPLE_RATE as f64;
        let t0 = start + local.first_frame_s;
        let t1 = t0 + (local.tracks[0].frames - 1) as f64 * 0.25;
        if t0 < first || t1 > last {
            continue;
        }
        if local.candidate
            && (local.quality, local.tracks[0].quality) > (best.quality, best.tracks[0].quality)
        {
            local.local_start_s = Some(start);
            local.duration_s = best.duration_s;
            best = local;
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn no_tiny_tail_or_shared_frames() {
        assert_eq!(windows(0, false).count(), 0);
        assert_eq!(windows(9 * SAMPLE_RATE, false).count(), 0);
        let n = 181 * SAMPLE_RATE + 1;
        let v: Vec<_> = windows(n, false).collect();
        assert_eq!(v.len(), 3);
        assert_eq!(v[0].start, 0);
        assert_eq!(v[2].end, n);
        assert_eq!(v[0].end, v[1].start);
        assert_eq!(v[1].end, v[2].start);
        assert_eq!(windows(n, true).count(), 1);
    }
    #[test]
    fn silence_and_invalid_samples() {
        let mut x = vec![0.; 10 * SAMPLE_RATE];
        let mut result = scan(&x, false).unwrap();
        assert!(!result.candidate);
        assert_eq!(result.tracks[0].supported_frames, 0);
        result.omit_curves();
        assert!(result.tracks[0].frequency_hz.is_empty());
        x[0] = f32::NAN;
        assert!(scan(&x, false).is_err());
        assert!(scan(&x[..100], true).is_err());
    }
}
