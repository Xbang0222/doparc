//! Bounded robust least squares for a straight constant-speed overflight.
//! This fit ranks acoustic curves. Its parameters are not a flight identification.

use serde::Serialize;

type Params = [f64; 4];
const C: f64 = 343.;

#[derive(Clone, Debug, Serialize)]
pub struct Fit {
    pub pitch_hz: f64,
    pub speed_m_s: f64,
    pub slant_m: f64,
    pub arrival_cpa_s: f64,
    pub relative_rms: f64,
}

impl Fit {
    /// Predicted frequency at an arrival time within the analyzed excerpt.
    pub fn predicted_hz(&self, seconds: f64) -> f64 {
        frequency(
            seconds,
            [
                self.pitch_hz,
                self.speed_m_s,
                self.slant_m,
                self.arrival_cpa_s,
            ],
        )
    }
}

/// Frequency follows the derivative of emission time with respect to arrival time.
/// Parametrize by arrival of the sound emitted at closest approach.
pub(crate) fn frequency(t: f64, [pitch, speed, distance, arrival]: Params) -> f64 {
    let u = t - arrival + distance / C;
    let beta2 = (speed / C).powi(2);
    let r = (beta2 * u * u + (1. - beta2) * (distance / C).powi(2)).sqrt();
    pitch * (1. - beta2 * u / r) / (1. - beta2)
}

fn objective(x: &[(f64, f64)], p: Params) -> f64 {
    x.iter()
        .map(|&(t, y)| (1. + (frequency(t, p) - y).powi(2)).sqrt() - 1.)
        .sum()
}

/// Solve the four damped normal equations, pivoting in the augmented column order.
fn solve(mut rows: [[f64; 5]; 4]) -> Option<Params> {
    for k in 0..4 {
        let mut best = k;
        for j in k + 1..4 {
            if rows[j][k].abs() > rows[best][k].abs() {
                best = j;
            }
        }
        rows.swap(k, best);
        let scale = rows[k][k];
        if scale.abs() < 1e-18 || !scale.is_finite() {
            return None;
        }
        for x in &mut rows[k][k..] {
            *x /= scale;
        }
        let pivot = rows[k];
        for (i, r) in rows.iter_mut().enumerate() {
            if i == k {
                continue;
            }
            let factor = r[k];
            for j in k..=4 {
                r[j] -= pivot[j] * factor;
            }
        }
    }
    Some(rows.map(|r| r[4]))
}

fn optimize(x: &[(f64, f64)], initial: Params, lo: Params, hi: Params) -> (f64, Params) {
    let mut p = initial;
    let mut loss = objective(x, p);
    let mut damp = 1e-3;
    for _ in 0..100 {
        let mut normal = [[0.; 5]; 4];
        let step = p.map(|v| (1. + v.abs()) * 1e-6);
        for &(time, y) in x {
            let pred = frequency(time, p);
            let residual = pred - y;
            let weight = 1. / (1. + residual * residual).sqrt();
            let mut j = [0.; 4];
            for k in 0..4 {
                let mut next = p;
                next[k] += step[k];
                j[k] = (frequency(time, next) - pred) / step[k];
            }
            for (i, row) in normal.iter_mut().enumerate() {
                let a = j[i] * weight;
                for k in 0..4 {
                    row[k] += a * j[k];
                }
                row[4] -= a * residual;
            }
        }
        // Freeze active bounds only when the gradient points outwards.
        for k in 0..4 {
            if (p[k] <= lo[k] && normal[k][4] < 0.) || (p[k] >= hi[k] && normal[k][4] > 0.) {
                for row in &mut normal {
                    row[k] = 0.;
                }
                normal[k] = [0.; 5];
                normal[k][k] = 1.;
            }
            normal[k][k] += damp * normal[k][k].max(1e-10);
        }
        let Some(change) = solve(normal) else {
            break;
        };
        let candidate = std::array::from_fn(|i| (p[i] + change[i]).clamp(lo[i], hi[i]));
        let value = objective(x, candidate);
        if value < loss {
            let delta = loss - value;
            p = candidate;
            loss = value;
            if delta <= 1e-10 * (1. + loss) {
                break;
            }
            damp = (damp * 0.3).max(1e-10);
        } else {
            damp *= 8.;
            if damp > 1e10 {
                break;
            }
        }
    }
    (loss, p)
}

pub(crate) fn fit(data: &[(f64, f64)]) -> Fit {
    let n = data.len();
    let mut values: Vec<_> = data.iter().map(|v| v.1).collect();
    values.sort_unstable_by(f64::total_cmp);
    let quantile = |fraction: f64| {
        let pos = fraction * (n - 1) as f64;
        let i = pos as usize;
        values[i] + pos.fract() * (values[(i + 1).min(n - 1)] - values[i])
    };
    let (high, low) = (quantile(0.95), quantile(0.05));
    let pitch = 2. * high * low / (high + low);
    let ratio = (high / low).max(1.0001);
    let speed = (C * (ratio - 1.) / (ratio + 1.)).clamp(16., 209.);
    let lo = [low * 0.8, 15., 30., data[0].0 - 60.];
    let hi = [high * 1.2, 210., 15000., data[n - 1].0 + 60.];
    let slope = |i: usize| (data[i + 1].1 - data[i].1) / (data[i + 1].0 - data[i].0);
    let mut gradient = f64::INFINITY;
    let mut arrival = data[0].0;
    for i in 0..n {
        let g = if i == 0 {
            slope(0)
        } else if i == n - 1 {
            slope(n - 2)
        } else {
            let a = data[i].0 - data[i - 1].0;
            let b = data[i + 1].0 - data[i].0;
            (b * slope(i - 1) + a * slope(i)) / (a + b)
        };
        if g < gradient {
            gradient = g;
            arrival = data[i].0;
        }
    }
    let mut best = (f64::INFINITY, [0.; 4]);
    for distance in [300., 800., 2000., 5000.] {
        let result = optimize(data, [pitch, speed, distance, arrival], lo, hi);
        if result.0 < best.0 {
            best = result;
        }
    }
    let [pitch_hz, speed_m_s, slant_m, arrival_cpa_s] = best.1;
    let sq: f64 = data
        .iter()
        .map(|&(t, y)| (frequency(t, best.1) - y).powi(2))
        .sum();
    Fit {
        pitch_hz,
        speed_m_s,
        slant_m,
        arrival_cpa_s,
        relative_rms: (sq / n as f64).sqrt() / pitch_hz,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closest_approach_and_fit_recover_a_known_curve() {
        let p = [290., 78., 832., 18.5];
        assert!((frequency(p[3], p) - 290.).abs() < 1e-9);
        let samples: Vec<_> = (0..160)
            .map(|i| {
                let t = i as f64 / 4.;
                (t, frequency(t, p))
            })
            .collect();
        let result = fit(&samples);
        assert!(result.relative_rms < 1e-6);
        assert!((result.speed_m_s - 78.).abs() < 0.01);
        assert!((result.arrival_cpa_s - 18.5).abs() < 0.01);
    }

    #[test]
    fn an_outlier_does_not_set_the_source_pitch() {
        let p = [310., 64., 710., 13.2];
        let mut x: Vec<_> = (0..110)
            .map(|i| {
                let t = i as f64 / 4.;
                (t, frequency(t, p))
            })
            .collect();
        x[25].1 += 200.;
        assert!((fit(&x).pitch_hz - 310.).abs() < 0.3);
    }
}
