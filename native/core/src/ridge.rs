//! A Viterbi path over pitch and discrete pitch velocity. Time is the outer dimension.

const MAX_CELLS: usize = 64 << 20;

/// Return one bin per time step. Weights are packed in time-major order.
/// Ties favour the current velocity and then the lower neighbouring index.
/// At most 64 MiB is used for the back pointers.
pub fn ridge_path(
    weights: &[f32],
    bins: usize,
    drift: &[i32],
    costs: &[f32],
    penalty: f32,
) -> Result<Vec<usize>, &'static str> {
    let states = drift.len();
    if bins == 0
        || weights.is_empty()
        || weights.len() % bins != 0
        || !(1..=255).contains(&states)
        || costs.len() != states
        || !drift.contains(&0)
        || weights.len() > MAX_CELLS / states
        || !(0.0..=1e12).contains(&penalty)
        || costs
            .iter()
            .chain(weights)
            .any(|v| !v.is_finite() || v.abs() > 1e12)
    {
        return Err("invalid or oversized ridge grid");
    }
    let steps = weights.len() / bins;
    let size = states * bins;
    let mut scores = weights[..bins].repeat(states);
    let mut next = vec![0.; size];
    let mut back = vec![0u8; size * steps];
    for (step, frame) in weights.chunks_exact(bins).enumerate().skip(1) {
        for (d, &shift) in drift.iter().enumerate() {
            let base = d * bins;
            let low = d.saturating_sub(1);
            let high = (d + 1).min(states - 1);
            let len = bins.saturating_sub(shift.unsigned_abs() as usize);
            // Compute the valid interval once. Even an extreme shift has a
            // well-defined, empty interval and cannot wrap into the next row.
            let start = if shift < 0 { bins - len } else { 0 };
            let from = if shift > 0 { bins - len } else { 0 };
            let row = &mut next[base..base + bins];
            row[..start].fill(f32::NEG_INFINITY);
            row[start + len..].fill(f32::NEG_INFINITY);
            let out = &mut row[start..start + len];
            let offset = step * size + base + start;
            let prev = &mut back[offset..offset + len];
            let candidates = |state: usize| &scores[state * bins + from..state * bins + from + len];
            let (left, stay, right) = (candidates(low), candidates(d), candidates(high));
            let w = &frame[start..start + len];
            for i in 0..len {
                let a = left[i] - penalty;
                let b = stay[i];
                let c = right[i] - penalty;
                let go_left = a > b && a >= c;
                let choice = if go_left {
                    low
                } else if c > b {
                    high
                } else {
                    d
                };
                let best = if go_left {
                    a
                } else if c > b {
                    c
                } else {
                    b
                };
                out[i] = (best + w[i]) - costs[d];
                prev[i] = choice as u8;
            }
        }
        std::mem::swap(&mut scores, &mut next);
    }
    let mut best = 0;
    for i in 1..size {
        if scores[i] > scores[best] {
            best = i;
        }
    }
    let (mut rate, mut pitch) = (best / bins, best % bins);
    let mut path = vec![pitch; steps];
    for step in (1..steps).rev() {
        let previous = back[step * size + rate * bins + pitch] as usize;
        pitch = (pitch as i64 + i64::from(drift[rate])) as usize;
        rate = previous;
        path[step - 1] = pitch;
    }
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::ridge_path;

    #[test]
    fn rejects_unusable_grids() {
        for n in [0, 3, usize::MAX] {
            assert!(ridge_path(&[1.0; 4], n, &[0], &[0.0], 0.0).is_err());
        }
        assert!(ridge_path(&[1.0, f32::NAN], 1, &[0], &[0.0], 0.2).is_err());
        assert!(ridge_path(&[1.0], 1, &[1], &[0.0], 0.2).is_err());
    }

    #[test]
    fn picks_first_final_state_without_wrapping() {
        assert_eq!(
            ridge_path(&[1.; 6], 3, &[-1, 0, 1], &[0.; 3], 0.48).unwrap(),
            vec![0, 1]
        );
        assert_eq!(
            ridge_path(&[2.; 3], 1, &[i32::MIN, 0, i32::MAX], &[0.; 3], 0.48).unwrap(),
            vec![0; 3]
        );
    }

    #[test]
    fn follows_a_descending_pitch() {
        let w = [0., 0., 3., 0., 3., 0., 3., 0., 0.];
        assert_eq!(
            ridge_path(&w, 3, &[0, 1], &[0.1, 0.], 0.48).unwrap(),
            vec![2, 1, 0]
        );
    }
}
