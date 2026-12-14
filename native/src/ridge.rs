//! Dynamic programming for a discretised pitch track with a velocity-change penalty.

/// The caller checks dimensions and permits zero drift, so a finite path always exists.
pub(crate) fn decode(
    w: &[f32],
    bins: usize,
    drift: &[i32],
    cost: &[f32],
    penalty: f32,
) -> Vec<usize> {
    let states = drift.len();
    let steps = w.len() / bins;
    let size = states * bins;
    let mut scores = w[..bins].repeat(states);
    let mut next = vec![0.; size];
    let mut back = vec![0u8; size * steps];
    for (step, frame) in w.chunks_exact(bins).enumerate().skip(1) {
        for (d, &shift) in drift.iter().enumerate() {
            let base = d * bins;
            let low = d.saturating_sub(1);
            let high = (d + 1).min(states - 1);
            for (pitch, &weight) in frame.iter().enumerate() {
                let i = base + pitch;
                let old = (pitch as i64 + i64::from(shift)) as usize;
                if old >= bins {
                    next[i] = f32::NEG_INFINITY;
                    continue;
                }
                let stay = scores[base + old];
                let left = scores[low * bins + old] - penalty;
                let right = scores[high * bins + old] - penalty;
                // A tie favours staying, then the smaller drift index.
                let (value, previous) = if left > stay && left >= right {
                    (left, low)
                } else if right > stay {
                    (right, high)
                } else {
                    (stay, d)
                };
                next[i] = (value + weight) - cost[d];
                back[step * size + i] = previous as u8;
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
        path[step - 1] = pitch;
        rate = previous;
    }
    path
}

#[cfg(test)]
mod tests {
    use super::decode;

    #[test]
    fn picks_first_final_state_without_wrapping() {
        assert_eq!(decode(&[1.; 6], 3, &[-1, 0, 1], &[0.; 3], 0.48), vec![0, 1]);
        assert_eq!(
            decode(&[2.; 3], 1, &[-1, 0, 1], &[0.; 3], 0.48),
            vec![0, 0, 0]
        );
    }

    #[test]
    fn follows_a_descending_pitch() {
        let w = [0., 0., 3., 0., 3., 0., 3., 0., 0.];
        assert_eq!(decode(&w, 3, &[0, 1], &[0.1, 0.], 0.48), vec![2, 1, 0]);
    }
}
