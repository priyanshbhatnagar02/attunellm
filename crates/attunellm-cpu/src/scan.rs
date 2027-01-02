//! Mamba 2's mixer: the reference the GPU's kernels are checked against.

use attunellm_core::{SPAN, ScanWeights, SelectiveScan};

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// `Backend::selective_scan` (sizes checked by the caller).
pub fn selective_scan(
    x: &[f32],
    m: SelectiveScan,
    w: ScanWeights<'_, Vec<f32>>,
    eps: f32,
    spans: &[u32],
    [conv_state, state]: [&mut [f32]; 2],
    out: &mut [f32],
) {
    let (inner, conv, keep) = (m.inner(), m.conv_dim(), m.taps - 1);
    let (s, each) = (m.state, m.heads / m.groups);
    let mut y = vec![0.0f32; conv];
    for span in spans.chunks_exact(SPAN) {
        let [first, n, slot, fresh] = [0, 1, 2, 3].map(|i| span[i] as usize);
        let past = &mut conv_state[slot * conv * keep..][..conv * keep];
        let states = &mut state[slot * m.states()..][..m.states()];
        if fresh == 1 {
            past.fill(0.0);
            states.fill(0.0);
        }
        for t in first..first + n {
            let row = &x[t * m.in_width()..][..m.in_width()];
            let (gate, rest) = row.split_at(inner);
            let (input, steps) = rest.split_at(conv);
            for c in 0..conv {
                let taps = &w.conv[c * m.taps..][..m.taps];
                let before: f32 = (0..keep).map(|k| taps[k] * past[k * conv + c]).sum();
                y[c] = silu(before + taps[keep] * input[c] + w.conv_bias[c]);
            }
            past.copy_within(conv.min(past.len()).., 0);
            past[(keep - 1) * conv..].copy_from_slice(input);
            let out = &mut out[t * inner..][..inner];
            for h in 0..m.heads {
                // softplus
                let v = steps[h] + w.step_bias[h];
                let step = v.max(0.0) + (-v.abs()).exp().ln_1p();
                let decay = (step * w.decay[h]).exp();
                let group = h / each;
                let writes = &y[inner + group * s..][..s];
                let reads = &y[inner + (m.groups + group) * s..][..s];
                for d in h * m.head_dim..(h + 1) * m.head_dim {
                    let mut sum = 0.0;
                    for (i, v) in states[d * s..][..s].iter_mut().enumerate() {
                        *v = decay * *v + step * writes[i] * y[d];
                        sum += *v * reads[i];
                    }
                    out[d] = (sum + w.skip[h] * y[d]) * silu(gate[d]);
                }
            }
            // A norm of each group of heads.
            let group = each * m.head_dim;
            for (row, weights) in out.chunks_exact_mut(group).zip(w.norm.chunks_exact(group)) {
                let mean = row.iter().map(|v| v * v).sum::<f32>() / group as f32;
                let scale = 1.0 / (mean + eps).sqrt();
                for (v, w) in row.iter_mut().zip(weights) {
                    *v *= scale * w;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_text_in_parts_is_the_same_text() {
        let m = SelectiveScan {
            heads: 4,
            head_dim: 4,
            state: 8,
            groups: 2,
            taps: 4,
        };
        let value = |i: usize| ((i * 37 % 101) as f32 - 50.0) / 60.0;
        let data = |n: usize, at: usize| (0..n).map(|i| value(i + at)).collect::<Vec<_>>();
        let (conv, bias) = (data(m.conv_dim() * 4, 3), data(m.conv_dim(), 5));
        let decay: Vec<f32> = data(4, 7).iter().map(|v| -v.exp()).collect();
        let (skip, step_bias, norm) = (data(4, 9), data(4, 11), data(m.inner(), 13));
        let w = ScanWeights {
            conv: &conv,
            conv_bias: &bias,
            decay: &decay,
            skip: &skip,
            step_bias: &step_bias,
            norm: &norm,
        };
        let rows = 7;
        let x = data(rows * m.in_width(), 17);
        let run = |parts: &[u32]| {
            let (mut past, mut state) = (vec![9.0; m.conv_state()], vec![9.0; m.states()]);
            let mut out = vec![0.0; rows * m.inner()];
            let mut first = 0;
            for &n in parts {
                let span = [first, n, 0, u32::from(first == 0)];
                selective_scan(&x, m, w, 1e-5, &span, [&mut past, &mut state], &mut out);
                first += n;
            }
            (out, state)
        };
        let whole = run(&[7]);
        assert!(whole.0.iter().all(|v| v.is_finite()));
        assert_eq!(whole, run(&[1, 4, 2]));
    }
}
