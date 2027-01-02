//! Mamba 2's mixer: a matrix of states a head, which every token decays, adds
//! to and reads.

use crate::backend::{BackendError, check_rows, shape};

/// The shape of Mamba 2's mixer. An input row holds, one after another, the
/// gate (`inner` values), the values, what each group writes with and reads
/// with (`state` values each), and a time step a head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SelectiveScan {
    pub heads: usize,
    /// Values a head.
    pub head_dim: usize,
    /// States of each of a head's values.
    pub state: usize,
    /// Heads next to each other share what they write and read with.
    pub groups: usize,
    /// Of the causal convolution before it.
    pub taps: usize,
}

impl SelectiveScan {
    /// Values of a row of the output.
    pub fn inner(&self) -> usize {
        self.heads * self.head_dim
    }

    /// Channels of the convolution: all of an input row but gate and steps.
    pub fn conv_dim(&self) -> usize {
        self.inner() + 2 * self.groups * self.state
    }

    /// Values of an input row.
    pub fn in_width(&self) -> usize {
        self.inner() + self.conv_dim() + self.heads
    }

    /// Values of a sequence's convolution state: the last `taps - 1` inputs.
    pub fn conv_state(&self) -> usize {
        self.conv_dim() * self.taps.saturating_sub(1)
    }

    /// Values of a sequence's states: [heads][head_dim][state].
    pub fn states(&self) -> usize {
        self.inner() * self.state
    }

    /// Values of `selective_scan`'s scratch for `rows` rows.
    pub fn scratch(&self, rows: usize) -> usize {
        self.conv_dim() * rows
    }

    pub fn valid(&self) -> bool {
        self.heads > 0
            && self.groups > 0
            && self.heads.is_multiple_of(self.groups)
            && self.head_dim.is_power_of_two()
            && (4..=64).contains(&self.head_dim)
            && self.state.is_power_of_two()
            && (4..=256).contains(&self.state)
            && (2..=8).contains(&self.taps)
    }
}

/// A `SelectiveScan`'s weights.
#[derive(Debug)]
pub struct ScanWeights<'a, T> {
    /// The convolution's taps, [conv_dim][taps], the last for the newest
    /// input, and its bias.
    pub conv: &'a T,
    pub conv_bias: &'a T,
    /// A head's: its decay (`-exp(A_log)`), what of its input goes straight
    /// to its output, and what is added to its time steps.
    pub decay: &'a T,
    pub skip: &'a T,
    pub step_bias: &'a T,
    /// The output norm's, [inner].
    pub norm: &'a T,
}

impl<T> Clone for ScanWeights<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for ScanWeights<'_, T> {}

/// Sizes for `selective_scan`, all but the spans': of `x` and `out`, the
/// weights in their order, the two states, and the scratch. Gives the slots.
pub fn check_selective_scan(
    m: SelectiveScan,
    rows: usize,
    [x, out]: [usize; 2],
    weights: [usize; 6],
    [conv_state, state]: [usize; 2],
    scratch: usize,
) -> Result<usize, BackendError> {
    let op = "selective_scan";
    if !m.valid() {
        return Err(shape(op, format!("{m:?} is not a shape the kernels run")));
    }
    let (h, conv) = (m.heads, m.conv_dim());
    let needed = [conv * m.taps, conv, h, h, h, m.inner()];
    if weights != needed {
        return Err(shape(op, format!("weights of {weights:?}, not {needed:?}")));
    }
    check_rows(op, rows, m.in_width(), &[x])?;
    check_rows(op, rows, m.inner(), &[out])?;
    check_rows(op, 1, m.scratch(rows), &[scratch])?;
    let slots = state / m.states();
    check_rows(op, slots, m.conv_state(), &[conv_state])?;
    Ok(slots)
}
