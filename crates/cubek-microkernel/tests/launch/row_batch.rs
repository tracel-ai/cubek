//! A batch of rows a row microkernel runs over.

/// `rows` rows, each `dim` wide.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowBatch {
    pub rows: usize,
    pub dim: usize,
}

impl RowBatch {
    /// Rows of one and several, a width of whole lines, one no wide read divides, and one narrower
    /// than a plane's lanes.
    #[cfg(feature = "rms-norm")]
    pub const SHAPES: [Self; 3] = [
        Self { rows: 1, dim: 1024 },
        Self { rows: 3, dim: 1000 },
        Self { rows: 2, dim: 70 },
    ];

    /// `count` input values, eighths between `-4` and `4`, exact in `f16`.
    pub fn eighths(count: usize) -> Vec<f32> {
        (0..count)
            .map(|i| ((i * 37) % 65) as f32 / 8.0 - 4.0)
            .collect()
    }
}
