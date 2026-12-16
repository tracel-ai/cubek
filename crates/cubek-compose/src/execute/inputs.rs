//! Runtime tensor and scalar bundle ([`GraphInputs`]).

use cubek_std::tensor::PlainTensor;

/// Runtime tensors and scalars passed to a composed launch.
///
/// # Assumptions
///
/// - `inputs` matches `ProblemComposition::inputs()` in count, order, element type, and extents.
/// - `outputs` matches `ProblemComposition::outputs()` in count, order, element type, and extents.
/// - `scalars` covers every `ScalarId` referenced by the composition.
///
/// # Guarantees
///
/// Passive data container carried unchanged into planning and launch binding.
#[derive(Debug, Clone)]
pub struct GraphInputs {
    /// External input tensors in `ProblemComposition::inputs()` order (Position Usage).
    pub inputs: Vec<PlainTensor>,
    /// External output tensors in `ProblemComposition::outputs()` order (Position Usage).
    pub outputs: Vec<PlainTensor>,
    /// Runtime `f32` scalar parameters indexed by `ScalarId` (Position Usage).
    pub scalars: Vec<f32>,
}

impl GraphInputs {
    /// Create a [`GraphInputs`] bundle with no runtime scalars.
    pub fn new(inputs: Vec<PlainTensor>, outputs: Vec<PlainTensor>) -> Self {
        Self {
            inputs,
            outputs,
            scalars: Vec::new(),
        }
    }

    /// Return a new [`GraphInputs`] attaching runtime `f32` `scalars`.
    pub fn with_scalars(self, scalars: Vec<f32>) -> Self {
        Self { scalars, ..self }
    }
}
