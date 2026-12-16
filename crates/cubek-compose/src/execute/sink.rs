//! [`ComposedSink`] descriptor for composing an epilogue [`ProblemComposition`] onto a producer's
//! output value.

use crate::problem::{DomainError, ProblemComposition, ValueId};

/// Epilogue [`ProblemComposition`] ready to be fused onto a producer composition by splicing
/// `entry_input` onto the producer's `producer_output`.
///
/// Replaces per-consumer custom `Destination` / `Sink` trait implementations: fusing an epilogue
/// (such as SwiGLU, bias+activation, residual add, or LoRA delta) is pure graph composition
/// followed by standard planning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComposedSink<E = ()> {
    /// Epilogue DAG whose `entry_input` consumes the producer's output value.
    pub epilogue: ProblemComposition<E>,
    /// Input [`ValueId`] inside `epilogue` bound to the producer's output.
    pub entry_input: ValueId,
}

impl<E: Clone> ComposedSink<E> {
    /// Construct a [`ComposedSink`] validating that `entry_input` is a declared input of `epilogue`.
    ///
    /// # Errors
    ///
    /// Returns [`DomainError`] if `epilogue` is invalid or `entry_input` is not an input.
    pub fn new(
        epilogue: ProblemComposition<E>,
        entry_input: ValueId,
    ) -> Result<Self, DomainError> {
        epilogue.validate()?;
        if usize::from(entry_input.0) >= epilogue.values.len()
            || !epilogue.value(entry_input).is_input
        {
            return Err(DomainError::UnknownValue(entry_input));
        }
        Ok(Self {
            epilogue,
            entry_input,
        })
    }

    /// Splice this sink onto `producer`'s `producer_output`, returning one combined
    /// [`ProblemComposition`] where `producer_output` becomes a fused intermediate edge.
    ///
    /// # Errors
    ///
    /// Returns [`DomainError`] if the spliced composition fails validation.
    pub fn splice_onto(
        &self,
        producer: &ProblemComposition<E>,
        producer_output: ValueId,
    ) -> Result<ProblemComposition<E>, DomainError> {
        producer.validate()?;
        let mut merged = producer.clone();
        // Producer output becomes an internal intermediate fed into the epilogue.
        merged.values[usize::from(producer_output.0)].is_output = false;

        let mut remap = Vec::with_capacity(self.epilogue.values.len());
        for (idx, spec) in self.epilogue.values.iter().enumerate() {
            let vid = ValueId(idx as u16);
            if vid == self.entry_input {
                remap.push(producer_output);
            } else {
                let new_id = ValueId(merged.values.len() as u16);
                merged.values.push(spec.clone());
                remap.push(new_id);
            }
        }

        for node in &self.epilogue.nodes {
            merged.nodes.push(node.remap_values(&remap));
        }

        merged.validate()?;
        Ok(merged)
    }
}
