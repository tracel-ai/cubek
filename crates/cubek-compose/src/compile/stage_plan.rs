//! Planned stage ([`StagePlan`]) pairing a pure [`StageProblem`] with scratch buffers, binding
//! metadata, and an optional output-sink contract.

use cubek_std::operand::OperandBindingSpec;
use cubek_std::routine::ScratchSpec;
use cubek_std::sink::SinkContract;

use super::StageProblem;

/// One compiled stage ready for candidate enumeration and launch preparation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StagePlan {
    /// Pure mathematical subgraph executed by this stage.
    pub problem: StageProblem,
    /// Scratch buffers required for inter-stage or intra-stage handoff. Arrival Usage.
    pub scratch: Vec<ScratchSpec>,
    /// Physical binding metadata matching the stage's operands. Keyed Usage (by id).
    pub bindings: Vec<OperandBindingSpec>,
    /// Output-sink contract attached to this stage, when feeding a caller sink.
    pub sink_contract: Option<SinkContract>,
}
