use core::fmt::{self, Display};
use cubecl::tile::launch::{VectorRequirement, Vectorization};
use cubek_std::Hardware;
use cubek_std::microkernel::{CubePlanes, KernelEstimate, Microkernel};

/// How the merge microkernel names the operands whose width the launch derives: the slots'
/// outputs are read at the width the partial routine wrote them, which the problem states.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PlaneSplitKeysMergeOperand {
    SlotMax,
    SlotSum,
    Out,
    Logsumexp,
}

/// The merge microkernel's knobs: none.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct PlaneSplitKeysMergeMicrokernelSettings;

impl Display for PlaneSplitKeysMergeMicrokernelSettings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("default")
    }
}

/// A plane merging one query's slots
/// ([`PlaneOnlineSoftmaxMergeMicrokernel`](cubek_microkernel::online_softmax_merge::plane::PlaneOnlineSoftmaxMergeMicrokernel)),
/// as the merge routine's launch calls it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct PlaneOnlineSoftmaxMergeMicrokernel;

impl Microkernel for PlaneOnlineSoftmaxMergeMicrokernel {
    type WorkItem = ();
    type Settings = PlaneSplitKeysMergeMicrokernelSettings;
    type Operand = PlaneSplitKeysMergeOperand;
    type CubeSpace = ();

    const DECLINE: &'static str = "the split-keys merge runs on planes of one precise width";

    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        vec![PlaneSplitKeysMergeMicrokernelSettings]
    }

    fn candidates(
        _hw: &Hardware,
        _item: &(),
        _settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        core::iter::once(Self)
    }

    /// Each query's max, sum, output and logsumexp are read and written an element at a time.
    fn vectorize(
        &self,
        _space: &(),
        vectorization: &mut Vectorization<PlaneSplitKeysMergeOperand>,
    ) {
        for operand in [
            PlaneSplitKeysMergeOperand::SlotMax,
            PlaneSplitKeysMergeOperand::SlotSum,
            PlaneSplitKeysMergeOperand::Out,
            PlaneSplitKeysMergeOperand::Logsumexp,
        ] {
            vectorization.require(VectorRequirement::Elementwise { operand });
        }
    }

    fn estimate(
        &self,
        _item: &(),
        _space: &(),
        _planes: CubePlanes,
        _estimate: &mut KernelEstimate,
    ) {
    }
}
