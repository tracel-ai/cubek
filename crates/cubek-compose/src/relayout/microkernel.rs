//! Marker microkernel ([`CubeRelayoutMicrokernel`]) for cube-scope storage relayout.

use core::fmt::{self, Display};

use cubecl::tile::launch::{VectorRequirement, Vectorization};
use cubek_std::Hardware;
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, KernelEstimate, Microkernel, UnitWork,
};

/// Operand identity for [`CubeRelayoutMicrokernel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RelayoutOperand {
    /// Source tensor operand.
    Src,
    /// Destination tensor operand.
    Dst,
}

/// Unit settings for [`CubeRelayoutMicrokernel`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct CubeRelayoutMicrokernelSettings;

impl Display for CubeRelayoutMicrokernelSettings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("default")
    }
}

/// Marker microkernel for storage relayout: one cube copies one storage tile across its units.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct CubeRelayoutMicrokernel;

impl Microkernel for CubeRelayoutMicrokernel {
    type WorkItem = ();
    type Settings = CubeRelayoutMicrokernelSettings;
    type Operand = RelayoutOperand;
    type CubeSpace = ();

    const DECLINE: &'static str = "cube relayout microkernel has no candidate on this device";

    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        vec![CubeRelayoutMicrokernelSettings]
    }

    fn candidates(
        _hw: &Hardware,
        _item: &(),
        _settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        core::iter::once(Self)
    }

    fn vectorize(&self, _space: &(), vectorization: &mut Vectorization<RelayoutOperand>) {
        vectorization.require(VectorRequirement::Together {
            operand: RelayoutOperand::Src,
            with: RelayoutOperand::Dst,
        });
    }

    fn estimate(
        &self,
        _work_item: &(),
        _space: &(),
        _planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        estimate.work = Some(UnitWork {
            instruction: ArithmeticInstruction::Vector,
            registers: 4,
        });
    }
}
