use core::fmt::{self, Display};
#[cfg(test)]
use cubecl::prelude::*;
use cubecl::tile::launch::{VectorRequirement, Vectorization};
#[cfg(test)]
use cubecl::{self as cubecl, cube};
use cubek_std::Hardware;
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, KernelEstimate, Microkernel, UnitWork,
};

/// How the conversion microkernel names its operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnitConvertQueryOperand {
    Stored,
    Converted,
}

/// The conversion microkernel's knobs: none.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct UnitConvertQueryMicrokernelSettings;

impl Display for UnitConvertQueryMicrokernelSettings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("default")
    }
}

/// One unit converting one element of the query ([`convert`](Self::convert)).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct UnitConvertQueryMicrokernel;

impl Microkernel for UnitConvertQueryMicrokernel {
    type WorkItem = ();
    type Settings = UnitConvertQueryMicrokernelSettings;
    type Operand = UnitConvertQueryOperand;
    type CubeSpace = ();

    const DECLINE: &'static str = "the query conversion microkernel runs on every device";

    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        vec![UnitConvertQueryMicrokernelSettings]
    }

    fn candidates(
        _hw: &Hardware,
        _item: &(),
        _settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        core::iter::once(Self)
    }

    /// Every element is read and written alone, at a coordinate of its own.
    fn vectorize(&self, _space: &(), vectorization: &mut Vectorization<UnitConvertQueryOperand>) {
        for operand in [
            UnitConvertQueryOperand::Stored,
            UnitConvertQueryOperand::Converted,
        ] {
            vectorization.require(VectorRequirement::Elementwise { operand });
        }
    }

    fn estimate(
        &self,
        _item: &(),
        _space: &(),
        _planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        estimate.work = Some(UnitWork {
            instruction: ArithmeticInstruction::Vector,
            registers: 8,
        });
    }
}

#[cfg(test)]
#[cube]
impl UnitConvertQueryMicrokernel {
    /// Writes `dst[element]`: `src` read at the coordinate of `dst`'s row-major `element` through
    /// `src`'s own strides, cast to `dst`'s element.
    pub fn convert<S: Float, D: Float>(src: &Tensor<S>, dst: &mut Tensor<D>, element: usize) {
        let rank = dst.rank();
        let mut remainder = element;
        let mut src_at = 0;
        for step in 0..rank {
            let axis = rank - 1 - step;
            let coordinate = remainder % dst.shape(axis);
            remainder /= dst.shape(axis);
            src_at += coordinate * src.stride(axis);
        }
        dst[element] = D::cast_from(src[src_at]);
    }
}
