use core::fmt::{self, Display};
use cubecl::prelude::*;
use cubecl::tile::launch::{VectorRequirement, Vectorization};
use cubecl::{self as cubecl, cube};
use cubek_std::Hardware;
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, KernelEstimate, Microkernel, UnitWork,
};

/// 32-bit registers held per unit during strided element cast.
const STRIDED_CAST_REGISTER_COUNT: u32 = 8;

/// Operands of [`UnitStridedCastMicrokernel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnitStridedCastOperand {
    /// Strided source tensor.
    Src,
    /// Contiguous destination tensor.
    Dst,
}

/// Settings for [`UnitStridedCastMicrokernel`]: no tunable knobs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct UnitStridedCastMicrokernelSettings;

impl UnitStridedCastMicrokernelSettings {
    /// Default (sole) setting.
    pub const DEFAULT: Self = Self;
}

impl Display for UnitStridedCastMicrokernelSettings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("default")
    }
}

/// Unit-scope microkernel casting one element from a strided floating-point tensor into a
/// row-major destination tensor ([`strided_cast`](Self::strided_cast)).
///
/// # Assumptions
///
/// - `src` and `dst` have equal rank and shape, with `dst` laid out contiguously in row-major
///   order.
/// - `element` is strictly less than the total element count of `dst`.
///
/// # Guarantees
///
/// - Writes `dst[element]` with `src` read at the multi-dimensional coordinate of `element`
///   through `src`'s own strides, cast to `D`.
/// - Issues no barrier and runs on every device.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct UnitStridedCastMicrokernel;

impl Microkernel for UnitStridedCastMicrokernel {
    type WorkItem = ();
    type Settings = UnitStridedCastMicrokernelSettings;
    type Operand = UnitStridedCastOperand;
    type CubeSpace = ();

    const DECLINE: &'static str = "the unit strided cast microkernel runs on every device";

    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        vec![UnitStridedCastMicrokernelSettings::DEFAULT]
    }

    fn candidates(
        _hw: &Hardware,
        _item: &(),
        _settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        core::iter::once(Self)
    }

    fn vectorize(&self, _space: &(), vectorization: &mut Vectorization<UnitStridedCastOperand>) {
        for operand in [UnitStridedCastOperand::Src, UnitStridedCastOperand::Dst] {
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
            registers: STRIDED_CAST_REGISTER_COUNT,
        });
    }
}

#[cube]
impl UnitStridedCastMicrokernel {
    /// Writes `dst[element]` with `src` read at the coordinate of `dst`'s row-major `element`
    /// through `src`'s strides, cast from `S` to `D`.
    pub fn strided_cast<S: Float, D: Float>(src: &Tensor<S>, dst: &mut Tensor<D>, element: usize) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use cubek_std::devices;

    #[test]
    fn runs_on_featureless_hardware() {
        let mk = UnitStridedCastMicrokernel::best(
            &devices::wgpu_no_subgroups(),
            &(),
            &UnitStridedCastMicrokernelSettings::DEFAULT,
        );
        assert_eq!(mk, Ok(UnitStridedCastMicrokernel));
    }
}
