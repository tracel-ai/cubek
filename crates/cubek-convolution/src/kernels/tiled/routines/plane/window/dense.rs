use super::deal::PlaneDeal;
use super::rows::WindowRows;
use super::settings::{PlaneWindowConvSettings, UnitBlock};
use crate::kernels::tiled::{ConvBias, ConvDecline, ConvPartitioning, ConvProblem};
use cubecl::tile::Dimension;
use cubecl::tile::launch::{Decline, Vectorization};
use cubek_matmul::kernels::UnitRegistersMatmulRoutineSettings;
use cubek_microkernel::matmul::MatmulOperand;
use cubek_microkernel::matmul::unit::UnitRegistersMatmulMicrokernel;
use cubek_std::Hardware;
use std::borrow::Cow;

/// The rows of the image's output: each plane of the launch owns a box of it, laid by the plane
/// deal, and a plane past the output on a bounded dimension computes nothing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DenseRows;

impl WindowRows for DenseRows {
    type Problem = ConvProblem;
    type Settings = PlaneWindowConvSettings;
    /// The dimensions the planes are laid over, in the order their extents are passed: a plane
    /// past the end of one has nothing to do.
    type Rows = Vec<Dimension>;

    /// The largest block of the problem's form, then one cell, on the planes, blocks per plane and
    /// cube order the matmul states for a CPU runtime
    /// ([`UnitRegistersMatmulRoutineSettings::cpu_col_rhs`]), which this floor takes on every
    /// device.
    fn settings(hw: &Hardware) -> Vec<PlaneWindowConvSettings> {
        let base = UnitRegistersMatmulRoutineSettings::cpu_col_rhs(hw);
        [UnitBlock::Largest, UnitBlock::OneCell]
            .map(|block| PlaneWindowConvSettings {
                block,
                planes: base.planes,
                blocks_per_plane: base.blocks_per_plane,
                cube_order: base.cube_order,
            })
            .to_vec()
    }

    fn window_settings(settings: &PlaneWindowConvSettings) -> PlaneWindowConvSettings {
        *settings
    }

    fn conv(problem: &ConvProblem) -> &ConvProblem {
        problem
    }

    /// A bias has no output channel of a depthwise forward to read along.
    fn check(_: &Hardware, problem: &ConvProblem) -> Result<(), Decline> {
        match problem.roles().grouping.is_depthwise() && problem.bias == ConvBias::PerChannel {
            true => Err(ConvDecline::Depthwise.into()),
            false => Ok(()),
        }
    }

    fn box_problem(problem: &ConvProblem, _: usize) -> Result<Cow<'_, ConvProblem>, Decline> {
        Ok(Cow::Borrowed(problem))
    }

    fn partitioning(
        hw: &Hardware,
        problem: &ConvProblem,
        microkernel: &UnitRegistersMatmulMicrokernel,
        blocks_per_plane: usize,
        settings: &PlaneWindowConvSettings,
    ) -> ConvPartitioning {
        let planes = settings.planes;
        let order = PlaneDeal::for_blocks(hw, problem, microkernel, blocks_per_plane, planes)
            .order(&problem.roles(), planes.along_n.get(), settings.cube_order);
        ConvPartitioning::unit_registers(problem, microkernel, blocks_per_plane, order)
    }

    fn vectorize_rows(_: &ConvProblem, _: &mut Vectorization<MatmulOperand>) {}

    fn rows(problem: &ConvProblem) -> Vec<Dimension> {
        problem.roles().plane_dimensions().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::ConvolutionOperation;
    use crate::eval::benchmarks::{Conv2dElement, Conv2dProblem};
    use crate::kernels::tiled::routines::test_support::{cpu, dense};

    #[test]
    fn dense_rows_declines_a_depthwise_bias_before_sizing_a_block() {
        let problem = ConvProblem {
            group_count: 64,
            in_channel_count: 1,
            out_channel_count: 1,
            bias: ConvBias::PerChannel,
            ..ConvProblem::from(&Conv2dProblem {
                operation: ConvolutionOperation::Forward,
                input_shape: [1, 64, 9, 9],
                weight_shape: [16, 64, 3, 3],
                element: Conv2dElement::F32,
                ..dense()
            })
        };
        let refusal = DenseRows::check(&cpu(12, 12), &problem).err();
        assert_eq!(refusal, Some(ConvDecline::Depthwise.into()));
    }
}
