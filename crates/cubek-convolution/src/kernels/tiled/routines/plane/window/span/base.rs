use super::super::rows::WindowRows;
use super::settings::PlaneWindowSpanConvSettings;
use crate::kernels::tiled::{
    ConvDecline, ConvPartitioning, ConvProblem, ConvSpanProblem, PlaneWindowConvSettings, UnitBlock,
};
use cubecl::tile::launch::{Decline, Vectorization};
use cubecl::tile::space::CubeOrder;
use cubek_matmul::kernels::UnitRegistersMatmulRoutineSettings;
use cubek_microkernel::matmul::MatmulOperand;
use cubek_microkernel::matmul::cube::MatmulPlaneLayout;
use cubek_microkernel::matmul::unit::UnitRegistersMatmulMicrokernel;
use cubek_std::Hardware;
use std::borrow::Cow;

/// The rows of sequences packed into one input: a cube for every block of a span's rows, as many
/// as the shapes bound ([`BlockSlots`](super::BlockSlots)), each finding its block in the span
/// table. A span's first block reads the past from the ring and, once its cube has read, advances
/// it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpanRows;

/// Whether the taps of a span reach before its first row, into the sequence's ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadsRing(pub bool);

impl SpanRows {
    /// Planes along the rows of a cube's box at the middle setting.
    const ROW_PLANE_COUNT: usize = 4;
}

impl WindowRows for SpanRows {
    type Problem = ConvSpanProblem;
    type Settings = PlaneWindowSpanConvSettings;
    type Rows = ReadsRing;

    /// The largest block of the problem's form, then one cell, each over one, four and a full
    /// cube's planes along the rows: the shallowest box that holds the past serves first, so a
    /// block of one row idles the fewest planes.
    fn settings(hw: &Hardware) -> Vec<PlaneWindowSpanConvSettings> {
        let base = UnitRegistersMatmulRoutineSettings::cpu_col_rhs(hw);
        let full = hw.full_cube_planes();
        let mut row_planes = vec![1, Self::ROW_PLANE_COUNT.min(full), full];
        row_planes.dedup();
        [UnitBlock::Largest, UnitBlock::OneCell]
            .into_iter()
            .flat_map(|block| {
                row_planes
                    .iter()
                    .map(move |&along_m| PlaneWindowSpanConvSettings {
                        block,
                        planes: MatmulPlaneLayout::new(along_m, 1),
                        blocks_per_plane: base.blocks_per_plane,
                    })
            })
            .collect()
    }

    fn window_settings(settings: &PlaneWindowSpanConvSettings) -> PlaneWindowConvSettings {
        PlaneWindowConvSettings {
            block: settings.block,
            planes: settings.planes,
            blocks_per_plane: settings.blocks_per_plane,
            cube_order: CubeOrder::RowMajor,
        }
    }

    fn conv(problem: &ConvSpanProblem) -> &ConvProblem {
        &problem.conv
    }

    fn check(hw: &Hardware, problem: &ConvSpanProblem) -> Result<(), Decline> {
        problem.check(hw).map_err(Into::into)
    }

    /// A batch of one block for every slot, which declines a past that reaches beyond one box:
    /// only the first block's box reads the ring before it advances.
    fn box_problem(
        problem: &ConvSpanProblem,
        box_row_count: usize,
    ) -> Result<Cow<'_, ConvProblem>, Decline> {
        match problem.past_row_count() > box_row_count {
            true => Err(ConvDecline::SpanBlockRows.into()),
            false => Ok(Cow::Owned(problem.over_slots_of_box_rows(box_row_count))),
        }
    }

    fn partitioning(
        _: &Hardware,
        problem: &ConvProblem,
        microkernel: &UnitRegistersMatmulMicrokernel,
        blocks_per_plane: usize,
        settings: &PlaneWindowConvSettings,
    ) -> ConvPartitioning {
        ConvPartitioning::block_slots(problem, microkernel, blocks_per_plane, settings.planes)
    }

    fn vectorize_rows(problem: &ConvSpanProblem, vectorization: &mut Vectorization<MatmulOperand>) {
        for requirement in problem.ring_requirements() {
            vectorization.require(requirement);
        }
    }

    fn rows(problem: &ConvSpanProblem) -> ReadsRing {
        ReadsRing(problem.past_row_count() > 0)
    }
}

#[cfg(test)]
mod tests;
