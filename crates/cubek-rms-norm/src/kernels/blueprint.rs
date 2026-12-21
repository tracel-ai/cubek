//! An RMS-norm launch's compile-time decisions.

use crate::kernels::{RmsNormPartitioning, RmsNormRoutineProblem};
use cubecl::tile::launch::Vectorization;
use cubek_compose::CompositionBlueprint;
use cubek_microkernel::row_reduce::RowReduceOperand;
use cubek_microkernel::row_store::CubeStage;
use cubek_std::Hardware;

/// What a launch of this kind compiles: the microkernel, the partitioning that places its rows,
/// the one width every operand binds at (each is read a line at a time beside the others), and
/// the stage a cube writes its rows into before they reach a packed output.
///
/// One type for every routine of this kind, named per routine by an alias: what differs between
/// them is the microkernel.
#[derive(Debug, Clone)]
pub struct RmsNormBlueprint<M> {
    pub microkernel: M,
    pub partitioning: RmsNormPartitioning,
    pub width: usize,
    pub stage: CubeStage,
    /// Prebuilt compile-time composition blueprint cached by `prepare` to avoid rebuilding on
    /// dispatch.
    pub composed: Option<CompositionBlueprint>,
}

impl<M: PartialEq> PartialEq for RmsNormBlueprint<M> {
    fn eq(&self, other: &Self) -> bool {
        self.microkernel == other.microkernel
            && self.partitioning == other.partitioning
            && self.width == other.width
            && self.stage == other.stage
    }
}

impl<M: Eq> Eq for RmsNormBlueprint<M> {}

impl<M> RmsNormBlueprint<M> {
    /// `microkernel` placed by `partitioning`: the blueprint once its width is settled.
    ///
    /// To the requirements the routine and its microkernel enqueued in `vectorization`, the
    /// binding adds its own: each operand's buffer alignment, where its view starts, and the
    /// masking of every operand where the tiles overhang the row. The operands then bind at the
    /// widest width this device reads their element in that they all admit.
    ///
    /// # Assumptions
    ///
    /// - `microkernel` was chosen at the problem's widest width
    ///   ([`widest_width`](crate::kernels::RmsNormRoutineProblem::widest_width)).
    ///
    /// # Guarantees
    ///
    /// - A width at most that one and dividing it, which every operand admits, and the stage the
    ///   store asks of the cube's box.
    pub fn new(
        hw: &Hardware,
        problem: &RmsNormRoutineProblem,
        microkernel: M,
        partitioning: RmsNormPartitioning,
        mut vectorization: Vectorization<RowReduceOperand>,
    ) -> Self {
        for requirement in problem.binding_requirements() {
            vectorization.require(requirement);
        }
        for operand in RowReduceOperand::ALL {
            if let Some(mask) = problem.store.mask(operand, partitioning.as_tile()) {
                vectorization.require(mask);
            }
        }
        let width = vectorization.width(RowReduceOperand::Input, |_| {
            hw.vector_ceiling(problem.element)
        });
        let stage = problem.store.cube_stage(&partitioning.cube_box());
        Self {
            microkernel,
            partitioning,
            width,
            stage,
            composed: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::kernels::RmsNormPartitioning;
    use crate::kernels::{
        CubeGroupsRmsNormRoutine, CubeRmsNormRoutine, PlaneRmsNormRoutine, RmsNormRoutineProblem,
    };
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_microkernel::row_store::WIDTH;
    use cubek_std::devices;
    use cubek_std::routine::Routine;

    /// No setting of any routine overhangs a plain row, whatever its width: a run is whole lines
    /// of the row and divides it. What keeps
    /// [`RowStore::mask`](cubek_microkernel::row_store::RowStore::mask)'s plain arm unreached, so
    /// an output no wide masked line binds (a row stored in a product's tiles) never meets one;
    /// a setting that overhangs fails here before a launch does.
    #[test]
    fn no_setting_overhangs_a_plain_row() {
        let element = ElemType::Float(FloatKind::F16);
        let overhangs =
            |partitioning: &RmsNormPartitioning| partitioning.as_tile().overhangs(WIDTH);
        // Each routine prepares somewhere, so the check is never vacuous.
        let mut prepared = [0usize; 3];
        for hw in [
            devices::strix_halo(),
            devices::rdna_range(),
            devices::cdna_wave64(),
            devices::wgpu_no_subgroups(),
            devices::cpu_12(),
        ] {
            for (rows, dim) in [(1, 96), (1, 1003), (7, 2560), (3, 4097), (1, 11008)] {
                let problem = RmsNormRoutineProblem::dense(rows, dim, element);
                for settings in CubeRmsNormRoutine::settings(&hw) {
                    if let Ok((blueprint, _)) =
                        CubeRmsNormRoutine::prepare(&hw, &problem, &settings)
                    {
                        assert!(
                            !overhangs(&blueprint.partitioning),
                            "cube {dim} {settings:?}"
                        );
                        prepared[0] += 1;
                    }
                }
                for settings in CubeGroupsRmsNormRoutine::settings(&hw) {
                    if let Ok((blueprint, _)) =
                        CubeGroupsRmsNormRoutine::prepare(&hw, &problem, &settings)
                    {
                        assert!(
                            !overhangs(&blueprint.partitioning),
                            "groups {dim} {settings:?}"
                        );
                        prepared[1] += 1;
                    }
                }
                for settings in PlaneRmsNormRoutine::settings(&hw) {
                    if let Ok((blueprint, _)) =
                        PlaneRmsNormRoutine::prepare(&hw, &problem, &settings)
                    {
                        assert!(
                            !overhangs(&blueprint.partitioning),
                            "plane {dim} {settings:?}"
                        );
                        prepared[2] += 1;
                    }
                }
            }
        }
        assert!(prepared.iter().all(|&count| count > 0), "{prepared:?}");
    }
}
