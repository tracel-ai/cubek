use super::kernel::plane_split_keys_merge_attention_kernel;
use crate::kernels::{
    ATTENTION_EXTENT_EMPTY, AttentionBinder, AttentionMergeArgs, AttentionPartialSlots,
    AttentionRoutineProblem,
};
use core::fmt::{self, Display};
use cubecl::ir::ElemType;
use cubecl::tile::launch::{CopyEngine, Decline, MoveFill, VectorRequirement, Vectorization};
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Levels, Partitioning, Space};
use cubecl::tune::Work;
use cubek_microkernel::attention::{B, G, KV, Q};
use cubek_microkernel::split_keys_merge::SlotShape;
use cubek_microkernel::split_keys_merge::hypercube::HypercubeMergeShape;
use cubek_std::Hardware;
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, CubeStaging, GlobalStream, KernelEstimate, Microkernel,
    UnitWork,
};
use cubek_std::routine::{CubeResources, EstimatedProblem, Grid, Routine};

/// The partials a partial attention routine left in slots
/// ([`PartialAttentionRoutine`](crate::kernels::PartialAttentionRoutine)), merged into the output
/// of `batch_count · kv_head_count · group_count · query_count` queries, and into its logsumexp
/// where the tensors ask for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlaneSplitKeysMergeAttentionProblem {
    pub batch_count: usize,
    pub kv_head_count: usize,
    /// Query heads a key head.
    pub group_count: usize,
    pub query_count: usize,
    /// Slots every query's partials lie in.
    pub split_count: usize,
    pub value_dim_count: usize,
    /// The sum's element, the slots' and the logsumexp's, then the output's.
    pub elements: [ElemType; 2],
    /// The width of the lines the partial routine wrote the slots' outputs at.
    pub slot_width: usize,
}

impl PlaneSplitKeysMergeAttentionProblem {
    /// The merge of `split_count` slots a query of `problem`, their outputs' lines `slot_width`
    /// elements wide.
    pub fn of_partials(
        problem: &AttentionRoutineProblem,
        split_count: usize,
        slot_width: usize,
    ) -> Self {
        Self {
            batch_count: problem.batch_count,
            kv_head_count: problem.kv_head_count,
            group_count: problem.group_count,
            query_count: problem.query_count,
            split_count,
            value_dim_count: problem.value_dim_count,
            elements: problem.work_item().written_elements(),
            slot_width,
        }
    }

    /// Queries merged, a cube each.
    pub fn query_total_count(&self) -> usize {
        self.batch_count * self.kv_head_count * self.group_count * self.query_count
    }

    /// Bytes one query's merge reads: every slot's output, max and sum, in the sum's element.
    pub fn one_query_read_bytes(&self) -> usize {
        self.split_count * (self.value_dim_count + 2) * self.elements[0].size()
    }

    /// Bytes one query's merge writes: its output row, in the output's element.
    pub fn one_query_write_bytes(&self) -> usize {
        self.value_dim_count * self.elements[1].size()
    }

    /// What one query's merge reads, writes and computes: its slots and its output row, and the
    /// operations folding them.
    pub fn one_query_work(&self) -> Work {
        Work {
            bytes: self.one_query_read_bytes() + self.one_query_write_bytes(),
            compute_ops: self.split_count * (2 * self.value_dim_count + 4),
        }
    }
}

impl EstimatedProblem for PlaneSplitKeysMergeAttentionProblem {
    /// Every query's slots read once and its output written once.
    fn demand(&self) -> Work {
        let (one, queries) = (self.one_query_work(), self.query_total_count());
        Work {
            bytes: one.bytes * queries,
            compute_ops: one.compute_ops * queries,
        }
    }
}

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
/// ([`plane_split_keys_merge_microkernel()`](fn@cubek_microkernel::split_keys_merge::plane::plane_split_keys_merge_microkernel)),
/// as the merge routine's launch calls it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct PlaneSplitKeysMergeMicrokernel;

impl Microkernel for PlaneSplitKeysMergeMicrokernel {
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

/// The merge routine's knobs: none.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneSplitKeysMergeAttentionRoutineSettings;

impl PlaneSplitKeysMergeAttentionRoutineSettings {
    /// The merge's one setting.
    pub const DEFAULT: Self = Self;
}

impl Display for PlaneSplitKeysMergeAttentionRoutineSettings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("default")
    }
}

/// What the merge compiles: a cube for every query, and how the slots lie.
#[derive(Debug, Clone, PartialEq)]
pub struct PlaneSplitKeysMergeAttentionBlueprint {
    pub partitioning: Partitioning,
    pub merge: HypercubeMergeShape,
}

/// The split-keys merge: a cube of one plane for every query, of every head of the group, key head
/// and batch, merging the slots a partial attention routine left for the query into the output,
/// and into its logsumexp where the tensors ask for it.
///
/// Every query is merged at once, and no cube waits on another. What a prepared attention launches
/// after the partial routine.
///
/// # Guarantees
///
/// `prepare` declines a problem of no query, slot or feature
/// ([`ATTENTION_EXTENT_EMPTY`]), and a device without planes of one precise width.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PlaneSplitKeysMergeAttentionRoutine;

impl Routine for PlaneSplitKeysMergeAttentionRoutine {
    type Problem = PlaneSplitKeysMergeAttentionProblem;
    type Microkernel = PlaneSplitKeysMergeMicrokernel;
    type Settings = PlaneSplitKeysMergeAttentionRoutineSettings;
    type Blueprint = PlaneSplitKeysMergeAttentionBlueprint;
    type Partitioning = Partitioning;

    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        vec![PlaneSplitKeysMergeAttentionRoutineSettings::DEFAULT]
    }

    /// Its own code reads the slots and writes the output through its microkernel alone.
    fn vectorize(
        microkernel: &Self::Microkernel,
        _partitioning: &Partitioning,
        vectorization: &mut Vectorization<PlaneSplitKeysMergeOperand>,
    ) {
        microkernel.vectorize(&(), vectorization);
    }

    fn prepare(
        hw: &Hardware,
        problem: &Self::Problem,
        _settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        if problem.query_total_count() == 0
            || problem.split_count == 0
            || problem.value_dim_count == 0
        {
            return Err(ATTENTION_EXTENT_EMPTY);
        }
        let units = hw.plane_dim()?;
        let merge = HypercubeMergeShape {
            slots: SlotShape {
                units: units as usize,
                val_dim: problem.value_dim_count,
                splits: problem.split_count,
            },
            cubes: problem.split_count,
            seq_q: 1,
        };
        let space = Space::new(&[
            (B, problem.batch_count),
            (KV, problem.kv_head_count),
            (G, problem.group_count),
            (Q, problem.query_count),
        ]);
        let levels = Levels::leaf(&[(Q, 1), (G, 1), (KV, 1), (B, 1)])
            .cubes(&[Q, G])
            .batches(&[B, KV])
            .build();
        let partitioning = Partitioning::new(space, levels);
        let resources = CubeResources {
            plane_width: units,
            shared_memory: 0,
        };
        let grid = Grid::new(hw, &partitioning, resources)?;
        Ok((
            PlaneSplitKeysMergeAttentionBlueprint {
                partitioning,
                merge,
            },
            grid,
        ))
    }

    /// One plane a query reading every slot's output, max and sum, and writing the normalized
    /// output row.
    fn estimate(
        problem: &Self::Problem,
        blueprint: &Self::Blueprint,
        _grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        let sum = problem.elements[0];
        let (splits, value) = (problem.split_count as u64, problem.value_dim_count as u64);
        let read_bytes = problem.one_query_read_bytes() as u64;
        let write_bytes = problem.one_query_write_bytes() as u64;
        let units = blueprint.merge.slots.units.max(1) as u64;
        estimate.staging = Some(CubeStaging {
            shared_reads: 0,
            shared_writes: 0,
            operations: problem.one_query_work().compute_ops as f64,
            reads: vec![GlobalStream {
                bytes: read_bytes,
                run_bytes: (value * sum.size() as u64) as usize,
            }],
            writes: vec![GlobalStream {
                bytes: write_bytes,
                run_bytes: write_bytes as usize,
            }],
            stages: splits.max(1),
            slot_count: 1,
            pipelining: Pipelining::SINGLE,
            engine: CopyEngine::Units,
            fill: MoveFill::AsStored,
            drain_atomics: 0,
        });
        estimate.work = Some(UnitWork {
            instruction: ArithmeticInstruction::Vector,
            registers: ((value / units) * 2 + 8) as u32,
        });
    }
}

impl PlaneSplitKeysMergeAttentionRoutine {
    /// The launch merging every query's partials in `slots` into the output of the tensors
    /// `binder` binds, and into its logsumexp where the tensors ask for it.
    ///
    /// # Assumptions
    ///
    /// `(blueprint, grid)` is what [`prepare`](Routine::prepare) gave for `problem`, the merge of
    /// the slots `slots` holds for the tensors.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the device refuses the grid `prepare` admitted.
    pub fn bind<'a>(
        binder: &AttentionBinder<'a>,
        slots: &AttentionPartialSlots,
        problem: &PlaneSplitKeysMergeAttentionProblem,
        (blueprint, grid): (PlaneSplitKeysMergeAttentionBlueprint, Grid),
    ) -> Result<impl FnOnce() + 'a, Decline> {
        let client = binder.tensors().client();
        let partitioning = &blueprint.partitioning;
        let launcher = grid.launcher(client, || {
            (
                partitioning.clone().all_dynamic(),
                partitioning.space().clone(),
            )
        })?;
        let walk = launcher.partitioning_arg();
        let AttentionMergeArgs {
            out,
            logsumexp,
            slots: [slot_out, slot_max, slot_sum],
        } = binder.merge_args(slots);
        let (slot_width, elements) = (problem.slot_width, problem.elements);
        // SAFETY: a plane for every query, of its cube's region, reads that query's slots, all
        // written by the launch before, and writes that query of the output at its own strides.
        Ok(move || unsafe {
            plane_split_keys_merge_attention_kernel::launch_unchecked(
                client,
                grid.launch.cube_count,
                grid.launch.cube_dim,
                slot_width,
                out,
                logsumexp.into(),
                slot_out,
                slot_max,
                slot_sum,
                walk,
                blueprint.merge,
                elements,
            );
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::FloatKind;
    use cubecl::prelude::{CubeCount, CubeDim};
    use cubek_std::devices;

    /// Two sequences of three key heads of two heads of five queries, eight slots of 96 features
    /// each.
    const PROBLEM: PlaneSplitKeysMergeAttentionProblem = PlaneSplitKeysMergeAttentionProblem {
        batch_count: 2,
        kv_head_count: 3,
        group_count: 2,
        query_count: 5,
        split_count: 8,
        value_dim_count: 96,
        elements: [
            ElemType::Float(FloatKind::F32),
            ElemType::Float(FloatKind::F16),
        ],
        slot_width: 4,
    };

    /// A cube for every query, at `(q, g, b · kv)`, each of one plane.
    #[test]
    fn a_cube_merges_each_query() {
        let hw = devices::h100();
        let settings = PlaneSplitKeysMergeAttentionRoutineSettings::DEFAULT;

        let (blueprint, grid) =
            PlaneSplitKeysMergeAttentionRoutine::prepare(&hw, &PROBLEM, &settings)
                .expect("the merge should prepare on a device with planes");

        assert!(matches!(grid.launch.cube_count, CubeCount::Static(5, 2, 6)));
        assert_eq!(grid.launch.cube_dim, CubeDim::new_1d(32));
        assert_eq!(blueprint.merge.slots.splits, 8);
    }

    /// The merge reads the plane feature alone: lacking every feature, it declines for planes.
    #[test]
    fn declines_on_a_featureless_device() {
        let hw = devices::lacking_every_feature(devices::h100());
        let settings = PlaneSplitKeysMergeAttentionRoutineSettings::DEFAULT;

        let declined = PlaneSplitKeysMergeAttentionRoutine::prepare(&hw, &PROBLEM, &settings);

        assert_eq!(declined.err(), Some(Decline::PlanesUnavailable));
    }

    /// A merge of no slot, no query or no value declines.
    #[test]
    fn a_merge_of_an_empty_extent_declines() {
        let hw = devices::h100();
        let settings = PlaneSplitKeysMergeAttentionRoutineSettings::DEFAULT;
        let empty = [
            PlaneSplitKeysMergeAttentionProblem {
                split_count: 0,
                ..PROBLEM
            },
            PlaneSplitKeysMergeAttentionProblem {
                query_count: 0,
                ..PROBLEM
            },
            PlaneSplitKeysMergeAttentionProblem {
                value_dim_count: 0,
                ..PROBLEM
            },
        ];
        for problem in empty {
            let declined = PlaneSplitKeysMergeAttentionRoutine::prepare(&hw, &problem, &settings);

            assert_eq!(declined.err(), Some(ATTENTION_EXTENT_EMPTY), "{problem:?}");
        }
    }
}
