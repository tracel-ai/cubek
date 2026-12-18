use super::microkernel::{PlaneSplitKeysMergeMicrokernel, PlaneSplitKeysMergeOperand};
use crate::kernels::{
    ATTENTION_EXTENT_EMPTY, AttentionBinder, AttentionMergeArgs, AttentionPartialSlots,
    AttentionRoutineProblem,
};
use core::fmt::{self, Display};
use cubecl::ir::ElemType;
use cubecl::prelude::ComptimeOptionArgs;
use cubecl::tile::launch::StoredTileOperand;
use cubecl::tile::launch::{CopyEngine, Decline, MoveFill, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Levels, Partitioning, Space};
use cubecl::tune::Work;
use cubek_compose::{
    AttentionMicrokernel, CompositionBlueprint, KernelOperandsLaunch, MicrokernelNode,
    RawOutputsLaunch, RawTensorLaunch, VoidDestination, plane_composition_kernel,
};
use cubek_microkernel::attention::{B, G, KV, Q};
use cubek_microkernel::split_keys_merge::plane::PlaneSplitKeysMergeMicrokernel as MergeMicrokernel;
use cubek_std::Hardware;
use cubek_std::microkernel::{
    ArithmeticInstruction, CubeStaging, GlobalStream, KernelEstimate, Microkernel, UnitWork,
};
use cubek_std::routine::{CubeResources, EstimatedProblem, Grid, Routine};
use cubek_std::scope::Scope;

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
    /// The preferred vector width (in scalars) at which the merge reads `slot_out`.
    pub slot_width_scalars: usize,
    /// Element-stride alignment of the destination `out` buffer.
    pub out_alignment: ElemAlignment,
    /// Byte offset where the destination `out` buffer view starts past its allocation's start.
    pub out_start_bytes: u64,
}

impl PlaneSplitKeysMergeAttentionProblem {
    /// The merge of `split_count` slots a query of `problem`, their outputs' lines
    /// `slot_width_scalars` elements wide.
    pub fn of_partials(
        problem: &AttentionRoutineProblem,
        split_count: usize,
        slot_width_scalars: usize,
    ) -> Self {
        Self {
            batch_count: problem.batch_count,
            kv_head_count: problem.kv_head_count,
            group_count: problem.group_count,
            query_count: problem.query_count,
            split_count,
            value_dim_count: problem.value_dim_count,
            elements: problem.work_item().written_elements(),
            slot_width_scalars,
            out_alignment: problem.elem_alignments.out,
            out_start_bytes: problem.start_bytes.out,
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

/// What the merge compiles: a cube for every query, how the slots lie, and the resolved vector
/// widths for reading `slot_out` and writing `out`.
#[derive(Debug, Clone, PartialEq)]
pub struct PlaneSplitKeysMergeAttentionBlueprint {
    pub partitioning: Partitioning,
    pub merge: MergeMicrokernel,
    pub slot_width_scalars: usize,
    pub out_width_scalars: usize,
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
        let merge = MergeMicrokernel::counted(
            units as usize,
            problem.value_dim_count,
            problem.split_count,
            1,
        );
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
        let slot_ceiling = problem
            .slot_width_scalars
            .min(hw.vector_ceiling(problem.elements[0]));
        let slot_width_scalars =
            widest_power_of_two_dividing(slot_ceiling, problem.value_dim_count);
        let out_start =
            ElemAlignment::at_start(problem.out_start_bytes, problem.elements[1].size());
        let out_ceiling = slot_width_scalars.min(hw.vector_ceiling(problem.elements[1]));
        let out_width_scalars =
            widest_power_of_two_admitted(out_ceiling, problem.out_alignment, out_start);
        Ok((
            PlaneSplitKeysMergeAttentionBlueprint {
                partitioning,
                merge,
                slot_width_scalars,
                out_width_scalars,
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
        let units = blueprint.merge.units().max(1) as u64;
        estimate.staging = Some(CubeStaging {
            shared_reads: 0,
            shared_writes: 0,
            operations: problem.one_query_work().compute_ops as f64,
            reads: vec![GlobalStream::new(
                read_bytes,
                (value * sum.size() as u64) as usize,
            )],
            writes: vec![GlobalStream::new(write_bytes, write_bytes as usize)],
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
        let (slot_width, out_width, elements) = (
            blueprint.slot_width_scalars,
            blueprint.out_width_scalars,
            problem.elements,
        );
        let composed = CompositionBlueprint::single(
            Scope::Plane,
            partitioning.clone().all_dynamic(),
            MicrokernelNode::Attention(AttentionMicrokernel::PlaneSplitKeysMerge(blueprint.merge)),
        );
        let [sum_elem, out_elem] = elements;
        let raw_out = RawOutputsLaunch::attention_slots(
            RawTensorLaunch::vectorized(slot_out, sum_elem, slot_width),
            RawTensorLaunch::scalar(slot_max, sum_elem),
            RawTensorLaunch::scalar(slot_sum, sum_elem),
            Some(RawTensorLaunch::vectorized(out, out_elem, out_width)),
            logsumexp.map(|t| RawTensorLaunch::scalar(t, sum_elem)),
        );
        // SAFETY: a plane for every query, of its cube's region, reads that query's slots, all
        // written by the launch before, and writes that query of the output at its own strides.
        Ok(move || unsafe {
            plane_composition_kernel::launch_unchecked::<VoidDestination, StoredTileOperand>(
                client,
                grid.launch.cube_count,
                grid.launch.cube_dim,
                slot_width,
                KernelOperandsLaunch::empty(),
                ComptimeOptionArgs::None,
                ComptimeOptionArgs::None,
                ComptimeOptionArgs::None,
                ComptimeOptionArgs::Some(raw_out),
                walk,
                composed,
                [sum_elem, out_elem, out_elem, out_elem],
            );
        })
    }
}

/// Largest power of two not exceeding `n` (clamped at `1`).
fn highest_power_of_two_at_most(n: usize) -> usize {
    match n {
        0 | 1 => 1,
        n => 1usize << n.ilog2(),
    }
}

/// Largest power of two `<= ceiling` dividing `extent`.
fn widest_power_of_two_dividing(ceiling: usize, extent: usize) -> usize {
    let mut width = highest_power_of_two_at_most(ceiling);
    while width > 1 && !extent.is_multiple_of(width) {
        width /= 2;
    }
    width
}

/// Largest power of two `<= ceiling` admitted by both `alignment` and `start`.
fn widest_power_of_two_admitted(
    ceiling: usize,
    alignment: ElemAlignment,
    start: ElemAlignment,
) -> usize {
    let mut width = highest_power_of_two_at_most(ceiling);
    while width > 1 && !(alignment.admits(width) && start.admits(width)) {
        width /= 2;
    }
    width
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
        slot_width_scalars: 4,
        out_alignment: ElemAlignment::ONE,
        out_start_bytes: 0,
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
        assert_eq!(blueprint.merge.splits(), 8);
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

    /// Vectorization resolves `slot_width_scalars` and `out_width_scalars` against `dv`, output
    /// stride alignment, start byte offset, and the device's vector ceiling.
    #[test]
    fn resolves_slot_and_output_vector_widths_from_alignment_and_device() {
        let hw = devices::h100();
        let settings = PlaneSplitKeysMergeAttentionRoutineSettings::DEFAULT;

        let aligned = PlaneSplitKeysMergeAttentionProblem {
            out_alignment: ElemAlignment::dense_rows(96),
            ..PROBLEM
        };
        let (bp, _) = PlaneSplitKeysMergeAttentionRoutine::prepare(&hw, &aligned, &settings)
            .expect("aligned dense output prepares");
        assert_eq!((bp.slot_width_scalars, bp.out_width_scalars), (4, 4));

        let half_aligned_start = PlaneSplitKeysMergeAttentionProblem {
            out_start_bytes: 4,
            ..aligned
        };
        let (bp, _) =
            PlaneSplitKeysMergeAttentionRoutine::prepare(&hw, &half_aligned_start, &settings)
                .expect("4-byte start prepares for f16");
        assert_eq!((bp.slot_width_scalars, bp.out_width_scalars), (4, 2));

        let unaligned_start = PlaneSplitKeysMergeAttentionProblem {
            out_start_bytes: 2,
            ..aligned
        };
        let (bp, _) =
            PlaneSplitKeysMergeAttentionRoutine::prepare(&hw, &unaligned_start, &settings)
                .expect("2-byte start prepares for f16");
        assert_eq!((bp.slot_width_scalars, bp.out_width_scalars), (4, 1));

        let (bp, _) = PlaneSplitKeysMergeAttentionRoutine::prepare(&hw, &PROBLEM, &settings)
            .expect("non-contiguous output prepares with scalar fallback");
        assert_eq!((bp.slot_width_scalars, bp.out_width_scalars), (4, 1));

        let odd_dv = PlaneSplitKeysMergeAttentionProblem {
            value_dim_count: 5,
            out_alignment: ElemAlignment::dense_rows(5),
            ..PROBLEM
        };
        let (bp, _) = PlaneSplitKeysMergeAttentionRoutine::prepare(&hw, &odd_dv, &settings)
            .expect("odd dv falls back to scalar widths");
        assert_eq!((bp.slot_width_scalars, bp.out_width_scalars), (1, 1));

        let mut narrow_hw = hw.clone();
        std::sync::Arc::make_mut(&mut narrow_hw.properties)
            .hardware
            .max_vector_size = 2;
        let (bp, _) = PlaneSplitKeysMergeAttentionRoutine::prepare(&narrow_hw, &aligned, &settings)
            .expect("narrow vector ceiling clamps widths");
        assert_eq!((bp.slot_width_scalars, bp.out_width_scalars), (2, 2));
    }
}
