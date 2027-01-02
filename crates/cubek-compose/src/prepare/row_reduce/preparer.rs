//! Scope-indexed launch preparer ([`RowReducePreparer`]) for plane, cube, and cube-groups fused
//! row-reduction stages.

use core::num::NonZeroUsize;

use cubecl::tile::launch::Decline;
use cubecl::tile::space::{ComputeScope, CubeOrder, PlaneOrder};
use cubecl::tile::{Dimension, Level, Levels, Partitioning};
use cubek_microkernel::row_reduce::cube::{
    CubeGroupsRowReduceMicrokernel, CubeGroupsRowReduceMicrokernelSettings,
    CubeRowReduceMicrokernel, CubeRowReduceMicrokernelSettings,
};
use cubek_microkernel::row_reduce::plane::{
    PlaneRowReduceMicrokernel, PlaneRowReduceMicrokernelSettings,
};
use cubek_microkernel::row_reduce::{B, D, R, RowReduceProgram, RowReduceWorkItem};
use cubek_microkernel::row_store::{OwnerMemory, RowStore};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;
use cubek_std::routine::CubeResources;
use cubek_std::scope::Scope;
use cubek_std::sink::SinkContract;

use crate::planning::{MicrokernelNode, ReduceMicrokernel, StagePlan};
use crate::prepare::extract::StageLaunch;
use crate::prepare::row_reduce::dot::{RowDotPreparer, RowDotSpecs};
use crate::prepare::row_reduce::specs::RowReduceSpecs;
use crate::prepare::row_store::RowStorePreparer;
use crate::prepare::stage::PreparedStage;
use crate::settings::{CubeCompositionSettings, CubeRowReduceMode, PlaneCompositionSettings};

/// Decline reason when a plane-scope row reduction is asked to write through an encoded store.
pub const ENCODED_STORE_NEEDS_CUBE: &str =
    "plane row reduction requires a plain output store; encoded stores require cube scope";
/// Declined when a row reduction with fused `amax` output uses an encoded output store.
pub const ROW_REDUCE_AMAX_NEEDS_PLAIN_STORE: Decline = Decline::Unserved {
    why: "fused row-reduce amax requires a plain output store",
};
/// Declined when a row reduction with fused `amax` output targets a device lacking global `u32`
/// atomic load-store and max.
pub const ROW_REDUCE_AMAX_ATOMIC_UNSUPPORTED: Decline = Decline::Unserved {
    why: "fused row-reduce amax requires global u32 atomic load-store and max",
};

/// Pure launch preparer for plane, cube, and cube-groups fused row-reduction stages.
pub struct RowReducePreparer;

impl RowReducePreparer {
    /// Returns `true` when `program` either needs no `amax` output or `hw` supports global `u32`
    /// atomic load-store and max.
    pub fn supports_amax_on(hw: &Hardware, program: RowReduceProgram) -> bool {
        program.supports_amax_on(hw)
    }

    /// Returns `true` when `specs` satisfies all `amax` store and atomic-hardware prerequisites on
    /// `hw`.
    pub fn supports_amax_stage(hw: &Hardware, specs: &RowReduceSpecs) -> bool {
        check_amax_support(hw, specs).is_ok()
    }

    /// Prepares a plane-scope unit-per-row dot-product `stage` on `hw`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when `hw` lacks a committed plane width, `reduce_count == 0`, or the
    /// launch grid or `contract` cannot fit.
    pub fn prepare_plane_row_dot(
        hw: &Hardware,
        stage: &StagePlan,
        specs: &RowDotSpecs,
        settings: &PlaneCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        RowDotPreparer::prepare_plane(hw, stage, specs, settings, contract, include_estimate)
    }

    /// Prepares a plane-scope fused row-reduction `stage` on `hw`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if `stage` is not a plain-store row reduction, `hw` lacks a committed
    /// plane width, `amax` prerequisites are unmet, or the launch grid or `contract` cannot fit.
    pub fn prepare_plane(
        hw: &Hardware,
        stage: &StagePlan,
        settings: &PlaneCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        let specs = RowReduceSpecs::extract(stage)?;
        if specs.store != RowStore::Plain {
            return Err(Decline::Unserved {
                why: ENCODED_STORE_NEEDS_CUBE,
            });
        }
        check_amax_support(hw, &specs)?;
        let item = specs.widest_width(hw, stage);
        let microkernel =
            PlaneRowReduceMicrokernel::best(hw, &item, &PlaneRowReduceMicrokernelSettings)?;
        let planes = settings.planes_per_cube_count as usize;
        let levels = Levels::leaf(&[(R, 1), (D, specs.dim_count)])
            .launch_planes(
                &[R, B],
                PlaneOrder::new(&[(R, planes)], CubeOrder::RowMajor),
            )
            .build();
        let partitioning = Partitioning::new(specs.work_space(), levels);
        let width = specs.settled_width(hw, stage, &partitioning, |v| {
            microkernel.vectorize(&(), v);
        });
        let settled_item = RowReduceWorkItem {
            lane_count: width,
            ..item
        };
        let rows = partitioning.box_of(ComputeScope::Plane).extent(R) * planes;
        RowStorePreparer::prepare_stage(
            hw,
            stage,
            contract,
            include_estimate,
            StageLaunch {
                scope: Scope::Plane,
                partitioning,
                resources: CubeResources {
                    plane_width: microkernel.lane_count() as u32,
                    shared_memory: 0,
                },
                lane_count: width,
                output_element_count: specs.element_count(),
                out_elem_size_bytes: specs.out_elem_size_bytes,
                supports_sink: specs.supports_sink(),
                workspace_layout: None,
            },
            true,
            RowStore::Plain,
            MicrokernelNode::Reduce(ReduceMicrokernel::PlaneRow(Box::new(microkernel))),
            |grid, estimate| {
                estimate.staging = Some(specs.cube_staging(rows, specs.dim_count));
                microkernel.estimate(&settled_item, &(), grid.planes(), estimate);
            },
        )
    }

    /// Prepares a cube-scope fused row-reduction `stage` on `hw`, dispatching to
    /// [`CubeRowReduceMicrokernel`] or [`CubeGroupsRowReduceMicrokernel`] per
    /// `settings.row_reduce`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if `stage` is not a supported row reduction, `amax` prerequisites are
    /// unmet, the selected microkernel or row store declines on `hw`, or the launch grid or
    /// `contract` cannot fit.
    pub fn prepare_cube(
        hw: &Hardware,
        stage: &StagePlan,
        settings: &CubeCompositionSettings,
        contract: Option<&SinkContract>,
        include_estimate: bool,
    ) -> Result<PreparedStage, Decline> {
        let specs = RowReduceSpecs::extract(stage)?;
        check_amax_support(hw, &specs)?;
        let item = specs.widest_width(hw, stage);
        let target_planes =
            NonZeroUsize::new(settings.planes_per_cube_count as usize).unwrap_or(NonZeroUsize::MIN);
        let plane_mk_settings = CubeRowReduceMicrokernelSettings {
            plane: PlaneRowReduceMicrokernelSettings,
            plane_count: target_planes,
        };

        let plane_microkernel = match settings.row_reduce {
            CubeRowReduceMode::Plane => Some(CubeRowReduceMicrokernel::best(
                hw,
                &item,
                &plane_mk_settings,
            )?),
            CubeRowReduceMode::Auto => {
                CubeRowReduceMicrokernel::best(hw, &item, &plane_mk_settings).ok()
            }
            CubeRowReduceMode::Groups => None,
        };
        match plane_microkernel {
            Some(microkernel) => finalize_cube_row_reduce(
                hw,
                stage,
                contract,
                include_estimate,
                &specs,
                item,
                microkernel,
            ),
            None => finalize_cube_groups_row_reduce(
                hw,
                stage,
                contract,
                include_estimate,
                &specs,
                item,
                settings,
            ),
        }
    }
}

fn build_row_levels(store: RowStore, width: usize, plane_axis: (Dimension, usize)) -> Vec<Level> {
    let leaf_box = [vec![(R, 1)], store.width_dimensions(width)].concat();
    Levels::leaf(&leaf_box)
        .planes(&[plane_axis])
        .cubes(&[R])
        .batches(&[B])
        .build()
}

#[allow(clippy::too_many_arguments, reason = "internal preparation helper")]
fn finalize_cube_row_reduce(
    hw: &Hardware,
    stage: &StagePlan,
    contract: Option<&SinkContract>,
    include_estimate: bool,
    specs: &RowReduceSpecs,
    item: RowReduceWorkItem,
    microkernel: CubeRowReduceMicrokernel,
) -> Result<PreparedStage, Decline> {
    let store = specs.store;
    store.runs_on(hw)?;
    let levels = build_row_levels(
        store,
        microkernel.run_element_count(),
        (store.cut(), microkernel.plane_count()),
    );
    let partitioning = Partitioning::new(specs.work_space(), levels);
    let width = specs.settled_width(hw, stage, &partitioning, |v| {
        microkernel.vectorize(&(), v);
    });
    let settled_item = RowReduceWorkItem {
        lane_count: width,
        ..item
    };
    let stage_bytes = store.stage_bytes(specs.dim_count, specs.write_element());
    RowStorePreparer::prepare_stage(
        hw,
        stage,
        contract,
        include_estimate,
        StageLaunch {
            scope: Scope::Cube,
            partitioning,
            resources: CubeResources {
                plane_width: microkernel.lane_count() as u32,
                shared_memory: microkernel.shared_memory_bytes() + stage_bytes,
            },
            lane_count: width,
            output_element_count: specs.element_count(),
            out_elem_size_bytes: specs.out_elem_size_bytes,
            supports_sink: specs.supports_sink(),
            workspace_layout: None,
        },
        true,
        store,
        MicrokernelNode::Reduce(ReduceMicrokernel::CubeRow {
            microkernel: Box::new(microkernel),
            store,
        }),
        |grid, estimate| {
            estimate.staging = Some(specs.cube_staging(1, microkernel.run_element_count()));
            microkernel.estimate(&settled_item, &(), grid.planes(), estimate);
        },
    )
}

#[allow(clippy::too_many_arguments, reason = "internal preparation helper")]
fn finalize_cube_groups_row_reduce(
    hw: &Hardware,
    stage: &StagePlan,
    contract: Option<&SinkContract>,
    include_estimate: bool,
    specs: &RowReduceSpecs,
    item: RowReduceWorkItem,
    settings: &CubeCompositionSettings,
) -> Result<PreparedStage, Decline> {
    let mk_settings = CubeGroupsRowReduceMicrokernelSettings {
        unit_count: settings
            .units_per_group_count
            .unwrap_or(CubeGroupsRowReduceMicrokernelSettings::DEFAULT.unit_count),
    };
    let microkernel = CubeGroupsRowReduceMicrokernel::best(hw, &item, &mk_settings)?;
    let store = specs.store;
    store.runs_on(hw)?;
    let staged = store.owners_staged(
        hw,
        OwnerMemory {
            staged_elements: specs.dim_count,
            element: specs.write_element(),
            scratch_bytes: microkernel.shared_memory_bytes(),
        },
    );
    let max_by_units = (hw.properties.hardware.max_units_per_cube as usize
        / microkernel.unit_count().max(1))
    .max(1);
    let target_groups =
        NonZeroUsize::new(settings.planes_per_cube_count as usize).unwrap_or(NonZeroUsize::MIN);
    let groups = target_groups.get().min(max_by_units).min(staged).max(1);
    let levels = build_row_levels(store, specs.dim_count, (R, groups));
    let partitioning = Partitioning::new(specs.work_space(), levels);
    let width = specs.settled_width(hw, stage, &partitioning, |v| {
        microkernel.vectorize(&(), v);
    });
    let settled_item = RowReduceWorkItem {
        lane_count: width,
        ..item
    };
    let rows = partitioning.box_of(ComputeScope::Cube).extent(R);
    let stage_bytes = store.stage_bytes(
        groups.saturating_mul(specs.dim_count),
        specs.write_element(),
    );
    RowStorePreparer::prepare_stage(
        hw,
        stage,
        contract,
        include_estimate,
        StageLaunch {
            scope: Scope::Cube,
            partitioning,
            resources: CubeResources {
                plane_width: microkernel.unit_count() as u32,
                shared_memory: groups
                    .saturating_mul(microkernel.shared_memory_bytes())
                    .saturating_add(stage_bytes),
            },
            lane_count: width,
            output_element_count: specs.element_count(),
            out_elem_size_bytes: specs.out_elem_size_bytes,
            supports_sink: specs.supports_sink(),
            workspace_layout: None,
        },
        true,
        store,
        MicrokernelNode::Reduce(ReduceMicrokernel::CubeGroupsRow {
            microkernel: Box::new(microkernel),
            store,
        }),
        |grid, estimate| {
            estimate.staging = Some(specs.cube_staging(rows, specs.dim_count));
            microkernel.estimate(&settled_item, &(), grid.planes(), estimate);
        },
    )
}

fn check_amax_support(hw: &Hardware, specs: &RowReduceSpecs) -> Result<(), Decline> {
    if !specs.program.has_amax_output {
        return Ok(());
    }
    if specs.store != RowStore::Plain {
        return Err(ROW_REDUCE_AMAX_NEEDS_PLAIN_STORE);
    }
    if !RowReducePreparer::supports_amax_on(hw, specs.program) {
        return Err(ROW_REDUCE_AMAX_ATOMIC_UNSUPPORTED);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use cubecl::ir::{ElemType, FloatKind, UIntKind};
    use cubecl::quant::scheme::{
        BlockScale, BlockSize, QuantScheme, QuantStore, QuantValue, ScaleDtype,
    };
    use cubecl::tile::{Monoid, Space};
    use cubek_microkernel::map::{MapOperand, MapStepOp};
    use cubek_microkernel::row_store::RowStore;
    use cubek_std::algebra::Algebra;
    use cubek_std::devices;
    use cubek_std::matmul_dimensions::{K, M};
    use cubek_std::operand::OperandBindingSpec;
    use cubek_std::sink::SinkContract;

    use super::{ROW_REDUCE_AMAX_ATOMIC_UNSUPPORTED, ROW_REDUCE_AMAX_NEEDS_PLAIN_STORE};
    use crate::plan::ExecutionPlan;
    use crate::planning::{MicrokernelNode, ReduceMicrokernel, StagePlan};
    use crate::prepare::StagePreparer;
    use crate::prepare::workspace::WorkspacePolicy;
    use crate::problem::{MapOp, ProblemComposition};
    use crate::settings::{
        CubeCompositionSettings, CubeRowReduceMode, PlaneCompositionSettings, ScopeSettings,
    };

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const U32: ElemType = ElemType::UInt(UIntKind::U32);

    fn scaled_rms_norm_stage(
        hw: &cubek_std::Hardware,
        rows: usize,
        dim: usize,
        out_scheme: QuantScheme,
    ) -> StagePlan {
        let mut pc = ProblemComposition::new(Space::new(&[(M, rows), (K, dim)]));
        let input = pc.input(&[M, K]);
        let weight = pc.input(&[K]);
        let eps = pc.scalar();
        let sq = pc.map(MapOp::Mul, &[input, input]);
        let sum = pc.reduce(sq, Monoid::Sum, &[K]);
        let mean = pc.map(MapOp::DivExtent { dim: K }, &[sum]);
        let rsqrt = pc.map(MapOp::RsqrtEps, &[mean, eps]);
        let norm = pc.map(MapOp::Mul, &[input, rsqrt]);
        let out = pc.map(MapOp::Mul, &[norm, weight]);
        pc.output(out).dynamic(&[M]);

        let out_elem = match out_scheme.store == QuantStore::Native {
            true => F16,
            false => U32,
        };
        let bindings = [
            OperandBindingSpec::plain(input, F16),
            OperandBindingSpec::plain(weight, F16),
            OperandBindingSpec::stored(out, out_elem, out_scheme),
        ];
        let plan = ExecutionPlan::plan(hw, pc, &bindings).expect("scaled rms norm compiles");
        assert_eq!(plan.stages().len(), 1);
        plan.stages()[0].clone()
    }

    fn add_rms_norm_stage(
        hw: &cubek_std::Hardware,
        rows: usize,
        dim: usize,
        with_amax: bool,
        out_scheme: QuantScheme,
    ) -> StagePlan {
        let mut pc = ProblemComposition::new(Space::new(&[(M, rows), (K, dim)]));
        let x = pc.input(&[M, K]);
        let residual = pc.input(&[M, K]);
        let weight = pc.input(&[K]);
        let eps = pc.scalar();
        let added = pc.map(MapOp::Add, &[x, residual]);
        let sq = pc.map(MapOp::Mul, &[added, added]);
        let sum = pc.reduce(sq, Monoid::Sum, &[K]);
        let mean = pc.map(MapOp::DivExtent { dim: K }, &[sum]);
        let rsqrt = pc.map(MapOp::RsqrtEps, &[mean, eps]);
        let norm = pc.map(MapOp::Mul, &[added, rsqrt]);
        let out = pc.map(MapOp::Mul, &[norm, weight]);
        let amax = with_amax.then(|| pc.reduce(out, Algebra::MaxAbs, &[M, K]));
        pc.output(added).output(out);
        if let Some(id) = amax {
            pc.output(id);
        }
        pc.dynamic(&[M]);

        let out_elem = match out_scheme.store == QuantStore::Native {
            true => F16,
            false => U32,
        };
        let bindings: Vec<_> = [
            OperandBindingSpec::plain(x, F16),
            OperandBindingSpec::plain(residual, F16),
            OperandBindingSpec::plain(weight, F16),
            OperandBindingSpec::plain(added, F16),
            OperandBindingSpec::stored(out, out_elem, out_scheme),
        ]
        .into_iter()
        .chain(amax.map(|id| OperandBindingSpec::plain(id, U32)))
        .collect();
        let plan = ExecutionPlan::plan(hw, pc, &bindings).expect("add rms norm compiles");
        assert_eq!(plan.stages().len(), 1);
        plan.stages()[0].clone()
    }

    #[test]
    fn scaled_rms_norm_compiles_to_row_reduce_and_prepares_across_scopes() {
        let plain = QuantScheme::new(QuantValue::F16, QuantStore::Native);
        let h100 = devices::h100();
        let stage_a = scaled_rms_norm_stage(&h100, 4, 256, plain);
        let stage_b = scaled_rms_norm_stage(&h100, 32, 256, plain);
        assert!(stage_a.problem.has_reduction());

        let preparer = StagePreparer::new();
        let plane_default = ScopeSettings::Plane(PlaneCompositionSettings::DEFAULT);
        let cube_default = ScopeSettings::Cube(CubeCompositionSettings::DEFAULT);
        assert!(
            preparer
                .all_settings(&h100, &stage_a)
                .iter()
                .any(|s| matches!(s, ScopeSettings::Plane(_)))
        );
        let p_a = preparer
            .prepare(
                &h100,
                &stage_a,
                &plane_default,
                WorkspacePolicy::Absent,
                None,
                true,
            )
            .expect("plane row reduce prepares");
        let p_b = preparer
            .prepare(
                &h100,
                &stage_b,
                &plane_default,
                WorkspacePolicy::Absent,
                None,
                true,
            )
            .expect("plane row reduce prepares");
        assert!(matches!(
            p_a.blueprint.node_at(0),
            Some(MicrokernelNode::Reduce(ReduceMicrokernel::PlaneRow(mk)))
                if mk.program().aux_input_count == 1 && mk.program().scalar_count == 1
        ));
        assert!(p_a.estimate.as_ref().is_some_and(|e| e.staging.is_some()));
        assert_eq!(p_a.blueprint, p_b.blueprint);

        let tight = SinkContract {
            max_total_unit_count: Some(1),
            ..SinkContract::default()
        };
        assert!(
            preparer
                .prepare(
                    &h100,
                    &stage_a,
                    &plane_default,
                    WorkspacePolicy::Absent,
                    Some(&tight),
                    true,
                )
                .is_err()
        );

        let c_h100 = preparer
            .prepare(
                &h100,
                &stage_a,
                &cube_default,
                WorkspacePolicy::Absent,
                None,
                true,
            )
            .expect("cube row reduce prepares on h100");
        assert!(matches!(
            c_h100.blueprint.node_at(0),
            Some(MicrokernelNode::Reduce(ReduceMicrokernel::CubeRow {
                store: RowStore::Plain,
                ..
            }))
        ));
        assert!(
            c_h100
                .estimate
                .as_ref()
                .is_some_and(|e| e.staging.is_some())
        );

        let no_sub = devices::wgpu_no_subgroups();
        let stage_no_sub = scaled_rms_norm_stage(&no_sub, 4, 256, plain);
        assert!(
            !preparer
                .all_settings(&no_sub, &stage_no_sub)
                .iter()
                .any(|s| matches!(s, ScopeSettings::Plane(_)))
        );
        let c_floor = preparer
            .prepare(
                &no_sub,
                &stage_no_sub,
                &cube_default,
                WorkspacePolicy::Absent,
                None,
                true,
            )
            .expect("cube groups row reduce prepares without subgroups");
        assert!(matches!(
            c_floor.blueprint.node_at(0),
            Some(MicrokernelNode::Reduce(ReduceMicrokernel::CubeGroupsRow {
                store: RowStore::Plain,
                ..
            }))
        ));
        assert!(
            c_floor
                .estimate
                .as_ref()
                .is_some_and(|e| e.staging.is_some())
        );
    }

    #[test]
    fn row_max_centering_prepares_across_plane_cube_and_cube_groups() {
        let build = |hw: &cubek_std::Hardware| {
            let mut pc = ProblemComposition::new(Space::new(&[(M, 16), (K, 256)]));
            let x = pc.input(&[M, K]);
            let row_max = pc.reduce(x, Monoid::Max, &[K]);
            let out = pc.map(MapOp::Sub, &[x, row_max]);
            pc.output(out).dynamic(&[M]);
            let bindings = [
                OperandBindingSpec::plain(x, F32),
                OperandBindingSpec::plain(out, F32),
            ];
            let plan = ExecutionPlan::plan(hw, pc, &bindings).expect("row max centering compiles");
            assert_eq!(plan.stages().len(), 1);
            plan.stages()[0].clone()
        };

        let h100 = devices::h100();
        let stage = build(&h100);
        let preparer = StagePreparer::new();
        let plane = preparer
            .prepare(
                &h100,
                &stage,
                &ScopeSettings::Plane(PlaneCompositionSettings::DEFAULT),
                WorkspacePolicy::Absent,
                None,
                true,
            )
            .expect("plane max centering prepares");
        let Some(MicrokernelNode::Reduce(ReduceMicrokernel::PlaneRow(plane_mk))) =
            plane.blueprint.node_at(0)
        else {
            panic!("expected PlaneRow");
        };
        let prog = plane_mk.program();
        assert_eq!(prog.monoid, Monoid::Max);
        assert_eq!(prog.aux_input_count, 0);
        assert_eq!(prog.scalar_count, 0);
        assert_eq!(prog.prologue.steps[0].op, MapStepOp::Identity);
        assert_eq!(prog.scalar_post.steps[0].op, MapStepOp::Identity);
        assert_eq!(prog.epilogue.steps[0].op, MapStepOp::Sub);
        assert_eq!(prog.epilogue.steps[0].lhs, MapOperand::Input(0));
        assert_eq!(prog.epilogue.steps[0].rhs, MapOperand::Input(1));
        assert_eq!(prog.per_element_operation_count(), 2);

        let no_sub = devices::wgpu_no_subgroups();
        let stage_no_sub = build(&no_sub);
        let groups = preparer
            .prepare(
                &no_sub,
                &stage_no_sub,
                &ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
                WorkspacePolicy::Absent,
                None,
                true,
            )
            .expect("cube groups max centering prepares");
        assert!(matches!(
            groups.blueprint.node_at(0),
            Some(MicrokernelNode::Reduce(ReduceMicrokernel::CubeGroupsRow { microkernel, .. }))
                if microkernel.program().monoid == Monoid::Max
                    && microkernel.program().aux_input_count == 0
                    && microkernel.program().scalar_count == 0
        ));
    }

    #[test]
    fn add_rms_norm_with_side_out_and_amax_prepares_without_sink_across_scopes() {
        let h100 = devices::h100();
        let plain = QuantScheme::new(QuantValue::F16, QuantStore::Native);
        let stage = add_rms_norm_stage(&h100, 5, 256, true, plain);
        let preparer = StagePreparer::new();
        for settings in [
            ScopeSettings::Plane(PlaneCompositionSettings::DEFAULT),
            ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
            ScopeSettings::Cube(CubeCompositionSettings {
                row_reduce: CubeRowReduceMode::Groups,
                ..CubeCompositionSettings::DEFAULT
            }),
        ] {
            let prepared = preparer
                .prepare(
                    &h100,
                    &stage,
                    &settings,
                    WorkspacePolicy::Absent,
                    None,
                    true,
                )
                .expect("prepares");
            assert!(!prepared.supports_sink);
        }
    }

    #[test]
    fn row_reduce_amax_declines_without_u32_atomics() {
        let h100 = devices::h100();
        let plain = QuantScheme::new(QuantValue::F16, QuantStore::Native);
        let amax_stage = add_rms_norm_stage(&h100, 4, 256, true, plain);
        let preparer = StagePreparer::new();

        let no_features = devices::lacking_every_feature(h100);
        assert!(preparer.all_settings(&no_features, &amax_stage).is_empty());
        assert_eq!(
            preparer
                .prepare(
                    &no_features,
                    &amax_stage,
                    &ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
                    WorkspacePolicy::Absent,
                    None,
                    false,
                )
                .expect_err("amax declines without atomic support"),
            ROW_REDUCE_AMAX_ATOMIC_UNSUPPORTED
        );
    }

    #[test]
    fn prepare_plane_declines_amax_without_u32_minmax_atomics_when_planes_available() {
        let h100 = devices::h100();
        let plain = QuantScheme::new(QuantValue::F16, QuantStore::Native);
        let amax_stage = add_rms_norm_stage(&h100, 4, 256, true, plain);
        let mut planes_no_atomics = h100;
        devices::features(&mut planes_no_atomics)
            .types
            .atomic
            .clear();
        let preparer = StagePreparer::new();

        assert!(
            preparer
                .all_settings(&planes_no_atomics, &amax_stage)
                .is_empty()
        );
        assert_eq!(
            preparer
                .prepare(
                    &planes_no_atomics,
                    &amax_stage,
                    &ScopeSettings::Plane(PlaneCompositionSettings::DEFAULT),
                    WorkspacePolicy::Absent,
                    None,
                    false,
                )
                .expect_err("plane amax declines without u32 minmax atomics"),
            ROW_REDUCE_AMAX_ATOMIC_UNSUPPORTED
        );
    }

    #[test]
    fn row_reduce_amax_declines_on_encoded_stores() {
        let h100 = devices::h100();
        let preparer = StagePreparer::new();
        let per_row_fp8 = QuantScheme::new(QuantValue::E4M3, QuantStore::Native)
            .with_levels([BlockScale::per_block(BlockSize::ROW, ScaleDtype::F32)]);
        let encoded_amax = add_rms_norm_stage(&h100, 4, 256, true, per_row_fp8);
        assert!(preparer.all_settings(&h100, &encoded_amax).is_empty());
        assert_eq!(
            preparer
                .prepare(
                    &h100,
                    &encoded_amax,
                    &ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
                    WorkspacePolicy::Absent,
                    None,
                    false,
                )
                .expect_err("encoded store + amax declines"),
            ROW_REDUCE_AMAX_NEEDS_PLAIN_STORE
        );
    }

    #[test]
    fn encoded_row_reduce_with_plain_side_out_prepares_in_cube_scope() {
        let h100 = devices::h100();
        let preparer = StagePreparer::new();
        let per_row_fp8 = QuantScheme::new(QuantValue::E4M3, QuantStore::Native)
            .with_levels([BlockScale::per_block(BlockSize::ROW, ScaleDtype::F32)]);
        let encoded_side = add_rms_norm_stage(&h100, 4, 256, false, per_row_fp8);
        let prepared = preparer
            .prepare(
                &h100,
                &encoded_side,
                &ScopeSettings::Cube(CubeCompositionSettings::DEFAULT),
                WorkspacePolicy::Absent,
                None,
                false,
            )
            .expect("encoded store with plain side_out prepares in cube scope");
        assert!(!prepared.supports_sink);
    }
}
