//! Shared composition-kernel dispatch for RMS-norm routines.

use crate::kernels::{RmsNormBinding, RmsNormBlueprint, RmsNormTensors};
use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::launch::{DestinationLaunch, StoredTileOperand};
use cubek_compose::{
    CompositionBlueprint, KernelOperandsLaunch, MicrokernelNode, PartitioningArg,
    ReduceMicrokernel, cube_composition_kernel, plane_composition_kernel,
};
use cubek_microkernel::row_reduce::cube::{
    CubeGroupsRowReduceMicrokernel, CubeRowReduceMicrokernel,
};
use cubek_microkernel::row_reduce::plane::PlaneRowReduceMicrokernel;
use cubek_std::routine::Grid;
use cubek_std::scope::Scope;

const ACCUM_ELEM: ElemType = ElemType::Float(FloatKind::F32);

/// Microkernel target dispatched by [`RmsNormDispatcher`].
#[derive(Debug, Clone, Copy)]
pub enum RmsNormDispatchTarget {
    /// Plane-scope row-reduce microkernel.
    Plane(PlaneRowReduceMicrokernel),
    /// Cube-scope plane-split row-reduce microkernel.
    Cube(CubeRowReduceMicrokernel),
    /// Cube-scope unit-group row-reduce microkernel.
    CubeGroups(CubeGroupsRowReduceMicrokernel),
}

struct ComposedLaunchArgs<'a, O: DestinationLaunch> {
    pub client: &'a Client,
    pub grid: Grid,
    pub width_count: usize,
    pub operands: KernelOperandsLaunch,
    pub out: O::Operand,
    pub partitioning: PartitioningArg,
    pub elements: [ElemType; 4],
}

/// Dispatches an RMS-norm routine's prepared blueprint and bound operands through the matching
/// composition kernel.
pub struct RmsNormDispatcher;

impl RmsNormDispatcher {
    /// Launches the composition kernel for `target` on `grid` over `binding`, writing through `O`.
    ///
    /// # Assumptions
    ///
    /// - `binding` was built by `tensors.bind` for the same `blueprint` and `grid`.
    /// - `target` matches `blueprint.microkernel` and `grid`'s scope.
    pub fn dispatch<O: DestinationLaunch, M, Out>(
        tensors: &RmsNormTensors<Out>,
        binding: RmsNormBinding<O::Operand>,
        blueprint: &RmsNormBlueprint<M>,
        grid: Grid,
        epsilon: f32,
        target: RmsNormDispatchTarget,
    ) {
        let problem = tensors.problem();
        let RmsNormBinding {
            launcher,
            input,
            weight,
            out,
        } = binding;
        let args = ComposedLaunchArgs::<O> {
            client: tensors.client(),
            grid,
            width_count: blueprint.width,
            operands: KernelOperandsLaunch::two_inputs_with_f32_scalar(
                input.arg(),
                weight.arg(),
                epsilon,
            ),
            out,
            partitioning: launcher.partitioning_arg(),
            elements: [
                ACCUM_ELEM,
                problem.element,
                problem.element,
                problem.element,
            ],
        };
        let composed = match blueprint.composed.as_ref() {
            Some(composed) => composed.clone(),
            None => build_composed(blueprint, problem.store, target),
        };
        match target {
            RmsNormDispatchTarget::Plane(_) => launch_plane(args, composed),
            RmsNormDispatchTarget::Cube(_) | RmsNormDispatchTarget::CubeGroups(_) => {
                launch_cube(args, composed)
            }
        }
    }
}

fn build_composed<M>(
    blueprint: &RmsNormBlueprint<M>,
    store: cubek_microkernel::row_store::RowStore,
    target: RmsNormDispatchTarget,
) -> CompositionBlueprint {
    let partitioning = blueprint.partitioning.to_kernel();
    match target {
        RmsNormDispatchTarget::Plane(microkernel) => CompositionBlueprint::single(
            Scope::Plane,
            partitioning,
            MicrokernelNode::Reduce(ReduceMicrokernel::PlaneRow(Box::new(microkernel))),
        ),
        RmsNormDispatchTarget::Cube(microkernel) => CompositionBlueprint::single(
            Scope::Cube,
            partitioning,
            MicrokernelNode::Reduce(ReduceMicrokernel::CubeRow {
                microkernel: Box::new(microkernel),
                store,
            }),
        ),
        RmsNormDispatchTarget::CubeGroups(microkernel) => CompositionBlueprint::single(
            Scope::Cube,
            partitioning,
            MicrokernelNode::Reduce(ReduceMicrokernel::CubeGroupsRow {
                microkernel: Box::new(microkernel),
                store,
            }),
        ),
    }
}

fn launch_plane<O: DestinationLaunch>(
    args: ComposedLaunchArgs<'_, O>,
    composed: CompositionBlueprint,
) {
    // SAFETY: every operand is bound through the launcher, and the output through `O`, which mask
    // the reads and writes of a tile the problem's edge cuts short, and the kernel indexes no
    // buffer but through its tiles; it holds no shared memory.
    unsafe {
        plane_composition_kernel::launch_unchecked::<O, StoredTileOperand>(
            args.client,
            args.grid.launch.cube_count,
            args.grid.launch.cube_dim,
            args.width_count,
            args.operands,
            cubecl::prelude::ComptimeOptionArgs::None,
            O::arg(args.out),
            cubecl::prelude::ComptimeOptionArgs::None,
            cubecl::prelude::ComptimeOptionArgs::None,
            args.partitioning,
            composed,
            args.elements,
        );
    }
}

fn launch_cube<O: DestinationLaunch>(
    args: ComposedLaunchArgs<'_, O>,
    composed: CompositionBlueprint,
) {
    // SAFETY: every operand is bound through the launcher, and the output through `O`, which mask
    // the reads and writes of a tile the problem's edge cuts short, and the kernel indexes no
    // buffer but through its tiles; its shared memory is the planes' or groups' reduction slots,
    // indexed by plane/group and unit, and a packed store's stage, each owner writing its own run
    // and encoding only once the cube has synced.
    unsafe {
        cube_composition_kernel::launch_unchecked::<O, StoredTileOperand>(
            args.client,
            args.grid.launch.cube_count,
            args.grid.launch.cube_dim,
            args.width_count,
            args.operands,
            cubecl::prelude::ComptimeOptionArgs::None,
            O::arg(args.out),
            cubecl::prelude::ComptimeOptionArgs::None,
            cubecl::prelude::ComptimeOptionArgs::None,
            args.partitioning,
            composed,
            args.elements,
        );
    }
}
