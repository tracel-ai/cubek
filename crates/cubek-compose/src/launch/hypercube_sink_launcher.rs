//! Hypercube-scope sink launcher ([`HypercubeSinkLauncher`]) and bound launch payload
//! ([`HypercubeSinkBinding`]).

use cubecl::client::Client;
use cubecl::ir::{ElemType, UIntKind};
use cubecl::prelude::{BufferArg, ComptimeOptionArgs};
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::kind::Write;
use cubecl::tile::launch::{Buffered, Decline, DestinationLaunch, StoredTileOperand, Unbound};
use cubecl::tile::space::UnitCube;
use cubecl::tile::{Dimension, Levels, Partitioning, Space, TileTensorLaunch};
use cubek_microkernel::arrival::HypercubeArrivalGate;
use cubek_microkernel::zero::unit::UnitDirectZeroMicrokernel;
use cubek_std::Hardware;
use cubek_std::routine::{CubeResources, Grid};
use cubek_std::scope::Scope;
use cubek_std::sink::{SinkContract, SinkError, SinkOutputShape};
use cubek_std::tensor::ArrivalCounters;

use crate::blueprint::CompositionBlueprint;
use crate::launch::kernels::hypercube::hypercube_composition_kernel;
use crate::launch::kernels::unit::unit_composition_kernel;
use crate::launch::operands::{KernelOperandsLaunch, PartitioningArg};
use crate::launch::sink_validator::{SinkValidationInput, SinkValidator};

/// Fully bound runtime inputs and metadata required to launch a hypercube-scope sink without
/// failing.
///
/// # Assumptions
///
/// - Every tensor or descriptor in `operands` and `slots` was bound through the same launcher that
///   produced `partitioning` and `unbound`, matching `blueprint` and `grid`.
/// - `slots` holds at least the partitioning's arrival slots in `elements[0]`, and `arrivals`
///   holds at least the partitioning's arrival counters.
/// - `elements` matches the `[accum, lhs, rhs, out]` element types expected by `blueprint`.
pub struct HypercubeSinkBinding {
    /// Target device client on which the kernel launches.
    pub client: Client,
    /// Runtime partitioning argument carrying dynamic extents and strides.
    pub partitioning: PartitioningArg,
    /// Bound fixed-slot operand bundle (plain tensors or TMA descriptors).
    pub operands: KernelOperandsLaunch,
    /// Unbound output specification handed to the caller's destination constructor.
    pub unbound: Unbound,
    /// Bound scratch partial-sum tile tensor used to exchange split-reduction partials.
    pub slots: TileTensorLaunch,
    /// Caller-owned arrival counters zeroed immediately before launching the kernel.
    pub arrivals: ArrivalCounters,
    /// Element types `[accum, lhs, rhs, out]` defining the kernel's numeric type parameters.
    pub elements: [ElemType; 4],
    /// Immutable output shape and grid geometry exposed to the caller before launch.
    pub output_shape: SinkOutputShape,
    /// Contract imposed by the caller's external sink.
    pub contract: SinkContract,
    /// Compile-time blueprint crossed into [`hypercube_composition_kernel`].
    pub blueprint: CompositionBlueprint,
    /// Validated launch grid and cube shared-memory footprint.
    pub grid: Grid,
    /// Whether this binding admits an external output sink.
    pub supports_sink: bool,
    /// Whether this binding provides explicit region-handoff staging.
    pub supports_region_handoff: bool,
}

/// Validates and dispatches a hypercube-scope prepared sink into [`hypercube_composition_kernel`].
pub struct HypercubeSinkLauncher {
    client: Client,
    partitioning: PartitioningArg,
    operands: KernelOperandsLaunch,
    unbound: Unbound,
    slots: TileTensorLaunch,
    arrivals: ArrivalCounters,
    elements: [ElemType; 4],
    output_shape: SinkOutputShape,
    blueprint: CompositionBlueprint,
    grid: Grid,
}

impl HypercubeSinkLauncher {
    /// Validates `binding` against `hw`, cross-cube arrival support, and its [`SinkContract`],
    /// constructing a launcher whose [`launch`](Self::launch) is infallible.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when `hw` lacks cube-meeting support or `binding` violates
    /// its [`SinkContract`] on `hw`.
    pub fn try_new(hw: &Hardware, binding: HypercubeSinkBinding) -> Result<Self, Decline> {
        HypercubeArrivalGate::runs_on(hw)?;
        let input = SinkValidationInput {
            contract: binding.contract,
            output_shape: binding.output_shape.clone(),
            base_shared_memory_bytes: binding.grid.shared_memory,
            scope: Scope::Hypercube,
            supports_sink: binding.supports_sink,
            has_uniform_control_flow: true,
            supports_region_handoff: binding.supports_region_handoff,
        };
        SinkValidator::new()
            .validate(hw, &input)
            .map_err(SinkError::into_decline)?;
        Ok(Self::from_validated(binding))
    }

    /// Returns the immutable output shape and dispatch grid of this launcher.
    pub fn output_shape(&self) -> SinkOutputShape {
        self.output_shape.clone()
    }

    /// Zeroes the arrival counters and launches [`hypercube_composition_kernel`] into `O`.
    pub fn launch<O: DestinationLaunch>(self, sink: impl FnOnce(Unbound) -> O::Operand) {
        let arrivals = zero_arrival_counters(&self.client, self.arrivals);
        launch_hypercube_kernel::<O>(
            &self.client,
            &self.grid,
            self.output_shape.width_count,
            self.operands,
            sink(self.unbound),
            self.slots,
            arrivals,
            self.partitioning,
            self.blueprint,
            self.elements,
        );
    }

    /// Dispatches [`hypercube_composition_kernel`] directly for a caller-supplied destination
    /// operand, scratch slots, and zeroed arrival-counter buffer.
    #[allow(
        clippy::too_many_arguments,
        reason = "forwards validated launch arguments straight to hypercube_composition_kernel"
    )]
    pub fn launch_direct<O: DestinationLaunch>(
        client: &Client,
        grid: &Grid,
        output_width_count: usize,
        operands: KernelOperandsLaunch,
        out: O::Operand,
        slots: TileTensorLaunch,
        arrivals: BufferArg,
        partitioning: PartitioningArg,
        blueprint: CompositionBlueprint,
        elements: [ElemType; 4],
    ) {
        launch_hypercube_kernel::<O>(
            client,
            grid,
            output_width_count,
            operands,
            out,
            slots,
            arrivals,
            partitioning,
            blueprint,
            elements,
        );
    }
}

impl HypercubeSinkLauncher {
    fn from_validated(binding: HypercubeSinkBinding) -> Self {
        Self {
            client: binding.client,
            partitioning: binding.partitioning,
            operands: binding.operands,
            unbound: binding.unbound,
            slots: binding.slots,
            arrivals: binding.arrivals,
            elements: binding.elements,
            output_shape: binding.output_shape,
            blueprint: binding.blueprint,
            grid: binding.grid,
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "single unsafe forwarding wrapper around hypercube_composition_kernel::launch_unchecked"
)]
fn launch_hypercube_kernel<O: DestinationLaunch>(
    client: &Client,
    grid: &Grid,
    output_width_count: usize,
    operands: KernelOperandsLaunch,
    out: O::Operand,
    slots: TileTensorLaunch,
    arrivals: BufferArg,
    partitioning: PartitioningArg,
    blueprint: CompositionBlueprint,
    elements: [ElemType; 4],
) {
    // SAFETY: every operand is bound through the validated launcher (or TMA descriptors), which
    // masks or zeroes out-of-bounds accesses; `slots` and zeroed `arrivals` match the partitioning;
    // `grid` and `blueprint` were validated against the target device's limits and shared-memory
    // budget.
    unsafe {
        hypercube_composition_kernel::launch_unchecked::<O, StoredTileOperand>(
            client,
            grid.launch.cube_count.clone(),
            grid.launch.cube_dim,
            output_width_count,
            operands,
            ComptimeOptionArgs::None,
            O::arg(out),
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::None,
            ComptimeOptionArgs::Some(slots),
            ComptimeOptionArgs::Some(arrivals),
            partitioning,
            blueprint,
            elements,
        );
    }
}

/// Zeroes the bounded counter region of `counters` on `client` via [`unit_composition_kernel`] and
/// returns its raw [`BufferArg`] without touching words past `counters`'s count.
pub fn zero_arrival_counters(client: &Client, counters: ArrivalCounters) -> BufferArg {
    let (memory, count) = counters.into_raw();
    if count > 0 {
        let u32_elem = ElemType::UInt(UIntKind::U32);
        let hw = Hardware::from_client(client);
        let limits = &hw.properties.hardware;
        let plane_width = hw
            .dispatch_plane_size()
            .min(limits.max_units_per_cube)
            .min(limits.max_cube_dim.0)
            .max(1);
        let dim = Dimension(0);
        let space = Space::new(&[(dim, count)]);
        let levels = Levels::leaf(&[(dim, 1)])
            .launch_units(
                &[dim],
                UnitCube {
                    plane_unit_count: plane_width as usize,
                    plane_count: 1,
                },
            )
            .build();
        let partitioning = Partitioning::new(space, levels);
        let grid = Grid::new(
            &hw,
            &partitioning,
            CubeResources {
                plane_width,
                shared_memory: 0,
            },
        )
        .expect("1D arrival-counter zeroing grid fits every device");
        let dynamic = partitioning.clone().all_dynamic();
        let launcher = grid
            .launcher(client, || (dynamic.clone(), partitioning.space().clone()))
            .expect("1D arrival-counter launcher matches its grid");
        let handle = TensorHandle::new_contiguous([count], memory.clone(), u32_elem);
        let out = launcher
            .arg(handle.binding(), u32_elem)
            .dimensions(&[dim])
            .vectorize(1)
            .build()
            .expect("contiguous u32 arrival counters bind");
        let composed = CompositionBlueprint::for_unit_zero(dynamic, UnitDirectZeroMicrokernel {});
        // SAFETY: `memory` holds at least `count` `u32` words; the launcher masks any unit past
        // `count`, leaving words past `count` untouched.
        unsafe {
            unit_composition_kernel::launch_unchecked::<Buffered, StoredTileOperand>(
                client,
                grid.launch.cube_count,
                grid.launch.cube_dim,
                1,
                KernelOperandsLaunch::empty(),
                ComptimeOptionArgs::None,
                Buffered::arg((out, Write::Replace)),
                ComptimeOptionArgs::None,
                ComptimeOptionArgs::None,
                launcher.partitioning_arg(),
                composed,
                [u32_elem, u32_elem, u32_elem, u32_elem],
            );
        }
    }
    // SAFETY: `memory` holds at least `count` `u32` words, checked by `ArrivalCounters::new`.
    unsafe { BufferArg::from_raw_parts(memory, count) }
}

#[cfg(test)]
mod tests {
    use super::zero_arrival_counters;
    use cubecl::prelude::CubeElement;
    use cubek_std::tensor::ArrivalCounters;

    #[test]
    fn zeroes_its_counters_and_no_word_past_them() {
        let client = cubecl::test_device().client();
        let memory = client.create_from_slice(u32::as_bytes(&[7; 1003]));
        let _ = zero_arrival_counters(&client, ArrivalCounters::new(memory.clone(), 1001));
        let words = client.read_one(memory).expect("the counters read back");
        let words = u32::from_bytes(&words);
        assert!(words[..1001].iter().all(|word| *word == 0));
        assert_eq!(words[1001..], [7, 7]);
    }
}
