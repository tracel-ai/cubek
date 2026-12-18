//! Unified sink launcher ([`SinkLauncher`]) and arrival-counter zeroing helper.

use cubecl::client::Client;
use cubecl::ir::{ElemType, UIntKind};
use cubecl::prelude::{BufferArg, ComptimeOptionArgs};
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::kind::Write;
use cubecl::tile::launch::{
    Buffered, Decline, DestinationLaunch, StoredTileOperand, TmaStored, Unbound,
};
use cubecl::tile::space::UnitCube;
use cubecl::tile::{Dimension, Levels, Partitioning, Space, TileTensorLaunch};
use cubek_microkernel::arrival::HypercubeArrivalGate;
use cubek_microkernel::zero::unit::UnitDirectZeroMicrokernel;
use cubek_std::Hardware;
use cubek_std::routine::{CubeResources, Grid};
use cubek_std::scope::Scope;
use cubek_std::sink::{SinkError, SinkOutputShape};
use cubek_std::tensor::ArrivalCounters;

use crate::blueprint::CompositionBlueprint;
use crate::launch::kernels::cube::cube_composition_kernel;
use crate::launch::kernels::hypercube::hypercube_composition_kernel;
use crate::launch::kernels::plane::plane_composition_kernel;
use crate::launch::kernels::unit::unit_composition_kernel;
use crate::launch::operands::{KernelOperandsLaunch, PartitioningArg};
use crate::launch::sink_binding::{HypercubeExchange, SinkBinding};
use crate::launch::sink_validator::{SinkValidationInput, SinkValidator};
use crate::planning::{MapMicrokernel, MicrokernelNode};

const HYPERCUBE_MISSING_EXCHANGE: &str =
    "hypercube sink binding requires scratch slots and arrival counters";
const UNSUPPORTED_SINK_SCOPE: &str = "sink binding scope is not served by a composition kernel";

/// Validates and dispatches a prepared sink into the composition kernel matching its [`Scope`].
pub struct SinkLauncher {
    scope: Scope,
    client: Client,
    partitioning: PartitioningArg,
    operands: KernelOperandsLaunch,
    unbound: Unbound,
    tma_output: Option<TileTensorLaunch>,
    hypercube: Option<HypercubeExchange>,
    elements: [ElemType; 4],
    output_shape: SinkOutputShape,
    blueprint: CompositionBlueprint,
    grid: Grid,
}

impl SinkLauncher {
    /// Validates `binding` against `hw` and its [`SinkContract`](cubek_std::sink::SinkContract),
    /// constructing a launcher whose [`launch`](Self::launch) is infallible.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] when `hw` lacks cube-meeting support (for
    /// [`Scope::Hypercube`]) or `binding` violates its sink contract on `hw`, and
    /// [`Decline::Broken`] when `binding.scope` is unsupported or omits required hypercube
    /// exchange buffers.
    pub fn try_new(hw: &Hardware, binding: SinkBinding) -> Result<Self, Decline> {
        match binding.scope {
            Scope::Unit | Scope::Plane | Scope::PlaneGroup(_) | Scope::Cube => {}
            Scope::Hypercube => {
                HypercubeArrivalGate::runs_on(hw)?;
                if binding.hypercube.is_none() {
                    return Err(Decline::Broken {
                        condition: HYPERCUBE_MISSING_EXCHANGE,
                        cause: None,
                    });
                }
            }
            Scope::UnitGroup(_) | Scope::CubeGroup(_) => {
                return Err(Decline::Broken {
                    condition: UNSUPPORTED_SINK_SCOPE,
                    cause: None,
                });
            }
        }
        let input = SinkValidationInput {
            contract: binding.contract,
            output_shape: binding.output_shape.clone(),
            base_shared_memory_bytes: binding.grid.shared_memory,
            scope: binding.scope,
            supports_sink: binding.supports_sink,
            has_uniform_control_flow: true,
            supports_region_handoff: binding.supports_region_handoff,
        };
        SinkValidator::new()
            .validate(hw, &input)
            .map_err(SinkError::into_decline)?;
        Ok(Self {
            scope: binding.scope,
            client: binding.client,
            partitioning: binding.partitioning,
            operands: binding.operands,
            unbound: binding.unbound,
            tma_output: binding.tma_output,
            hypercube: binding.hypercube,
            elements: binding.elements,
            output_shape: binding.output_shape,
            blueprint: binding.blueprint,
            grid: binding.grid,
        })
    }

    /// Returns the immutable output shape and dispatch grid of this launcher.
    pub fn output_shape(&self) -> SinkOutputShape {
        self.output_shape.clone()
    }

    /// Launches the validated sink kernel into `O`, zeroing arrival counters for
    /// [`Scope::Hypercube`] and using [`TmaStored`] when a cube-scope TMA output was bound.
    pub fn launch<O: DestinationLaunch>(self, sink: impl FnOnce(Unbound) -> O::Operand) {
        let width = self.output_shape.width_count;
        match self.scope {
            Scope::Unit | Scope::Plane => Self::launch_direct::<O>(
                self.scope,
                &self.client,
                &self.grid,
                width,
                self.operands,
                sink(self.unbound),
                self.partitioning,
                self.blueprint,
                self.elements,
            ),
            Scope::Cube | Scope::PlaneGroup(_) => match self.tma_output {
                Some(tma_out) => Self::launch_direct::<TmaStored>(
                    self.scope,
                    &self.client,
                    &self.grid,
                    width,
                    self.operands,
                    tma_out,
                    self.partitioning,
                    self.blueprint,
                    self.elements,
                ),
                None => Self::launch_direct::<O>(
                    self.scope,
                    &self.client,
                    &self.grid,
                    width,
                    self.operands,
                    sink(self.unbound),
                    self.partitioning,
                    self.blueprint,
                    self.elements,
                ),
            },
            Scope::Hypercube => {
                let exchange = self
                    .hypercube
                    .expect("hypercube exchange validated at construction");
                let arrivals = zero_arrival_counters(&self.client, exchange.arrivals);
                Self::launch_hypercube_direct::<O>(
                    &self.client,
                    &self.grid,
                    width,
                    self.operands,
                    sink(self.unbound),
                    exchange.slots,
                    arrivals,
                    self.partitioning,
                    self.blueprint,
                    self.elements,
                );
            }
            Scope::UnitGroup(_) | Scope::CubeGroup(_) => {
                unreachable!("sink scope validated at construction")
            }
        }
    }

    /// Dispatches the unit, plane, or cube composition kernel directly for a caller-supplied
    /// destination operand.
    #[allow(
        clippy::too_many_arguments,
        reason = "forwards validated launch arguments straight to the scope composition kernel"
    )]
    pub fn launch_direct<O: DestinationLaunch>(
        scope: Scope,
        client: &Client,
        grid: &Grid,
        output_width_count: usize,
        operands: KernelOperandsLaunch,
        out: O::Operand,
        partitioning: PartitioningArg,
        blueprint: CompositionBlueprint,
        elements: [ElemType; 4],
    ) {
        let cube_count = grid.launch.cube_count.clone();
        let cube_dim = grid.launch.cube_dim;
        // SAFETY: every operand is bound through the validated launcher (masking out-of-bounds
        // reads and writes) or a TMA descriptor (zero-filling reads and clipping stores); `grid`
        // and `blueprint` were validated against the target device's limits and shared-memory
        // budget.
        unsafe {
            match scope {
                Scope::Unit => {
                    unit_composition_kernel::launch_unchecked::<O, StoredTileOperand>(
                        client,
                        cube_count,
                        cube_dim,
                        output_width_count,
                        operands,
                        ComptimeOptionArgs::None,
                        O::arg(out),
                        ComptimeOptionArgs::None,
                        ComptimeOptionArgs::None,
                        partitioning,
                        blueprint,
                        elements,
                    );
                }
                Scope::Plane => {
                    plane_composition_kernel::launch_unchecked::<O, StoredTileOperand>(
                        client,
                        cube_count,
                        cube_dim,
                        output_width_count,
                        operands,
                        ComptimeOptionArgs::None,
                        O::arg(out),
                        ComptimeOptionArgs::None,
                        ComptimeOptionArgs::None,
                        partitioning,
                        blueprint,
                        elements,
                    );
                }
                Scope::Cube | Scope::PlaneGroup(_) => {
                    cube_composition_kernel::launch_unchecked::<O, StoredTileOperand>(
                        client,
                        cube_count,
                        cube_dim,
                        output_width_count,
                        operands,
                        ComptimeOptionArgs::None,
                        O::arg(out),
                        ComptimeOptionArgs::None,
                        ComptimeOptionArgs::None,
                        partitioning,
                        blueprint,
                        elements,
                    );
                }
                Scope::Hypercube | Scope::UnitGroup(_) | Scope::CubeGroup(_) => {
                    unreachable!("launch_direct accepts only unit, plane, or cube scopes")
                }
            }
        }
    }

    /// Dispatches [`hypercube_composition_kernel`] directly for a caller-supplied destination
    /// operand, scratch slots, and zeroed arrival-counter buffer.
    #[allow(
        clippy::too_many_arguments,
        reason = "forwards validated launch arguments straight to hypercube_composition_kernel"
    )]
    pub fn launch_hypercube_direct<O: DestinationLaunch>(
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
        // SAFETY: every operand is bound through the validated launcher (or TMA descriptors),
        // which masks or zeroes out-of-bounds accesses; `slots` and zeroed `arrivals` match the
        // partitioning; `grid` and `blueprint` were validated against the target device's limits
        // and shared-memory budget.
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
}

/// Zeroes the bounded counter region of `counters` on `client` via [`unit_composition_kernel`] and
/// returns its raw [`BufferArg`] without touching words past `counters`'s count.
fn zero_arrival_counters(client: &Client, counters: ArrivalCounters) -> BufferArg {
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
        let composed = CompositionBlueprint::single(
            Scope::Unit,
            dynamic,
            MicrokernelNode::Map(MapMicrokernel::UnitZero(UnitDirectZeroMicrokernel {})),
        );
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
