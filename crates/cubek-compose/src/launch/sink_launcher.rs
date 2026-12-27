//! Unified sink launcher ([`SinkLauncher`]) and composable arrival-counter zeroing helper.

use cubecl::client::Client;
use cubecl::ir::{AddressType, ElemType, UIntKind};
use cubecl::prelude::{BufferArg, LaunchArg};
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::TileTensorLaunch;
use cubecl::tile::kind::Write;
use cubecl::tile::launch::{
    Buffered, Decline, DestinationLaunch, StoredTileOperand, TileOperand, TmaStored, Unbound,
};
use cubecl::tile::layout::ElemAlignment;
use cubek_microkernel::arrival::HypercubeArrivalGate;
use cubek_microkernel::reduce::BATCH;
use cubek_std::Hardware;
use cubek_std::operand::OperandBindingSpec;
use cubek_std::routine::Grid;
use cubek_std::scope::Scope;
use cubek_std::sink::{SinkError, SinkOutputShape};
use cubek_std::tensor::{ArrivalCounters, Placement};

use crate::blueprint::CompositionBlueprint;
use crate::launch::operands::{KernelOperandsLaunch, PartitioningArg};
use crate::launch::prepared::{LaunchOperands, PreparedLaunch};
use crate::launch::raw_outputs::RawOutputsLaunch;
use crate::launch::sink_binding::{HypercubeExchange, SinkBinding};
use crate::launch::sink_validator::{SinkValidationInput, SinkValidator};
use crate::problem::{Composable, CompositionRecorder, MapOp};
use crate::routines::{CubeRoutine, HypercubeRoutine, PlaneRoutine, UnitRoutine};
use crate::settings::{ScopeSettings, UnitCompositionSettings};

const HYPERCUBE_MISSING_EXCHANGE: &str =
    "hypercube sink binding requires scratch slots and arrival counters";
const HYPERCUBE_NEEDS_MERGE_ARGS: &str =
    "hypercube prepared launch requires execute_hypercube with bound scratch slots and arrivals";
const UNSUPPORTED_SINK_SCOPE: &str = "sink binding scope is not served by a composition kernel";
const UNSUPPORTED_EXECUTE_SCOPE: &str =
    "prepared launch scope is not served by a composition kernel";

enum SinkTarget {
    Unit,
    Plane,
    Cube,
    CubeTma(Box<TileTensorLaunch>),
    Hypercube(Box<HypercubeExchange>),
}

/// Validates and dispatches a prepared sink into the canonical scope routine matching its
/// [`Scope`].
pub struct SinkLauncher {
    target: SinkTarget,
    client: Client,
    partitioning: PartitioningArg,
    operands: KernelOperandsLaunch,
    unbound: Unbound,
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
        let target = match binding.scope {
            Scope::Unit => SinkTarget::Unit,
            Scope::Plane => SinkTarget::Plane,
            Scope::Cube | Scope::PlaneGroup(_) => match binding.tma_output {
                Some(tma) => SinkTarget::CubeTma(Box::new(tma)),
                None => SinkTarget::Cube,
            },
            Scope::Hypercube => validate_hypercube_exchange(hw, binding.hypercube)?,
            Scope::UnitGroup(_) | Scope::CubeGroup(_) => {
                return Err(Decline::Broken {
                    condition: UNSUPPORTED_SINK_SCOPE,
                    cause: None,
                });
            }
        };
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
            target,
            client: binding.client,
            partitioning: binding.partitioning,
            operands: binding.operands,
            unbound: binding.unbound,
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
    /// [`Scope::Hypercube`].
    pub fn launch<O: DestinationLaunch>(self, sink: impl FnOnce(Unbound) -> O::Operand) {
        let width = self.output_shape.width_count;
        // SAFETY: `try_new` validated `self.grid`, `self.blueprint`, and `self.target` against the
        // target hardware, and `SinkBinding`'s caller contract guarantees all operands match
        // `self.partitioning` and `self.blueprint` with non-aliasing destination `O`.
        unsafe {
            match self.target {
                SinkTarget::Unit => UnitRoutine::launch::<O, StoredTileOperand>(
                    &self.client,
                    &self.grid,
                    width,
                    self.operands,
                    None,
                    sink(self.unbound),
                    None,
                    self.partitioning,
                    self.blueprint,
                    self.elements,
                ),
                SinkTarget::Plane => PlaneRoutine::launch::<O, StoredTileOperand>(
                    &self.client,
                    &self.grid,
                    width,
                    self.operands,
                    None,
                    sink(self.unbound),
                    None,
                    self.partitioning,
                    self.blueprint,
                    self.elements,
                ),
                SinkTarget::Cube => CubeRoutine::launch::<O, StoredTileOperand>(
                    &self.client,
                    &self.grid,
                    width,
                    self.operands,
                    None,
                    sink(self.unbound),
                    None,
                    self.partitioning,
                    self.blueprint,
                    self.elements,
                ),
                SinkTarget::CubeTma(tma_out) => {
                    CubeRoutine::launch::<TmaStored, StoredTileOperand>(
                        &self.client,
                        &self.grid,
                        width,
                        self.operands,
                        None,
                        *tma_out,
                        None,
                        self.partitioning,
                        self.blueprint,
                        self.elements,
                    )
                }
                SinkTarget::Hypercube(exchange) => launch_hypercube_sink::<O>(
                    &self.client,
                    &self.grid,
                    width,
                    self.operands,
                    sink(self.unbound),
                    *exchange,
                    self.partitioning,
                    self.blueprint,
                    self.elements,
                ),
            }
        }
    }

    /// Dispatches the unit, plane, or cube canonical scope routine with optional caller-bound
    /// input, auxiliary tile output, and writable [`RawOutputsLaunch`] bundle.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Broken`] when `scope` is [`Scope::Hypercube`] or unsupported.
    ///
    /// # Safety
    ///
    /// - `grid` and `blueprint` were produced by the owning scope routine's `prepare` on `client`'s
    ///   device.
    /// - Every operand in `operands`, `unbound_in`, `out`, `aux_out`, and `raw_outputs` was bound
    ///   through the launcher matching `partitioning`, `blueprint`, and `output_width_count`, with
    ///   writable outputs non-aliasing any input buffer.
    /// - `elements` matches the `[accum, lhs, rhs, out]` element types required by `blueprint`.
    #[allow(
        clippy::too_many_arguments,
        reason = "forwards validated launch arguments straight to the owning scope routine"
    )]
    pub unsafe fn launch_scope<O: DestinationLaunch, I: TileOperand>(
        scope: Scope,
        client: &Client,
        grid: &Grid,
        address_type: AddressType,
        output_width_count: usize,
        operands: KernelOperandsLaunch,
        unbound_in: Option<<I::Arg as LaunchArg>::RuntimeArg>,
        out: O::Operand,
        aux_out: Option<TileTensorLaunch>,
        raw_outputs: Option<RawOutputsLaunch>,
        partitioning: PartitioningArg,
        blueprint: CompositionBlueprint,
        elements: [ElemType; 4],
    ) -> Result<(), Decline> {
        // SAFETY: caller upholds this function's `# Safety` contract for the owning scope routine.
        unsafe {
            match scope {
                Scope::Unit => UnitRoutine::launch_with_raw::<O, I>(
                    client,
                    grid,
                    address_type,
                    output_width_count,
                    operands,
                    unbound_in,
                    out,
                    aux_out,
                    raw_outputs,
                    partitioning,
                    blueprint,
                    elements,
                ),
                Scope::Plane => PlaneRoutine::launch_with_raw::<O, I>(
                    client,
                    grid,
                    output_width_count,
                    operands,
                    unbound_in,
                    out,
                    aux_out,
                    raw_outputs,
                    partitioning,
                    blueprint,
                    elements,
                ),
                Scope::Cube | Scope::PlaneGroup(_) => CubeRoutine::launch_with_raw::<O, I>(
                    client,
                    grid,
                    output_width_count,
                    operands,
                    unbound_in,
                    out,
                    aux_out,
                    raw_outputs,
                    partitioning,
                    blueprint,
                    elements,
                ),
                Scope::Hypercube => {
                    return Err(Decline::Broken {
                        condition: HYPERCUBE_NEEDS_MERGE_ARGS,
                        cause: None,
                    });
                }
                Scope::UnitGroup(_) | Scope::CubeGroup(_) => {
                    return Err(Decline::Broken {
                        condition: UNSUPPORTED_EXECUTE_SCOPE,
                        cause: None,
                    });
                }
            }
        }
        Ok(())
    }
}

fn validate_hypercube_exchange(
    hw: &Hardware,
    exchange: Option<HypercubeExchange>,
) -> Result<SinkTarget, Decline> {
    HypercubeArrivalGate::runs_on(hw)?;
    let exchange = exchange.ok_or(Decline::Broken {
        condition: HYPERCUBE_MISSING_EXCHANGE,
        cause: None,
    })?;
    Ok(SinkTarget::Hypercube(Box::new(exchange)))
}

#[allow(
    clippy::too_many_arguments,
    reason = "forwards hypercube sink launch arguments straight to HypercubeRoutine::launch"
)]
unsafe fn launch_hypercube_sink<O: DestinationLaunch>(
    client: &Client,
    grid: &Grid,
    width: usize,
    operands: KernelOperandsLaunch,
    out: O::Operand,
    exchange: HypercubeExchange,
    partitioning: PartitioningArg,
    blueprint: CompositionBlueprint,
    elements: [ElemType; 4],
) {
    let arrivals = zero_arrival_counters(client, exchange.arrivals);
    // SAFETY: caller validated the hypercube exchange and `zero_arrival_counters` zeroed `arrivals`.
    unsafe {
        HypercubeRoutine::launch::<O, StoredTileOperand>(
            client,
            grid,
            width,
            operands,
            None,
            out,
            None,
            None,
            Some(exchange.slots),
            Some(arrivals),
            partitioning,
            blueprint,
            elements,
        );
    }
}

struct ArrivalZeroProblem {
    count: usize,
    alignment: ElemAlignment,
    start_bytes: u64,
}

impl Composable for ArrivalZeroProblem {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        let u32_elem = ElemType::UInt(UIntKind::U32);
        recorder.dims(&[(BATCH, self.count)]);
        let out = recorder.map_into(MapOp::Zero, &[], &[BATCH]);
        recorder.output(out).dynamic(&[BATCH]);
        recorder.bind(
            OperandBindingSpec::plain(out, u32_elem).with_placement(Placement {
                elem_alignment: self.alignment,
                start_bytes: self.start_bytes,
            }),
        );
    }
}

/// Zeroes the bounded counter region of `counters` on `client` through [`PreparedLaunch`] over a
/// composable 1-D [`MapOp::Zero`] problem and returns its raw [`BufferArg`] without touching words
/// past `counters`'s count.
fn zero_arrival_counters(client: &Client, counters: ArrivalCounters) -> BufferArg {
    let (memory, count) = counters.into_raw();
    if count > 0 {
        zero_bounded_counters(client, &memory, count);
    }
    // SAFETY: `memory` holds at least `count` `u32` words, checked by `ArrivalCounters::new`.
    unsafe { BufferArg::from_raw_parts(memory, count) }
}

fn zero_bounded_counters(client: &Client, memory: &cubecl::server::Handle, count: usize) {
    let u32_elem = ElemType::UInt(UIntKind::U32);
    let hw = Hardware::from_client(client);
    let handle = TensorHandle::new_contiguous([count], memory.clone(), u32_elem);
    let binding = handle.binding();
    let problem = ArrivalZeroProblem {
        count,
        alignment: ElemAlignment::new(&binding.shape, &binding.strides),
        start_bytes: memory.offset_start.unwrap_or(0),
    };
    let settings = ScopeSettings::Unit(UnitCompositionSettings {
        units_per_cube_count: UnitCompositionSettings::clamped_dispatch_plane(&hw),
        ..UnitCompositionSettings::DEFAULT
    });
    let prepared = PreparedLaunch::prepare_composable(&hw, &problem, &settings)
        .expect("1D arrival-counter zeroing prepares on every device");
    let launcher = prepared
        .launcher(client)
        .expect("1D arrival-counter launcher matches its grid");
    let width = prepared.width();
    let out = launcher
        .arg(binding, u32_elem)
        .dimensions(&[BATCH])
        .vectorize(width)
        .build()
        .expect("contiguous u32 arrival counters bind");
    prepared
        .execute::<Buffered>(
            client,
            LaunchOperands {
                partitioning: launcher.partitioning_arg(),
                operands: KernelOperandsLaunch::empty(),
                elements: [u32_elem; 4],
                output_width_count: width,
            },
            (out, Write::Replace),
            None,
        )
        .expect("1D arrival-counter zeroing executes");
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

    #[test]
    fn zeroes_offset_arrival_counters_without_panicking() {
        let client = cubecl::test_device().client();
        let memory = client.create_from_slice(u32::as_bytes(&[9; 12]));
        let offset = memory.clone().offset_start(4);
        let _ = zero_arrival_counters(&client, ArrivalCounters::new(offset, 8));
        let words = client.read_one(memory).expect("the counters read back");
        let words = u32::from_bytes(&words);
        assert_eq!(words[0], 9);
        assert!(words[1..9].iter().all(|word| *word == 0));
        assert_eq!(words[9..], [9, 9, 9]);
    }
}
