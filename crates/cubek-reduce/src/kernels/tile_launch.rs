//! Prepared tile reduction launch implementing [`TileLauncher`]: [`ReduceTileLaunch`].

use core::marker::PhantomData;

use crate::kernels::{
    ReduceBinding, ReduceBlueprint, ReduceRoutine, ReduceRoutineProblem, ReduceTensors,
    ReduceWorkspace, SLOTS,
};
use cubecl::client::Client;
use cubecl::prelude::{LaunchArg, TensorBinding};
use cubecl::tile::launch::{
    Bound, Decline, DestinationLaunch, InputSlot, OperandPort, OwnerContract, StoredTileOperand,
    TileLaunchSpec, TileLauncher, TileOperand, Unbound,
};
use cubecl::tile::{Geometry, Launcher};
use cubek_std::routine::Grid;

/// Why [`ReduceTileLaunch::launch_into`] declines a launch whose input is caller-bound.
const INPUT_REQUIRES_OPERAND: Decline = Decline::Unserved {
    why: "this reduction launch has an unbound input and must be dispatched with launch_with_input",
};

/// Why [`ReduceTileLaunch::launch_with_input`] declines a launch whose input is already bound or
/// whose slot is out of range.
const INPUT_SLOT_UNSERVED: Decline = Decline::Unserved {
    why: "this reduction launch accepts no caller-bound operand at that input slot",
};

/// Why preparation declines an empty reduction before building a launch.
pub(crate) const EMPTY_REDUCE_SINK: Decline = Decline::Unserved {
    why: "an empty reduction has no elements to write to a destination",
};

/// How the input of a [`ReduceTileLaunch`] was bound when prepared.
enum ReduceLaunchInput {
    Bound(Box<Bound>),
    Unbound(Box<Unbound>),
}

/// A prepared non-atomic reduce launch implementing [`TileLauncher`], writing its finished output
/// rows once through a caller-chosen [`DestinationLaunch`], with either a pre-bound buffer input
/// or a caller-bound [`TileOperand`] input.
pub(crate) struct ReduceTileLaunch<R, M> {
    spec: TileLaunchSpec,
    problem: ReduceRoutineProblem,
    client: Client,
    launcher: Launcher,
    blueprint: ReduceBlueprint<M>,
    grid: Grid,
    input: ReduceLaunchInput,
    out: Unbound,
    workspace: Option<ReduceWorkspace>,
    _routine: PhantomData<R>,
}

impl<R, M> ReduceTileLaunch<R, M>
where
    R: ReduceRoutine<M>,
{
    /// Prepare a launch with a pre-bound buffer input and an unbound destination output.
    pub(crate) fn for_sink(
        tensors: &ReduceTensors<TensorBinding, Geometry>,
        blueprint: ReduceBlueprint<M>,
        grid: Grid,
    ) -> Result<Self, Decline> {
        let (launcher, binding) = tensors.bind_for_sink(&blueprint, &grid)?;
        let out_port = output_port(tensors.problem(), &blueprint, binding.out.clone());
        let spec = TileLaunchSpec {
            inputs: vec![None],
            output: Some(out_port),
            owner_contract: owner_contract::<R, M>(),
        };
        Ok(Self {
            spec,
            problem: tensors.problem().clone(),
            client: tensors.client().clone(),
            launcher,
            blueprint,
            grid,
            input: ReduceLaunchInput::Bound(Box::new(binding.input)),
            out: binding.out,
            workspace: binding.workspace,
            _routine: PhantomData,
        })
    }

    /// Prepare a launch with both a caller-bound [`TileOperand`] input and a caller-bound
    /// [`DestinationLaunch`] output.
    pub(crate) fn unbound_io(
        tensors: &ReduceTensors<Geometry, Geometry>,
        blueprint: ReduceBlueprint<M>,
        grid: Grid,
    ) -> Result<Self, Decline> {
        let (launcher, binding) = tensors.bind_unbound_io(&blueprint, &grid)?;
        let in_port = OperandPort {
            width_count: blueprint.lane_count,
            element_count: binding.input.geometry.shape().iter().product(),
            unbound: binding.input.clone(),
        };
        let out_port = output_port(tensors.problem(), &blueprint, binding.out.clone());
        let spec = TileLaunchSpec {
            inputs: vec![Some(in_port)],
            output: Some(out_port),
            owner_contract: owner_contract::<R, M>(),
        };
        Ok(Self {
            spec,
            problem: tensors.problem().clone(),
            client: tensors.client().clone(),
            launcher,
            blueprint,
            grid,
            input: ReduceLaunchInput::Unbound(Box::new(binding.input)),
            out: binding.out,
            workspace: binding.workspace,
            _routine: PhantomData,
        })
    }
}

impl<R, M> TileLauncher for ReduceTileLaunch<R, M>
where
    R: ReduceRoutine<M>,
{
    fn spec(&self) -> &TileLaunchSpec {
        &self.spec
    }

    fn launch_into<O: DestinationLaunch>(
        self,
        sink: impl FnOnce(Unbound) -> O::Operand,
    ) -> Result<(), Decline> {
        let ReduceLaunchInput::Bound(input) = self.input else {
            return Err(INPUT_REQUIRES_OPERAND);
        };
        let binding = ReduceBinding {
            input: (*input).arg(),
            out: sink(self.out),
            indices: None,
            workspace: self.workspace,
        };
        R::dispatch_carrier_into::<StoredTileOperand, O>(
            &self.problem,
            &self.client,
            &self.launcher,
            binding,
            self.blueprint,
            self.grid,
        )
    }

    fn launch_with_input<I: TileOperand, O: DestinationLaunch>(
        self,
        slot: InputSlot,
        input: impl FnOnce(Unbound) -> <I::Arg as LaunchArg>::RuntimeArg,
        sink: impl FnOnce(Unbound) -> O::Operand,
    ) -> Result<(), Decline> {
        if slot.index != 0 {
            return Err(INPUT_SLOT_UNSERVED);
        }
        let ReduceLaunchInput::Unbound(in_unbound) = self.input else {
            return Err(INPUT_SLOT_UNSERVED);
        };
        let binding = ReduceBinding {
            input: input(*in_unbound),
            out: sink(self.out),
            indices: None,
            workspace: self.workspace,
        };
        R::dispatch_carrier_into::<I, O>(
            &self.problem,
            &self.client,
            &self.launcher,
            binding,
            self.blueprint,
            self.grid,
        )
    }
}

/// Output [`OperandPort`] derived for `problem` and `blueprint`.
fn output_port<M>(
    problem: &ReduceRoutineProblem,
    blueprint: &ReduceBlueprint<M>,
    unbound: Unbound,
) -> OperandPort {
    OperandPort {
        width_count: problem.box_row_count_at_lane_count(blueprint.lane_count),
        element_count: unbound.geometry.shape().iter().product(),
        unbound,
    }
}

/// [`OwnerContract`] upheld by reduce routine `R`.
fn owner_contract<R: ReduceRoutine<M>, M>() -> OwnerContract {
    OwnerContract {
        scope: R::OWNER_SCOPE,
        covered_axes: vec![SLOTS],
        uniform_consume: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{
        HypercubeAtomicReduceRoutine, ReduceCandidate, ReduceElements, ReduceSettingLauncher,
        UnitDirectReduceRoutine,
    };
    use cubecl::ir::{ExpandValue, FloatKind, VectorSize};
    use cubecl::prelude::*;
    use cubecl::std::tensor::{
        ErasedTensor, ErasedTensorExpand, ErasedTensorOperationsExpand, WriteOnly, WritesLines,
    };
    use cubecl::tile::kind::{GlobalOperand, Write};
    use cubecl::tile::launch::{Destination, TileLaunchReceiver};
    use cubecl::tile::layout::RuntimeGeometry;
    use cubecl::tile::{Partitioning, Tile, TileSpec};
    use cubecl::{self as cubecl, cube, unexpanded};
    use cubek_microkernel::reduce::ReduceOperation;
    use cubek_std::{Hardware, devices};

    const F32: cubecl::ir::ElemType = cubecl::ir::ElemType::Float(FloatKind::F32);

    /// Write-only sink multiplying every reduced cell by 2.0 before storing into `values`.
    struct DoublingSink;

    #[derive(CubeType, CubeLaunch)]
    struct DoublingSinkArg<'a, E: Numeric> {
        values: &'a Tensor<E>,
        shape: Sequence<u32>,
        strides: Sequence<u32>,
        #[cube(comptime)]
        axis_count: usize,
        #[cube(comptime)]
        spec: TileSpec,
    }

    struct DoublingWrites<E: Numeric, N: Size> {
        values: <Tensor<E> as CubeType>::ExpandType,
        _n: PhantomData<N>,
    }

    impl<E: Numeric, N: Size> ErasedTensorOperationsExpand<E> for DoublingWrites<E, N> {
        fn __expand_vector_size_method(&self, scope: &Scope) -> VectorSize {
            <N as Size>::__expand_value(scope)
        }

        fn __expand_lines_method(&self, scope: &Scope) -> NativeExpand<usize> {
            let scalars = self.values.__expand_len_method(scope);
            let width = <N as Size>::__expand_value(scope).__expand_runtime_method(scope);
            scalars.__expand_div_method(scope, width)
        }

        fn __expand_write_line_method(
            &mut self,
            scope: &Scope,
            index: NativeExpand<usize>,
            value: ExpandValue,
        ) {
            store_doubled::expand::<E, N>(scope, &mut self.values, index, value.into());
        }
    }

    impl<E: Numeric, N: Size> WritesLines<E> for DoublingWrites<E, N> {}

    #[cube]
    fn store_doubled<E: Numeric, N: Size>(
        values: &mut Tensor<E>,
        index: usize,
        value: Vector<E, N>,
    ) {
        let doubled = value + value;
        let base = index * N::value();
        #[unroll]
        for lane in 0..N::value() {
            values[base + lane] = doubled.extract(lane);
        }
    }

    #[allow(clippy::extra_unused_type_parameters)]
    fn doubling_sink<E: Numeric, V: Size>(_values: &Tensor<E>) -> ErasedTensor<E, WriteOnly> {
        unexpanded!()
    }

    mod doubling_sink {
        use super::*;

        pub fn expand<E: Numeric, V: Size>(
            _scope: &Scope,
            values: &<Tensor<E> as CubeType>::ExpandType,
        ) -> ErasedTensorExpand<E, WriteOnly> {
            ErasedTensorExpand::new(DoublingWrites::<E, V> {
                values: ExpandTypeClone::clone_unchecked(values),
                _n: PhantomData,
            })
        }
    }

    #[cube]
    impl Destination for DoublingSink {
        type Arg<E: Numeric> = DoublingSinkArg<'static, E>;
        type Served<E: Numeric> = Tile;

        fn serve<E: Numeric, V: Size>(arg: &mut Self::Arg<E>, partitioning: &Partitioning) -> Tile {
            let mut geometry = RuntimeGeometry::new();
            #[unroll]
            for axis in 0..comptime!(arg.axis_count) {
                geometry.push(*arg.shape.index(axis), *arg.strides.index(axis));
            }
            let sink = doubling_sink::<E, V>(arg.values);
            let width = V::value();
            GlobalOperand::sink::<E>(
                sink,
                geometry,
                width,
                comptime!(partitioning.space().clone()),
                comptime!(arg.spec.clone()),
                Write::Replace,
            )
            .tile::<E>(comptime!(partitioning.levels().to_vec()))
        }
    }

    struct DoublingOperand {
        values: TensorArg,
        sink: Unbound,
    }

    impl DestinationLaunch for DoublingSink {
        type Operand = DoublingOperand;

        fn arg<E: Numeric>(operand: DoublingOperand) -> DoublingSinkArgLaunch<'static, E> {
            let Unbound { spec, geometry, .. } = operand.sink;
            DoublingSinkArgLaunch::new(
                operand.values,
                geometry.shape().iter().map(|&e| e as u32).collect(),
                geometry.strides().iter().map(|&s| s as u32).collect(),
                geometry.rank(),
                spec,
            )
        }
    }

    struct ExpectDeclined;

    impl TileLaunchReceiver for ExpectDeclined {
        type Output = Result<(), Decline>;

        fn receive<L: TileLauncher>(self, prepared: Result<L, Decline>) -> Result<(), Decline> {
            prepared.map(|_| ())
        }
    }

    #[test]
    fn atomic_candidate_declines_sink_and_unbound_io() {
        let hw = devices::m2_pro();
        let atomic: ReduceCandidate =
            ReduceSettingLauncher::<HypercubeAtomicReduceRoutine>::list(&hw)
                .remove(0)
                .into();
        let client = cubecl::test_device().client();
        let elements = ReduceElements {
            input: F32,
            accumulator: F32,
            out: F32,
        };
        let tensors = ReduceTensors::unbound_io(
            &client,
            Geometry::row_major(&[4, 8]),
            1,
            Geometry::row_major(&[4, 1]),
            1,
            ReduceOperation::Sum,
            elements,
        );
        let err = atomic
            .launch_tile_unbound_io(&tensors, ExpectDeclined)
            .unwrap_err();
        assert!(matches!(err, Decline::Unserved { .. }));
    }

    struct RunDoubled {
        out_arg: TensorArg,
    }

    impl TileLaunchReceiver for RunDoubled {
        type Output = Result<(), Decline>;

        fn receive<L: TileLauncher>(self, prepared: Result<L, Decline>) -> Result<(), Decline> {
            let launch = prepared?;
            let out_port = launch
                .spec()
                .output
                .as_ref()
                .expect("sink launch has output port");
            assert_eq!(out_port.width_count, 1);
            launch.launch_into::<DoublingSink>(|sink| DoublingOperand {
                values: self.out_arg,
                sink,
            })
        }
    }

    #[test]
    fn unit_reduce_streams_sum_through_write_only_destination_non_pow2() {
        let client = cubecl::test_device().client();
        let hw = Hardware::from_client(&client);
        let candidate: ReduceCandidate =
            ReduceSettingLauncher::<UnitDirectReduceRoutine>::list(&hw)
                .remove(0)
                .into();
        let shape = [3usize, 7, 19];
        let out_shape = [3usize, 7, 1];
        let input_vals: Vec<f32> = (0..(3 * 7 * 19)).map(|i| (i % 11) as f32).collect();
        let input_handle = client.create_from_slice(f32::as_bytes(&input_vals));
        let input_binding = TensorBinding {
            handle: input_handle.binding(),
            strides: [7 * 19, 19, 1].into(),
            shape: shape.into(),
            tiling: Default::default(),
        };
        let out_handle = client.empty(3 * 7 * size_of::<f32>());
        let out_binding = TensorBinding {
            handle: out_handle.clone().binding(),
            strides: [7, 1, 1].into(),
            shape: out_shape.into(),
            tiling: Default::default(),
        };
        let elements = ReduceElements {
            input: F32,
            accumulator: F32,
            out: F32,
        };
        let tensors = ReduceTensors::for_sink(
            &client,
            input_binding,
            Geometry::row_major(&out_shape),
            2,
            ReduceOperation::Sum,
            elements,
        );
        candidate
            .launch_tile_for_sink(
                &tensors,
                RunDoubled {
                    out_arg: out_binding.into_tensor_arg(),
                },
            )
            .expect("unit reduce sink launch should succeed");

        let bytes = client.read_one_unchecked(out_handle);
        let got = f32::from_bytes(&bytes);
        for b in 0..3 {
            for r in 0..7 {
                let row_sum: f32 = (0..19).map(|c| input_vals[(b * 7 + r) * 19 + c]).sum();
                let expected = 2.0 * row_sum;
                let actual = got[b * 7 + r];
                assert!(
                    (actual - expected).abs() < 1e-3,
                    "mismatch at [{b}, {r}]: got {actual}, want {expected}"
                );
            }
        }
    }

    struct RunBidirectional {
        in_binding: TensorBinding,
        out_arg: TensorArg,
    }

    impl TileLaunchReceiver for RunBidirectional {
        type Output = Result<(), Decline>;

        fn receive<L: TileLauncher>(self, prepared: Result<L, Decline>) -> Result<(), Decline> {
            let launch = prepared?;
            launch.launch_with_input::<StoredTileOperand, DoublingSink>(
                InputSlot { index: 0 },
                crate::kernels::testing::bound_back(self.in_binding),
                |sink| DoublingOperand {
                    values: self.out_arg,
                    sink,
                },
            )
        }
    }

    #[test]
    fn non_atomic_routines_run_bidirectional_unbound_io_non_pow2() {
        let client = cubecl::test_device().client();
        let hw = Hardware::from_client(&client);
        let shape = [3usize, 7, 19];
        let out_shape = [3usize, 7, 1];
        let input_vals: Vec<f32> = (0..(3 * 7 * 19)).map(|i| (i % 13) as f32).collect();
        let elements = ReduceElements {
            input: F32,
            accumulator: F32,
            out: F32,
        };
        let mut ran = 0usize;
        for candidate in ReduceCandidate::list(&hw) {
            let input_handle = client.create_from_slice(f32::as_bytes(&input_vals));
            let input_binding = TensorBinding {
                handle: input_handle.binding(),
                strides: [7 * 19, 19, 1].into(),
                shape: shape.into(),
                tiling: Default::default(),
            };
            let out_handle = client.empty(3 * 7 * size_of::<f32>());
            let out_binding = TensorBinding {
                handle: out_handle.clone().binding(),
                strides: [7, 1, 1].into(),
                shape: out_shape.into(),
                tiling: Default::default(),
            };
            let tensors = ReduceTensors::unbound_io(
                &client,
                Geometry::row_major(&shape),
                1,
                Geometry::row_major(&out_shape),
                2,
                ReduceOperation::Sum,
                elements,
            );
            match candidate.launch_tile_unbound_io(
                &tensors,
                RunBidirectional {
                    in_binding: input_binding,
                    out_arg: out_binding.into_tensor_arg(),
                },
            ) {
                Ok(()) => {
                    ran += 1;
                    let bytes = client.read_one_unchecked(out_handle);
                    let got = f32::from_bytes(&bytes);
                    for b in 0..3 {
                        for r in 0..7 {
                            let row_sum: f32 =
                                (0..19).map(|c| input_vals[(b * 7 + r) * 19 + c]).sum();
                            let expected = 2.0 * row_sum;
                            let actual = got[b * 7 + r];
                            assert!(
                                (actual - expected).abs() < 1e-3,
                                "{} mismatch at [{b}, {r}]: got {actual}, want {expected}",
                                candidate.name()
                            );
                        }
                    }
                }
                Err(err) if err.is_broken() => {
                    panic!("{} returned Broken: {err:?}", candidate.name());
                }
                Err(_) => {}
            }
        }
        assert!(ran > 0, "at least the unit reduce candidate should run");
    }
}
