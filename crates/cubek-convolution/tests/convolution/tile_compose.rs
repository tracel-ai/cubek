//! Composed GPU tests exercising tiled convolution through [`TileLauncher`] into chained
//! [`TileTransform`]s and stateful [`ReduceDestination`] in a single launch, allocating no
//! intermediate unreduced convolution output buffer.

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::{
    ChainedTransform, Decline, MappedDestination, TileLaunchReceiver, TileLauncher, TileTransform,
    TileTransformLaunch,
};
use cubecl::tile::procedural::{Constant, Procedural};
use cubecl::tile::{Geometry, Partitioning, Region, Tile};
use cubecl::{self as cubecl, cube};
use cubek_convolution::kernels::tiled::{
    ConvStrategy, ConvTensors, Convolution, CubeStagedConvCandidate, PlaneWindowConvRoutine,
};
use cubek_convolution::launch::SpatialWindow;
use cubek_matmul::definition::{MatmulElems, MatmulGlobalElems};
use cubek_microkernel::reduce::{
    ReduceDestination, ReduceDestinationOperand, ReduceOperation, ValuesReduceCarrierFamily,
};
use cubek_std::routine::Routine;
use cubek_std::{Hardware, InputBinding};
use half::f16;

const F32: ElemType = ElemType::Float(FloatKind::F32);
const F16: ElemType = ElemType::Float(FloatKind::F16);

#[derive(CubeType, CubeLaunch)]
struct ScalarTransformArg {
    value: f32,
}

/// Composable [`TileTransform`] adding a runtime scalar to every finished tile cell.
struct ShiftTransform;

#[cube]
impl TileTransform for ShiftTransform {
    type Arg<E: Numeric> = ScalarTransformArg;
    type Served<E: Numeric> = Tile;

    fn serve<E: Numeric, V: Size>(
        arg: &mut Self::Arg<E>,
        partitioning: &Partitioning,
    ) -> Self::Served<E> {
        let space = comptime!(partitioning.space().clone());
        Procedural::new::<E, Constant<E>>(
            space,
            Constant::<E> {
                value: E::cast_from(arg.value),
            },
        )
        .tile_in::<E>(partitioning)
    }

    fn apply<E: Numeric>(served: &mut Self::Served<E>, at: &Region, sum: &Tile) -> Tile {
        sum.add_procedural(&served.at(at))
    }
}

impl TileTransformLaunch for ShiftTransform {
    type Operand = f32;

    fn arg<E: Numeric>(operand: Self::Operand) -> ScalarTransformArgLaunch {
        ScalarTransformArgLaunch::new(operand)
    }
}

/// Composable [`TileTransform`] multiplying every finished tile cell by a runtime scalar.
struct ScaleTransform;

#[cube]
impl TileTransform for ScaleTransform {
    type Arg<E: Numeric> = ScalarTransformArg;
    type Served<E: Numeric> = Tile;

    fn serve<E: Numeric, V: Size>(
        arg: &mut Self::Arg<E>,
        partitioning: &Partitioning,
    ) -> Self::Served<E> {
        let space = comptime!(partitioning.space().clone());
        Procedural::new::<E, Constant<E>>(
            space,
            Constant::<E> {
                value: E::cast_from(arg.value),
            },
        )
        .tile_in::<E>(partitioning)
    }

    fn apply<E: Numeric>(served: &mut Self::Served<E>, at: &Region, sum: &Tile) -> Tile {
        sum.mul_procedural(&served.at(at))
    }
}

impl TileTransformLaunch for ScaleTransform {
    type Operand = f32;

    fn arg<E: Numeric>(operand: Self::Operand) -> ScalarTransformArgLaunch {
        ScalarTransformArgLaunch::new(operand)
    }
}

struct ComposedReduceReceiver {
    shift: f32,
    scale: f32,
    operation: ReduceOperation,
    out: TensorBinding,
}

impl TileLaunchReceiver for ComposedReduceReceiver {
    type Output = Result<(), Decline>;

    fn receive<L: TileLauncher>(self, launcher: Result<L, Decline>) -> Self::Output {
        let launcher = launcher?;
        let co_dim = launcher
            .spec()
            .output
            .as_ref()
            .and_then(|port| port.unbound.spec.projection().physical_dimensions())
            .and_then(|dims| dims.last().copied())
            .ok_or(Decline::Unserved {
                why: "expected a direct or flattened output projection with an output-channel axis",
            })?;
        let reduce =
            ReduceDestinationOperand::bind(launcher.spec(), co_dim, self.operation, self.out)?;
        launcher.launch_into::<MappedDestination<
            ChainedTransform<ShiftTransform, ScaleTransform>,
            ReduceDestination<ValuesReduceCarrierFamily>,
        >>(|_| ((self.shift, self.scale), reduce))
    }
}

struct Conv2dShape {
    batch: usize,
    in_h: usize,
    in_w: usize,
    in_c: usize,
    out_c: usize,
    k_h: usize,
    k_w: usize,
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
}

impl Conv2dShape {
    fn out_h(&self) -> usize {
        (self.in_h + 2 * self.padding[0] - self.dilation[0] * (self.k_h - 1) - 1) / self.stride[0]
            + 1
    }

    fn out_w(&self) -> usize {
        (self.in_w + 2 * self.padding[1] - self.dilation[1] * (self.k_w - 1) - 1) / self.stride[1]
            + 1
    }

    fn windows(&self) -> [SpatialWindow; 2] {
        [
            SpatialWindow {
                stride: self.stride[0],
                padding: self.padding[0],
                dilation: self.dilation[0],
            },
            SpatialWindow {
                stride: self.stride[1],
                padding: self.padding[1],
                dilation: self.dilation[1],
            },
        ]
    }
}

/// Exact CPU host reference: 2D forward conv (NHWC) -> +bias[co] -> +shift -> *scale -> reduce along CO.
fn host_conv_bias_shift_scale_reduce(
    shape: &Conv2dShape,
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    shift: f32,
    scale: f32,
    operation: ReduceOperation,
) -> Vec<f32> {
    let out_h = shape.out_h();
    let out_w = shape.out_w();
    let mut reduced = vec![0.0f32; shape.batch * out_h * out_w];

    for b in 0..shape.batch {
        for oh in 0..out_h {
            for ow in 0..out_w {
                let mut channel_vals = Vec::with_capacity(shape.out_c);
                for (co, &bias_co) in bias.iter().enumerate().take(shape.out_c) {
                    let mut acc = 0.0f32;
                    for kh in 0..shape.k_h {
                        let ih = (oh * shape.stride[0] + kh * shape.dilation[0]) as isize
                            - shape.padding[0] as isize;
                        if ih < 0 || ih >= shape.in_h as isize {
                            continue;
                        }
                        for kw in 0..shape.k_w {
                            let iw = (ow * shape.stride[1] + kw * shape.dilation[1]) as isize
                                - shape.padding[1] as isize;
                            if iw < 0 || iw >= shape.in_w as isize {
                                continue;
                            }
                            for ci in 0..shape.in_c {
                                let in_idx = ((b * shape.in_h + ih as usize) * shape.in_w
                                    + iw as usize)
                                    * shape.in_c
                                    + ci;
                                // Weight layout is [CO, KH, KW, CI].
                                let w_idx =
                                    ((co * shape.k_h + kh) * shape.k_w + kw) * shape.in_c + ci;
                                acc += input[in_idx] * weight[w_idx];
                            }
                        }
                    }
                    channel_vals.push((acc + bias_co + shift) * scale);
                }

                let val = match operation {
                    ReduceOperation::Sum => channel_vals.iter().copied().sum::<f32>(),
                    ReduceOperation::Mean => {
                        channel_vals.iter().copied().sum::<f32>() / shape.out_c as f32
                    }
                    ReduceOperation::Max => channel_vals
                        .iter()
                        .copied()
                        .fold(f32::NEG_INFINITY, f32::max),
                    other => panic!("unsupported test operation: {other:?}"),
                };
                reduced[(b * out_h + oh) * out_w + ow] = val;
            }
        }
    }

    reduced
}

fn upload_tensor(client: &Client, data: &[f32], shape: &[usize], elem: ElemType) -> TensorHandle {
    let bytes: Vec<u8> = match elem {
        F32 => bytemuck::cast_slice(data).to_vec(),
        F16 => {
            let halves: Vec<f16> = data.iter().map(|&v| f16::from_f32(v)).collect();
            bytemuck::cast_slice(&halves).to_vec()
        }
        other => panic!("unsupported test element: {other:?}"),
    };
    let handle = client.create_from_slice(&bytes);
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    TensorHandle::new(handle, shape.to_vec(), strides, elem)
}

fn read_tensor_f32(client: &Client, tensor: &TensorHandle, elem: ElemType) -> Vec<f32> {
    let bytes = client
        .read_one(tensor.handle.clone())
        .expect("reading reduced output tensor should succeed");
    match elem {
        F32 => bytemuck::cast_slice::<u8, f32>(&bytes).to_vec(),
        F16 => bytemuck::cast_slice::<u8, f16>(&bytes)
            .iter()
            .map(|&v| v.to_f32())
            .collect(),
        other => panic!("unsupported test element: {other:?}"),
    }
}

fn deterministic_values(len: usize, modulus: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 7 + 3) % modulus) as f32 - (modulus as f32) * 0.5) * scale)
        .collect()
}

fn run_composed_case(
    strategy_kind: &str,
    strategies: Vec<ConvStrategy>,
    shape: &Conv2dShape,
    elem: ElemType,
    operations: &[ReduceOperation],
    tolerance: f32,
) {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let out_h = shape.out_h();
    let out_w = shape.out_w();

    let input_shape = [shape.batch, shape.in_h, shape.in_w, shape.in_c];
    let weight_shape = [shape.out_c, shape.k_h, shape.k_w, shape.in_c];
    let bias_shape = [shape.out_c];
    let unreduced_out_shape = [shape.batch, out_h, out_w, shape.out_c];
    let reduced_out_shape = [shape.batch, out_h, out_w, 1];

    // Exact dyadic rationals so f16 inputs match host f32 cleanly.
    let input_host = deterministic_values(input_shape.iter().product(), 5, 0.25);
    let weight_host = deterministic_values(weight_shape.iter().product(), 5, 0.25);
    let bias_host = deterministic_values(shape.out_c, 7, 0.5);
    let shift = 0.75f32;
    let scale = 0.5f32;

    let input_dev = upload_tensor(&client, &input_host, &input_shape, elem);
    let weight_dev = upload_tensor(&client, &weight_host, &weight_shape, elem);
    let bias_dev = upload_tensor(&client, &bias_host, &bias_shape, elem);
    let dtypes = MatmulElems::from_globals(&MatmulGlobalElems {
        lhs: elem,
        rhs: elem,
        out: elem,
    });
    let windows = shape.windows();

    for &operation in operations {
        let mut launched = false;
        let mut declines = Vec::new();
        let out_dev = upload_tensor(
            &client,
            &vec![-999.0f32; reduced_out_shape.iter().product()],
            &reduced_out_shape,
            elem,
        );

        for strategy in &strategies {
            let tensors = ConvTensors::forward_for_sink(
                &client,
                InputBinding::new(input_dev.clone().binding(), elem),
                InputBinding::new(weight_dev.clone().binding(), elem),
                Some(InputBinding::new(bias_dev.clone().binding(), elem)),
                Geometry::row_major(&unreduced_out_shape),
                &windows,
                dtypes.clone(),
            )
            .expect("ConvTensors::forward_for_sink should accept valid non-pow2 shape");

            let result = Convolution::new(strategy.clone()).launch_tile(
                &hw,
                tensors,
                ComposedReduceReceiver {
                    shift,
                    scale,
                    operation,
                    out: out_dev.clone().binding(),
                },
            );
            match result {
                Ok(()) => {
                    launched = true;
                    break;
                }
                Err(decline) => declines.push(decline),
            }
        }

        assert!(
            launched,
            "{strategy_kind}: expected at least one listed setting to serve composed conv+bias+shift+scale+{operation:?}; declines: {declines:?}"
        );

        let actual = read_tensor_f32(&client, &out_dev, elem);
        let expected = host_conv_bias_shift_scale_reduce(
            shape,
            &input_host,
            &weight_host,
            &bias_host,
            shift,
            scale,
            operation,
        );

        assert_eq!(actual.len(), expected.len());
        for (idx, (&got, &want)) in actual.iter().zip(expected.iter()).enumerate() {
            let diff = (got - want).abs();
            assert!(
                diff <= tolerance,
                "{strategy_kind} {operation:?} mismatch at index {idx}: got {got}, expected {want} (diff {diff} > {tolerance})"
            );
        }
    }
}

#[test]
fn plane_window_conv_bias_chained_transforms_and_reduce_non_pow2() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let strategies: Vec<ConvStrategy> = PlaneWindowConvRoutine::settings(&hw)
        .into_iter()
        .map(ConvStrategy::PlaneWindow)
        .collect();
    let shape = Conv2dShape {
        batch: 1,
        in_h: 5,
        in_w: 7,
        in_c: 5,
        out_c: 2,
        k_h: 3,
        k_w: 3,
        stride: [1, 1],
        padding: [1, 1],
        dilation: [1, 1],
    };
    run_composed_case(
        "PlaneWindow",
        strategies,
        &shape,
        F32,
        &[
            ReduceOperation::Sum,
            ReduceOperation::Mean,
            ReduceOperation::Max,
        ],
        1e-4,
    );
}

#[test]
fn cube_staged_conv_bias_chained_transforms_and_reduce_non_pow2() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let strategies: Vec<ConvStrategy> = CubeStagedConvCandidate::list(&hw)
        .into_iter()
        .map(|candidate| ConvStrategy::CubeStaged(*candidate.settings()))
        .collect();
    // A device without plane matrix instructions lists no staged setting.
    if strategies.is_empty() {
        return;
    }
    let shape = Conv2dShape {
        batch: 2,
        in_h: 5,
        in_w: 7,
        in_c: 16,
        out_c: 13,
        k_h: 3,
        k_w: 3,
        stride: [1, 1],
        padding: [1, 1],
        dilation: [1, 1],
    };
    run_composed_case(
        "CubeStaged",
        strategies,
        &shape,
        F16,
        &[
            ReduceOperation::Sum,
            ReduceOperation::Mean,
            ReduceOperation::Max,
        ],
        2e-2,
    );
}

#[test]
fn plane_window_reduce_destination_declines_when_co_exceeds_owner_box() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let shape = Conv2dShape {
        batch: 1,
        in_h: 5,
        in_w: 7,
        in_c: 5,
        out_c: 64,
        k_h: 3,
        k_w: 3,
        stride: [1, 1],
        padding: [1, 1],
        dilation: [1, 1],
    };
    let out_h = shape.out_h();
    let out_w = shape.out_w();
    let input_dev = TensorHandle::empty(
        &client,
        vec![shape.batch, shape.in_h, shape.in_w, shape.in_c],
        F32,
    );
    let weight_dev = TensorHandle::empty(
        &client,
        vec![shape.out_c, shape.k_h, shape.k_w, shape.in_c],
        F32,
    );
    let out_dev = TensorHandle::empty(&client, vec![shape.batch, out_h, out_w, 1], F32);
    let dtypes = MatmulElems::from_globals(&MatmulGlobalElems {
        lhs: F32,
        rhs: F32,
        out: F32,
    });
    let windows = shape.windows();

    struct AssertDeclined {
        out: TensorBinding,
    }

    impl TileLaunchReceiver for AssertDeclined {
        type Output = Result<(), Decline>;

        fn receive<L: TileLauncher>(self, launcher: Result<L, Decline>) -> Self::Output {
            let launcher = launcher?;
            let co_dim = launcher
                .spec()
                .output
                .as_ref()
                .and_then(|port| port.unbound.spec.projection().physical_dimensions())
                .and_then(|dims| dims.last().copied())
                .expect("expected output-channel dimension in spec");
            assert!(
                !launcher.spec().owner_contract.covers(co_dim),
                "unit-scoped plane-window owner should not cover CO=64"
            );
            let err = ReduceDestinationOperand::bind(
                launcher.spec(),
                co_dim,
                ReduceOperation::Sum,
                self.out,
            );
            assert!(
                matches!(err, Err(Decline::Unserved { .. })),
                "ReduceDestinationOperand::bind should decline uncovered CO"
            );
            Ok(())
        }
    }

    let settings = PlaneWindowConvRoutine::settings(&hw);
    assert!(!settings.is_empty());
    let mut checked = 0usize;
    for setting in settings {
        let tensors = ConvTensors::forward_for_sink(
            &client,
            InputBinding::new(input_dev.clone().binding(), F32),
            InputBinding::new(weight_dev.clone().binding(), F32),
            None,
            Geometry::row_major(&[shape.batch, out_h, out_w, shape.out_c]),
            &windows,
            dtypes.clone(),
        )
        .expect("ConvTensors::forward_for_sink should accept CO=64");
        if Convolution::new(ConvStrategy::PlaneWindow(setting))
            .launch_tile(
                &hw,
                tensors,
                AssertDeclined {
                    out: out_dev.clone().binding(),
                },
            )
            .is_ok()
        {
            checked += 1;
        }
    }
    assert!(
        checked > 0,
        "at least one PlaneWindow setting should prepare"
    );
}
