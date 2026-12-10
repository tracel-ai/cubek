//! Co-partitioned row-pipeline Operation facade: [`RowPipeline`].

use crate::kernels::pipeline::cube_row_pipeline::CubeRowPipelineRoutine;
use crate::kernels::pipeline::helpers::{auto_residency, smem_bytes, smem_row_capacity};
use crate::kernels::pipeline::plane_row_pipeline::PlaneRowPipelineRoutine;
use crate::kernels::pipeline::tile_launch::PreparedRowPipeline;
use crate::kernels::pipeline::unit_row_pipeline::UnitRowPipelineRoutine;
use crate::kernels::pipeline::{
    CubeRowPipelineSettings, PlaneRowPipelineSettings, RowPipelineProblem, RowPipelineStrategy,
    RowPipelineTileLaunch, RowStageProgramLaunch, UnitRowPipelineSettings,
};
use cubecl::client::Client;
use cubecl::prelude::TensorBinding;
use cubecl::tile::Geometry;
use cubecl::tile::launch::{Decline, TileLaunchReceiver};
use cubek_std::Hardware;
use cubek_std::routine::Grid;

/// Co-partitioned row-pipeline Operation dispatching prepared [`RowPipelineTileLaunch`] instances
/// through [`TileLaunchReceiver`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RowPipeline {
    strategy: RowPipelineStrategy,
}

impl RowPipeline {
    /// Build a row-pipeline Operation configured with `strategy` without touching any device.
    pub fn new(strategy: RowPipelineStrategy) -> Self {
        Self { strategy }
    }

    /// Prepare a sink-targeting launch with a concrete `input` buffer on `client` and deliver it
    /// to `receiver`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_tile<P: RowStageProgramLaunch, V: TileLaunchReceiver>(
        &self,
        client: &Client,
        hw: &Hardware,
        problem: RowPipelineProblem,
        input: TensorBinding,
        out_geometry: &Geometry,
        program: P::Operand,
        receiver: V,
    ) -> V::Output {
        let prepared = prepare_strategy(hw, &problem, self.strategy).and_then(|(routine, grid)| {
            RowPipelineTileLaunch::<P>::for_sink(
                client,
                problem,
                routine,
                &grid,
                input,
                out_geometry,
                program,
            )
        });
        receiver.receive(prepared)
    }

    /// Prepare a bidirectional unbound-I/O launch (caller supplies both a [`TileOperand`] input at
    /// slot 0 and a [`DestinationLaunch`] output) and deliver it to `receiver`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_tile_unbound_io<P: RowStageProgramLaunch, V: TileLaunchReceiver>(
        &self,
        client: &Client,
        hw: &Hardware,
        problem: RowPipelineProblem,
        in_geometry: &Geometry,
        out_geometry: &Geometry,
        program: P::Operand,
        receiver: V,
    ) -> V::Output {
        let prepared = prepare_strategy(hw, &problem, self.strategy).and_then(|(routine, grid)| {
            RowPipelineTileLaunch::<P>::unbound_io(
                client,
                problem,
                routine,
                &grid,
                in_geometry,
                out_geometry,
                program,
            )
        });
        receiver.receive(prepared)
    }
}

/// Select and prepare the routine for `(hw, problem, strategy)`, falling back to the unconditional
/// unit + re-read floor under [`RowPipelineStrategy::Auto`].
pub(crate) fn prepare_strategy(
    hw: &Hardware,
    problem: &RowPipelineProblem,
    strategy: RowPipelineStrategy,
) -> Result<(PreparedRowPipeline, Grid), Decline> {
    match strategy {
        RowPipelineStrategy::Unit(settings) => {
            let (bp, grid) = UnitRowPipelineRoutine::prepare(hw, problem, &settings)?;
            Ok((PreparedRowPipeline::Unit(bp), grid))
        }
        RowPipelineStrategy::Plane(settings) => {
            let (bp, grid) = PlaneRowPipelineRoutine::prepare(hw, problem, &settings)?;
            Ok((PreparedRowPipeline::Plane(bp), grid))
        }
        RowPipelineStrategy::Cube(settings) => {
            let (bp, grid) = CubeRowPipelineRoutine::prepare(hw, problem, &settings)?;
            Ok((PreparedRowPipeline::Cube(bp), grid))
        }
        RowPipelineStrategy::Auto => prepare_auto(hw, problem),
    }
}

fn prepare_auto(
    hw: &Hardware,
    problem: &RowPipelineProblem,
) -> Result<(PreparedRowPipeline, Grid), Decline> {
    problem.validate()?;
    let row_len = problem.row_len();
    let smem_budget = hw.shared_memory_budget();

    if let Ok(plane_width) = hw.plane_dim()
        && plane_width > 1
    {
        let lanes = plane_width as usize;
        if row_len >= lanes * 4 {
            let planes = 4usize.min(lanes);
            let cube_units = lanes * planes;
            let per_unit = row_len.div_ceil(cube_units);
            let row_cap = smem_row_capacity(row_len);
            let smem_req = smem_bytes(planes + row_cap, problem.elements.accumulator);
            let residency = auto_residency(per_unit, 16, smem_req, smem_budget);
            let settings = CubeRowPipelineSettings {
                residency,
                vectors_per_unit_count: per_unit.max(1),
                planes_per_cube_count: planes,
            };
            if let Ok((bp, grid)) = CubeRowPipelineRoutine::prepare(hw, problem, &settings) {
                return Ok((PreparedRowPipeline::Cube(bp), grid));
            }
        }
        if row_len > 8 {
            let planes = 4usize;
            let per_lane = row_len.div_ceil(lanes);
            let row_cap = smem_row_capacity(row_len);
            let smem_req = smem_bytes(planes * row_cap, problem.elements.accumulator);
            let residency = auto_residency(per_lane, 16, smem_req, smem_budget);
            let settings = PlaneRowPipelineSettings {
                residency,
                vectors_per_unit_count: per_lane.max(1),
                planes_per_cube_count: planes,
            };
            if let Ok((bp, grid)) = PlaneRowPipelineRoutine::prepare(hw, problem, &settings) {
                return Ok((PreparedRowPipeline::Plane(bp), grid));
            }
        }
    }

    if row_len <= 16 {
        let reg_settings = UnitRowPipelineSettings {
            residency: crate::kernels::pipeline::RowResidency::Registers,
            vectors_per_unit_count: row_len.max(1),
        };
        if let Ok((bp, grid)) = UnitRowPipelineRoutine::prepare(hw, problem, &reg_settings) {
            return Ok((PreparedRowPipeline::Unit(bp), grid));
        }
    }

    let (bp, grid) = UnitRowPipelineRoutine::prepare(hw, problem, &UnitRowPipelineSettings::FLOOR)?;
    Ok((PreparedRowPipeline::Unit(bp), grid))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::ReduceElements;
    use crate::kernels::pipeline::{RowResidency, RowStageProgram};
    use core::marker::PhantomData;
    use cubecl::ir::{ElemType, ExpandValue, FloatKind, VectorSize};
    use cubecl::prelude::*;
    use cubecl::std::tensor::{
        ErasedTensor, ErasedTensorExpand, ErasedTensorOperationsExpand, WriteOnly, WritesLines,
    };
    use cubecl::tile::kind::{GlobalOperand, Write};
    use cubecl::tile::launch::{Destination, DestinationLaunch, TileLauncher, Unbound};
    use cubecl::tile::layout::RuntimeGeometry;
    use cubecl::tile::{Partitioning, Tile, TileSpec};
    use cubecl::{self as cubecl, cube, unexpanded};
    use cubek_microkernel::reduce::ReduceOperation;
    use cubek_std::devices;

    const F32: ElemType = ElemType::Float(FloatKind::F32);

    /// Direct buffer sink writing every output line unchanged into `values`.
    struct DirectBufferSink;

    #[derive(CubeType, CubeLaunch)]
    struct DirectBufferSinkArg<E: Numeric> {
        values: OwnedTensor<E>,
        shape: Sequence<u32>,
        strides: Sequence<u32>,
        #[cube(comptime)]
        axis_count: usize,
        #[cube(comptime)]
        spec: TileSpec,
    }

    struct DirectBufferWrites<E: Numeric, N: Size> {
        values: <OwnedTensor<E> as CubeType>::ExpandType,
        _n: PhantomData<N>,
    }

    impl<E: Numeric, N: Size> ErasedTensorOperationsExpand<E> for DirectBufferWrites<E, N> {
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
            store_direct::expand::<E, N>(scope, &mut self.values, index, value.into());
        }
    }

    impl<E: Numeric, N: Size> WritesLines<E> for DirectBufferWrites<E, N> {}

    #[cube]
    fn store_direct<E: Numeric, N: Size>(
        values: &mut OwnedTensor<E>,
        index: usize,
        value: Vector<E, N>,
    ) {
        let base = index * N::value();
        #[unroll]
        for lane in 0..N::value() {
            values[base + lane] = value.extract(lane);
        }
    }

    #[allow(clippy::extra_unused_type_parameters)]
    fn direct_sink<E: Numeric, V: Size>(_values: &OwnedTensor<E>) -> ErasedTensor<E, WriteOnly> {
        unexpanded!()
    }

    mod direct_sink {
        use super::*;

        pub fn expand<E: Numeric, V: Size>(
            _scope: &Scope,
            values: &<OwnedTensor<E> as CubeType>::ExpandType,
        ) -> ErasedTensorExpand<E, WriteOnly> {
            ErasedTensorExpand::new(DirectBufferWrites::<E, V> {
                values: ExpandTypeClone::clone_unchecked(values),
                _n: PhantomData,
            })
        }
    }

    #[cube]
    impl Destination for DirectBufferSink {
        type Arg<E: Numeric> = DirectBufferSinkArg<E>;
        type Served<E: Numeric> = Tile;

        fn serve<E: Numeric, V: Size>(arg: &mut Self::Arg<E>, partitioning: &Partitioning) -> Tile {
            let mut geometry = RuntimeGeometry::new();
            #[unroll]
            for axis in 0..comptime!(arg.axis_count) {
                geometry.push(*arg.shape.index(axis), *arg.strides.index(axis));
            }
            let sink = direct_sink::<E, V>(&arg.values);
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

    struct DirectBufferOperand {
        values: TensorArg,
        sink: Unbound,
    }

    impl DestinationLaunch for DirectBufferSink {
        type Operand = DirectBufferOperand;

        fn arg<E: Numeric>(operand: DirectBufferOperand) -> DirectBufferSinkArgLaunch<E> {
            let Unbound { spec, geometry, .. } = operand.sink;
            DirectBufferSinkArgLaunch::new(
                operand.values,
                geometry.shape().iter().map(|&e| e as u32).collect(),
                geometry.strides().iter().map(|&s| s as u32).collect(),
                geometry.rank(),
                spec,
            )
        }
    }

    /// Softmax stage program: stage 0 = Max(x), stage 1 = Sum(exp(x - max)),
    /// finish = exp(x - max) / sum.
    struct SoftmaxProgram;

    #[derive(CubeType, CubeLaunch)]
    struct EmptyArg {
        #[cube(comptime)]
        _unit: (),
    }

    #[cube]
    impl RowStageProgram for SoftmaxProgram {
        type Arg<E: Numeric> = EmptyArg;
        type Served<E: Numeric> = ();

        fn serve<E: Numeric>(_arg: &mut Self::Arg<E>) {}

        fn prepare_stage<E: Float>(
            _served: &Self::Served<E>,
            #[comptime] stage: usize,
            _outer: usize,
            _col: usize,
            x: E,
            reduced: &Array<E>,
        ) -> E {
            if comptime!(stage == 0) {
                x
            } else {
                (x - reduced[0usize]).exp()
            }
        }

        fn finish_cell<E: Float>(
            _served: &Self::Served<E>,
            _outer: usize,
            _col: usize,
            x: E,
            reduced: &Array<E>,
        ) -> E {
            (x - reduced[0usize]).exp() / reduced[1usize]
        }
    }

    impl RowStageProgramLaunch for SoftmaxProgram {
        type Operand = ();

        fn into_arg<E: Numeric>(_operand: ()) -> EmptyArgLaunch {
            EmptyArgLaunch::new(())
        }
    }

    /// LayerNorm stage program: stage 0 = Mean(x), stage 1 = Mean((x - mean)^2),
    /// finish = (x - mean) / sqrt(var + eps).
    struct LayerNormProgram;

    #[derive(CubeType, CubeLaunch)]
    struct EpsArg {
        eps: f32,
    }

    #[cube]
    impl RowStageProgram for LayerNormProgram {
        type Arg<E: Numeric> = EpsArg;
        type Served<E: Numeric> = f32;

        fn serve<E: Numeric>(arg: &mut Self::Arg<E>) -> f32 {
            arg.eps
        }

        fn prepare_stage<E: Float>(
            _served: &Self::Served<E>,
            #[comptime] stage: usize,
            _outer: usize,
            _col: usize,
            x: E,
            reduced: &Array<E>,
        ) -> E {
            if comptime!(stage == 0) {
                x
            } else {
                let d = x - reduced[0usize];
                d * d
            }
        }

        fn finish_cell<E: Float>(
            served: &Self::Served<E>,
            _outer: usize,
            _col: usize,
            x: E,
            reduced: &Array<E>,
        ) -> E {
            let d = x - reduced[0usize];
            d / (reduced[1usize] + E::cast_from(*served)).sqrt()
        }
    }

    impl RowStageProgramLaunch for LayerNormProgram {
        type Operand = f32;

        fn into_arg<E: Numeric>(operand: f32) -> EpsArgLaunch {
            EpsArgLaunch::new(operand)
        }
    }

    struct BufferedReceiver {
        out: TensorBinding,
    }

    impl TileLaunchReceiver for BufferedReceiver {
        type Output = Result<(), Decline>;

        fn receive<L: TileLauncher>(self, launcher: Result<L, Decline>) -> Result<(), Decline> {
            let launcher = launcher?;
            let out_arg = self.out.into_tensor_arg();
            launcher.launch_into::<DirectBufferSink>(|sink| DirectBufferOperand {
                values: out_arg,
                sink,
            })
        }
    }

    fn host_softmax(data: &[f32], shape: &[usize], axis: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; data.len()];
        let outer_before: usize = shape[..axis].iter().product();
        let row_len = shape[axis];
        let inner_after: usize = shape[axis + 1..].iter().product();
        for ob in 0..outer_before {
            for ia in 0..inner_after {
                let idx = |c: usize| (ob * row_len + c) * inner_after + ia;
                let max_v = (0..row_len)
                    .map(|c| data[idx(c)])
                    .fold(f32::NEG_INFINITY, f32::max);
                let sum_v: f32 = (0..row_len).map(|c| (data[idx(c)] - max_v).exp()).sum();
                for c in 0..row_len {
                    out[idx(c)] = (data[idx(c)] - max_v).exp() / sum_v;
                }
            }
        }
        out
    }

    fn host_layernorm(data: &[f32], shape: &[usize], axis: usize, eps: f32) -> Vec<f32> {
        let mut out = vec![0.0f32; data.len()];
        let outer_before: usize = shape[..axis].iter().product();
        let row_len = shape[axis];
        let inner_after: usize = shape[axis + 1..].iter().product();
        for ob in 0..outer_before {
            for ia in 0..inner_after {
                let idx = |c: usize| (ob * row_len + c) * inner_after + ia;
                let mean: f32 = (0..row_len).map(|c| data[idx(c)]).sum::<f32>() / row_len as f32;
                let var: f32 = (0..row_len)
                    .map(|c| {
                        let d = data[idx(c)] - mean;
                        d * d
                    })
                    .sum::<f32>()
                    / row_len as f32;
                let denom = (var + eps).sqrt();
                for c in 0..row_len {
                    out[idx(c)] = (data[idx(c)] - mean) / denom;
                }
            }
        }
        out
    }

    #[test]
    fn row_pipeline_routines_prepare_without_features() {
        let mut hw = devices::m2_pro();
        let props = std::sync::Arc::make_mut(&mut hw.properties);
        props.hardware.plane_size_min = 1;
        props.hardware.plane_size_max = 1;
        props.hardware.max_shared_memory_size = 0;

        let problem = RowPipelineProblem {
            shape: vec![5, 37],
            axis: 1,
            operations: vec![ReduceOperation::Max, ReduceOperation::Sum],
            elements: ReduceElements {
                input: F32,
                accumulator: F32,
                out: F32,
            },
        };

        assert!(matches!(
            prepare_strategy(
                &hw,
                &problem,
                RowPipelineStrategy::Plane(PlaneRowPipelineSettings {
                    residency: RowResidency::ReRead,
                    vectors_per_unit_count: 4,
                    planes_per_cube_count: 4,
                }),
            ),
            Err(Decline::Unserved { .. })
        ));
        assert!(matches!(
            prepare_strategy(
                &hw,
                &problem,
                RowPipelineStrategy::Cube(CubeRowPipelineSettings {
                    residency: RowResidency::ReRead,
                    vectors_per_unit_count: 4,
                    planes_per_cube_count: 4,
                }),
            ),
            Err(Decline::Unserved { .. })
        ));
        assert!(matches!(
            prepare_strategy(
                &hw,
                &problem,
                RowPipelineStrategy::Unit(UnitRowPipelineSettings {
                    residency: RowResidency::SharedMemory,
                    vectors_per_unit_count: 4,
                }),
            ),
            Err(Decline::Unserved { .. })
        ));
        // Auto and Unit + ReRead always succeed without plane ops or shared memory.
        assert!(prepare_strategy(&hw, &problem, RowPipelineStrategy::Auto).is_ok());
        assert!(
            prepare_strategy(
                &hw,
                &problem,
                RowPipelineStrategy::Unit(UnitRowPipelineSettings::FLOOR),
            )
            .is_ok()
        );
    }

    #[test]
    fn row_pipeline_scopes_and_residency_match_reference() {
        let client = cubecl::test_device().client();
        let hw = Hardware::from_client(&client);

        let cases: &[(&[usize], usize)] = &[
            (&[3, 7, 19], 2), // non-pow2 innermost
            (&[3, 19, 5], 1), // non-pow2 middle axis
            (&[4, 137], 1),   // wider than typical plane width (32/64)
        ];

        for &(shape, axis) in cases {
            let total: usize = shape.iter().product();
            let row_len = shape[axis];
            let input_vals: Vec<f32> = (0..total)
                .map(|i| (((i * 11 + 5) % 17) as f32 - 8.0) * 0.25)
                .collect();
            let mut strides = vec![1usize; shape.len()];
            for d in (0..shape.len().saturating_sub(1)).rev() {
                strides[d] = strides[d + 1] * shape[d + 1];
            }
            let geometry = Geometry::row_major(shape);
            let elements = ReduceElements {
                input: F32,
                accumulator: F32,
                out: F32,
            };

            let residencies = [
                RowResidency::Registers,
                RowResidency::SharedMemory,
                RowResidency::ReRead,
            ];
            let mut strategies = vec![RowPipelineStrategy::Auto];
            for residency in residencies {
                strategies.push(RowPipelineStrategy::Unit(UnitRowPipelineSettings {
                    residency,
                    vectors_per_unit_count: row_len.min(32),
                }));
                strategies.push(RowPipelineStrategy::Plane(PlaneRowPipelineSettings {
                    residency,
                    vectors_per_unit_count: 8,
                    planes_per_cube_count: 2,
                }));
                strategies.push(RowPipelineStrategy::Cube(CubeRowPipelineSettings {
                    residency,
                    vectors_per_unit_count: 8,
                    planes_per_cube_count: 2,
                }));
            }

            let softmax_expected = host_softmax(&input_vals, shape, axis);
            let eps = 1e-5f32;
            let layernorm_expected = host_layernorm(&input_vals, shape, axis, eps);

            let mut softmax_ran = 0usize;
            let mut layernorm_ran = 0usize;

            for &strategy in &strategies {
                // Softmax
                {
                    let in_handle = client.create_from_slice(f32::as_bytes(&input_vals));
                    let in_binding = TensorBinding {
                        handle: in_handle.binding(),
                        strides: strides.clone().into(),
                        shape: shape.to_vec().into(),
                        tiling: Default::default(),
                    };
                    let out_handle = client.empty(total * size_of::<f32>());
                    let out_binding = TensorBinding {
                        handle: out_handle.clone().binding(),
                        strides: strides.clone().into(),
                        shape: shape.to_vec().into(),
                        tiling: Default::default(),
                    };
                    let problem = RowPipelineProblem {
                        shape: shape.to_vec(),
                        axis,
                        operations: vec![ReduceOperation::Max, ReduceOperation::Sum],
                        elements,
                    };
                    match RowPipeline::new(strategy).launch_tile::<SoftmaxProgram, _>(
                        &client,
                        &hw,
                        problem,
                        in_binding,
                        &geometry,
                        (),
                        BufferedReceiver { out: out_binding },
                    ) {
                        Ok(()) => {
                            softmax_ran += 1;
                            let bytes = client.read_one_unchecked(out_handle);
                            let got = f32::from_bytes(&bytes);
                            for (i, (&a, &b)) in got.iter().zip(softmax_expected.iter()).enumerate()
                            {
                                assert!(
                                    (a - b).abs() < 1e-4,
                                    "softmax {strategy:?} shape={shape:?} axis={axis} idx={i}: got {a}, want {b}"
                                );
                            }
                        }
                        Err(err) if err.is_broken() => {
                            panic!("softmax {strategy:?} returned Broken: {err:?}");
                        }
                        Err(_) => {}
                    }
                }

                // LayerNorm
                {
                    let in_handle = client.create_from_slice(f32::as_bytes(&input_vals));
                    let in_binding = TensorBinding {
                        handle: in_handle.binding(),
                        strides: strides.clone().into(),
                        shape: shape.to_vec().into(),
                        tiling: Default::default(),
                    };
                    let out_handle = client.empty(total * size_of::<f32>());
                    let out_binding = TensorBinding {
                        handle: out_handle.clone().binding(),
                        strides: strides.clone().into(),
                        shape: shape.to_vec().into(),
                        tiling: Default::default(),
                    };
                    let problem = RowPipelineProblem {
                        shape: shape.to_vec(),
                        axis,
                        operations: vec![ReduceOperation::Mean, ReduceOperation::Mean],
                        elements,
                    };
                    match RowPipeline::new(strategy).launch_tile::<LayerNormProgram, _>(
                        &client,
                        &hw,
                        problem,
                        in_binding,
                        &geometry,
                        eps,
                        BufferedReceiver { out: out_binding },
                    ) {
                        Ok(()) => {
                            layernorm_ran += 1;
                            let bytes = client.read_one_unchecked(out_handle);
                            let got = f32::from_bytes(&bytes);
                            for (i, (&a, &b)) in
                                got.iter().zip(layernorm_expected.iter()).enumerate()
                            {
                                assert!(
                                    (a - b).abs() < 1e-4,
                                    "layernorm {strategy:?} shape={shape:?} axis={axis} idx={i}: got {a}, want {b}"
                                );
                            }
                        }
                        Err(err) if err.is_broken() => {
                            panic!("layernorm {strategy:?} returned Broken: {err:?}");
                        }
                        Err(_) => {}
                    }
                }
            }

            assert!(
                softmax_ran >= 4,
                "expected multiple scopes/residencies to run for softmax shape={shape:?} axis={axis}, got {softmax_ran}"
            );
            assert!(
                layernorm_ran >= 4,
                "expected multiple scopes/residencies to run for layernorm shape={shape:?} axis={axis}, got {layernorm_ran}"
            );
        }
    }
}
