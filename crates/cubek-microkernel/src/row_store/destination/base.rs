//! Stateful block-quantized row-encoding destination: [`EncodedRowDestination`].

use core::marker::PhantomData;

use super::arg::{EncodedRowDestinationArg, EncodedRowDestinationArgLaunch};
use super::operand::EncodedRowDestinationOperand;
use super::served::ServedEncodedRowDestination;
use cubecl::ir::{ExpandValue, VectorSize};
use cubecl::std::tensor::{
    ErasedTensor, ErasedTensorExpand, ErasedTensorOperationsExpand, WriteOnly, WritesLines,
};
use cubecl::tile::Partitioning;
use cubecl::tile::kind::{GlobalOperand, Write};
use cubecl::tile::launch::{Destination, DestinationLaunch};
use cubecl::tile::layout::RuntimeGeometry;
use cubecl::{self as cubecl, cube, prelude::*, unexpanded};

/// A stateful [`Destination`] that stages each finished cube tile in shared memory and encodes it
/// into a packed block-scaled output tensor without materializing an unquantized global buffer.
///
/// # Assumptions
///
/// - Built through [`EncodedRowDestinationOperand::bind`], which validates that the upstream
///   launcher's [`OwnerContract`](cubecl::tile::launch::OwnerContract) is cube-scoped, uniform,
///   and covers the block-quantization axis.
///
/// # Guarantees
///
/// - Every bound launch encodes each cube's tile cooperatively with barriers strictly inside
///   `ComputeScope::Cube`.
pub struct EncodedRowDestination;

struct NoopEncodedWrites<E: Numeric, N: Size> {
    _marker: PhantomData<(E, N)>,
}

impl<E: Numeric, N: Size> ErasedTensorOperationsExpand<E> for NoopEncodedWrites<E, N> {
    fn __expand_vector_size_method(&self, scope: &Scope) -> VectorSize {
        <N as Size>::__expand_value(scope)
    }

    fn __expand_lines_method(&self, scope: &Scope) -> NativeExpand<usize> {
        0usize.__expand_runtime_method(scope)
    }

    fn __expand_write_line_method(
        &mut self,
        _scope: &Scope,
        _index: NativeExpand<usize>,
        _value: ExpandValue,
    ) {
    }
}

impl<E: Numeric, N: Size> WritesLines<E> for NoopEncodedWrites<E, N> {}

#[allow(clippy::extra_unused_type_parameters)]
fn noop_encoded_sink<E: Numeric, V: Size>() -> ErasedTensor<E, WriteOnly> {
    unexpanded!()
}

mod noop_encoded_sink {
    use super::*;

    pub fn expand<E: Numeric, V: Size>(_scope: &Scope) -> ErasedTensorExpand<E, WriteOnly> {
        ErasedTensorExpand::new(NoopEncodedWrites::<E, V> {
            _marker: PhantomData,
        })
    }
}

#[cube]
impl Destination for EncodedRowDestination {
    type Arg<E: Numeric> = EncodedRowDestinationArg;
    type Served<E: Numeric> = ServedEncodedRowDestination;

    fn serve<E: Numeric, V: Size>(
        arg: &mut Self::Arg<E>,
        partitioning: &Partitioning,
    ) -> Self::Served<E> {
        let mut geometry = RuntimeGeometry::new();
        #[unroll]
        for axis in 0..comptime!(arg.axis_count) {
            geometry.push(
                *arg.template_shape.index(axis),
                *arg.template_strides.index(axis),
            );
        }
        let sink = noop_encoded_sink::<E, V>();
        let width = V::value();
        let template = GlobalOperand::sink::<E>(
            sink,
            geometry,
            width,
            comptime!(partitioning.space().clone()),
            comptime!(arg.template_spec.clone()),
            Write::Replace,
        )
        .tile::<E>(comptime!(partitioning.levels().to_vec()));
        let out = arg.out.tile_mut(partitioning);
        ServedEncodedRowDestination::new(template, out)
    }
}

impl DestinationLaunch for EncodedRowDestination {
    type Operand = EncodedRowDestinationOperand;

    fn arg<E: Numeric>(operand: Self::Operand) -> EncodedRowDestinationArgLaunch {
        let axis_count = operand.template_shape.len();
        EncodedRowDestinationArgLaunch::new(
            operand.out,
            operand.template_shape.into_iter().collect(),
            operand.template_strides.into_iter().collect(),
            axis_count,
            operand.template_spec,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::prelude::TensorBinding;
    use cubecl::tile::launch::{Decline, Grid, OperandPort, OwnerContract, TileLaunchSpec};
    use cubecl::tile::space::ComputeScope;
    use cubecl::tile::{Dimension, Geometry, Launcher, Levels, Partitioning, Space};

    const M: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    fn sample_spec(
        scope: ComputeScope,
        covered_axes: Vec<Dimension>,
        uniform_consume: bool,
    ) -> (TileLaunchSpec, cubecl::tile::TileTensorLaunch) {
        let client = cubecl::test_device().client();
        let space = Space::new(&[(M, 4), (N, 32)]);
        let partitioning =
            Partitioning::new(space.clone(), Levels::leaf(&[(M, 4), (N, 32)]).build());
        let launcher = Launcher::new(&client, partitioning, &space, Grid::FromLevels)
            .expect("sample launcher builds");
        let unbound = launcher
            .unbound(&Geometry::row_major(&[4, 32]))
            .dimensions(&[M, N])
            .build_spec()
            .expect("sample unbound spec builds");
        let out_handle = client.empty(4 * 32 * size_of::<f32>());
        let out_binding = TensorBinding {
            handle: out_handle.binding(),
            shape: vec![4, 32].into(),
            strides: vec![32, 1].into(),
            tiling: Default::default(),
        };
        let out_tensor = launcher
            .arg(out_binding, F32)
            .dimensions(&[M, N])
            .build()
            .expect("sample out tensor binds")
            .arg();
        let spec = TileLaunchSpec {
            inputs: vec![None],
            output: Some(OperandPort {
                width_count: 1,
                element_count: 128,
                unbound,
            }),
            owner_contract: OwnerContract {
                scope,
                covered_axes,
                uniform_consume,
            },
        };
        (spec, out_tensor)
    }

    #[test]
    fn stateful_destination_declines_uncovered_axis_and_non_cube_scope() {
        // Non-cube scope declines.
        let (unit_spec, out_unit) = sample_spec(ComputeScope::Unit, vec![N], true);
        assert!(matches!(
            EncodedRowDestinationOperand::bind(&unit_spec, N, out_unit),
            Err(Decline::Unserved { .. })
        ));

        // Non-uniform consume declines.
        let (non_uniform, out_nu) = sample_spec(ComputeScope::Cube, vec![N], false);
        assert!(matches!(
            EncodedRowDestinationOperand::bind(&non_uniform, N, out_nu),
            Err(Decline::Unserved { .. })
        ));

        // Uncovered block axis declines.
        let (uncovered, out_uc) = sample_spec(ComputeScope::Cube, vec![M], true);
        assert!(matches!(
            EncodedRowDestinationOperand::bind(&uncovered, N, out_uc),
            Err(Decline::Unserved { .. })
        ));

        // Cube scope + uniform + covered block axis binds cleanly.
        let (valid, out_ok) = sample_spec(ComputeScope::Cube, vec![M, N], true);
        assert!(EncodedRowDestinationOperand::bind(&valid, N, out_ok).is_ok());
    }
}
