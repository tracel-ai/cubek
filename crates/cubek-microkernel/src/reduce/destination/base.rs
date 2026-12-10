//! Stateful reduction [`Destination`] marker: [`ReduceDestination`].

use core::marker::PhantomData;

use super::arg::{ReduceDestinationArg, ReduceDestinationArgLaunch};
use super::operand::ReduceDestinationOperand;
use super::served::ServedReduceDestination;
use crate::reduce::ReduceCarrierFamily;
use cubecl::ir::{ExpandValue, VectorSize};
use cubecl::std::tensor::{
    ErasedTensor, ErasedTensorExpand, ErasedTensorOperationsExpand, WriteOnly, WritesLines,
};
use cubecl::tile::Partitioning;
use cubecl::tile::kind::{GlobalOperand, Write};
use cubecl::tile::launch::{Destination, DestinationLaunch};
use cubecl::tile::layout::RuntimeGeometry;
use cubecl::{self as cubecl, cube, prelude::*, unexpanded};

/// A stateful [`Destination`] that reduces every finished upstream output tile along a covered
/// axis using carrier family `F` and writes only the reduced result to global memory.
///
/// # Assumptions
///
/// - The upstream launcher genuinely upholds the
///   [`OwnerContract`](cubecl::tile::launch::OwnerContract) validated by
///   [`ReduceDestinationOperand::bind`].
/// - The output buffer resides on the launch device.
///
/// # Guarantees
///
/// - Host binding via [`ReduceDestinationOperand::bind`] rejects any launch whose
///   [`OwnerContract`](cubecl::tile::launch::OwnerContract) omits the reduction axis or uses an
///   unsupported scope with [`Decline::Unserved`](cubecl::tile::launch::Decline::Unserved).
/// - Every bound launch reduces each output cell within its owner's `open..close` using barriers
///   strictly within `OwnerContract::scope` and never allocates or writes the unreduced upstream
///   output buffer.
pub struct ReduceDestination<F: ReduceCarrierFamily>(PhantomData<F>);

struct NoopSinkWrites<E: Numeric, N: Size> {
    _marker: PhantomData<(E, N)>,
}

impl<E: Numeric, N: Size> ErasedTensorOperationsExpand<E> for NoopSinkWrites<E, N> {
    fn __expand_vector_size_method(&self, scope: &Scope) -> VectorSize {
        <N as Size>::__expand_value(scope)
    }

    fn __expand_lines_method(&self, scope: &Scope) -> NativeExpand<usize> {
        0usize.into_expand(scope)
    }

    fn __expand_write_line_method(
        &mut self,
        _scope: &Scope,
        _index: NativeExpand<usize>,
        _value: ExpandValue,
    ) {
    }
}

impl<E: Numeric, N: Size> WritesLines<E> for NoopSinkWrites<E, N> {}

#[allow(clippy::extra_unused_type_parameters)]
fn noop_sink<E: Numeric, V: Size>() -> ErasedTensor<E, WriteOnly> {
    unexpanded!()
}

mod noop_sink {
    use super::*;

    pub fn expand<E: Numeric, V: Size>(_scope: &Scope) -> ErasedTensorExpand<E, WriteOnly> {
        ErasedTensorExpand::new(NoopSinkWrites::<E, V> {
            _marker: PhantomData,
        })
    }
}

#[cube]
impl<F: ReduceCarrierFamily> Destination for ReduceDestination<F> {
    type Arg<E: Numeric> = ReduceDestinationArg<E>;
    type Served<E: Numeric> = ServedReduceDestination<F, E>;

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
        let sink = noop_sink::<E, V>();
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

        ServedReduceDestination::<F, E>::new(
            template,
            arg.out.clone(),
            arg.out_strides.clone(),
            arg.template_shape.clone(),
            comptime!(arg.template_spec.clone()),
            comptime!(arg.reduce_dim),
            comptime!(arg.owner_scope),
            comptime!(arg.operation),
        )
    }
}

impl<F: ReduceCarrierFamily> DestinationLaunch for ReduceDestination<F> {
    type Operand = ReduceDestinationOperand;

    fn arg<E: Numeric>(operand: Self::Operand) -> ReduceDestinationArgLaunch<E> {
        let axis_count = operand.template_shape.len();
        ReduceDestinationArgLaunch::new(
            operand.out,
            operand.out_strides.into_iter().collect(),
            operand.template_shape.into_iter().collect(),
            operand.template_strides.into_iter().collect(),
            axis_count,
            operand.template_spec,
            operand.reduce_dim,
            operand.scope,
            operand.operation,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reduce::ReduceOperation;
    use cubecl::prelude::TensorBinding;
    use cubecl::tile::launch::{Decline, Grid, OperandPort, OwnerContract, TileLaunchSpec};
    use cubecl::tile::space::ComputeScope;
    use cubecl::tile::{Dimension, Geometry, Launcher, Levels, Partitioning, Space};

    const M: Dimension = Dimension(0);
    const N: Dimension = Dimension(1);

    fn sample_spec(scope: ComputeScope, covered_axes: Vec<Dimension>) -> TileLaunchSpec {
        let client = cubecl::test_device().client();
        let space = Space::new(&[(M, 4), (N, 8)]);
        let partitioning =
            Partitioning::new(space.clone(), Levels::leaf(&[(M, 4), (N, 8)]).build());
        let launcher = Launcher::new(&client, partitioning, &space, Grid::FromLevels)
            .expect("sample launcher builds");
        let unbound = launcher
            .unbound(&Geometry::row_major(&[4, 8]))
            .dimensions(&[M, N])
            .build_spec()
            .expect("sample unbound spec builds");
        TileLaunchSpec {
            inputs: vec![None],
            output: Some(OperandPort {
                width_count: 1,
                element_count: 32,
                unbound,
            }),
            owner_contract: OwnerContract {
                scope,
                covered_axes,
                uniform_consume: true,
            },
        }
    }

    fn dummy_binding(shape: &[usize]) -> TensorBinding {
        let client = cubecl::test_device().client();
        let count: usize = shape.iter().product();
        let handle = client.empty(count.max(1) * size_of::<f32>());
        let geom = Geometry::row_major(shape);
        TensorBinding {
            handle: handle.binding(),
            shape: shape.into(),
            strides: geom.strides().into(),
            tiling: Default::default(),
        }
    }

    #[test]
    fn stateful_destination_declines_uncovered_axis() {
        let spec = sample_spec(ComputeScope::Cube, vec![M]);
        let err =
            ReduceDestinationOperand::bind(&spec, N, ReduceOperation::Sum, dummy_binding(&[4, 1]))
                .err()
                .expect("uncovered axis must decline");
        assert!(matches!(err, Decline::Unserved { .. }));
    }

    #[test]
    fn stateful_destination_declines_unsupported_scope_and_shape_mismatch() {
        let plane_group = sample_spec(ComputeScope::PlaneGroup { planes: 4 }, vec![N]);
        assert!(matches!(
            ReduceDestinationOperand::bind(
                &plane_group,
                N,
                ReduceOperation::Sum,
                dummy_binding(&[4, 1]),
            ),
            Err(Decline::Unserved { .. })
        ));

        let covered = sample_spec(ComputeScope::Cube, vec![N]);
        assert!(matches!(
            ReduceDestinationOperand::bind(
                &covered,
                N,
                ReduceOperation::Sum,
                dummy_binding(&[4, 2]),
            ),
            Err(Decline::Unserved { .. })
        ));

        assert!(
            ReduceDestinationOperand::bind(
                &covered,
                N,
                ReduceOperation::Sum,
                dummy_binding(&[4, 1]),
            )
            .is_ok()
        );
    }
}
