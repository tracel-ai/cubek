//! Prepared matmul launch handing its product to a caller-supplied sink ([`MatmulSinkLaunch`]).

use crate::kernels::{
    MATMUL_TENSORS_READ_FOR_OTHER_ROWS, MatmulBinding, MatmulBlueprint, MatmulRoutine,
    MatmulSinkOutput, MatmulTensors,
};
use core::marker::PhantomData;
use cubecl::tile::TileTensorLaunch;
use cubecl::tile::launch::{Decline, DestinationLaunch, SinkLaunch, Unbound};
use cubek_microkernel::matmul::MatmulMicrokernel;
use cubek_std::routine::Grid;

/// A product prepared for a sink the caller builds afterwards.
pub struct MatmulSinkLaunch<R: MatmulRoutine<M, SM>, M: MatmulMicrokernel, SM = ()> {
    tensors: MatmulTensors<MatmulSinkOutput>,
    blueprint: MatmulBlueprint<M, SM>,
    grid: Grid,
    binding: MatmulBinding<Unbound, TileTensorLaunch, TileTensorLaunch>,
    extras: R::Extras,
    _routine: PhantomData<R>,
}

impl<R: MatmulRoutine<M, SM>, M: MatmulMicrokernel, SM> MatmulSinkLaunch<R, M, SM> {
    /// `tensors`' product on routine `R`, launched as `blueprint` and `grid` state it, its
    /// operands bound now.
    ///
    /// # Assumptions
    ///
    /// - `blueprint` and `grid` were prepared by `R::prepare` for `tensors.problem()`.
    ///
    /// # Guarantees
    ///
    /// - Binds every operand and extra before returning so [`SinkLaunch::launch`] dispatches
    ///   without failing.
    ///
    /// # Errors
    ///
    /// [`MATMUL_TENSORS_READ_FOR_OTHER_ROWS`], and as [`MatmulTensors::bind`] and
    /// [`MatmulRoutine::bind_extras`].
    pub fn new(
        tensors: MatmulTensors<MatmulSinkOutput>,
        blueprint: MatmulBlueprint<M, SM>,
        grid: Grid,
    ) -> Result<Self, Decline> {
        if !tensors.is_read_for(R::ROWS_KIND) {
            return Err(MATMUL_TENSORS_READ_FOR_OTHER_ROWS);
        }
        let binding = tensors
            .bind(&blueprint, &grid)?
            .with_streaming_rhs(R::STREAMING_RHS);
        let extras = R::bind_extras(&tensors, &binding.launcher, &blueprint)?;
        Ok(Self {
            tensors,
            blueprint,
            grid,
            binding,
            extras,
            _routine: PhantomData,
        })
    }
}

impl<R, M, SM> core::fmt::Debug for MatmulSinkLaunch<R, M, SM>
where
    R: MatmulRoutine<M, SM>,
    M: MatmulMicrokernel + core::fmt::Debug,
    SM: core::fmt::Debug,
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("MatmulSinkLaunch")
            .field("tensors", &self.tensors)
            .field("blueprint", &self.blueprint)
            .field("grid", &self.grid)
            .finish_non_exhaustive()
    }
}

impl<R: MatmulRoutine<M, SM>, M: MatmulMicrokernel, SM> SinkLaunch for MatmulSinkLaunch<R, M, SM> {
    fn width(&self) -> usize {
        self.blueprint.widths.out
    }

    fn elements(&self) -> usize {
        element_count(&self.tensors)
    }

    fn launch<O: DestinationLaunch>(self, sink: impl FnOnce(Unbound) -> O::Operand) {
        let binding = self.binding.map_out(sink);
        R::dispatch::<O, _>(
            &self.tensors,
            binding,
            self.extras,
            self.blueprint,
            self.grid,
        );
    }
}

fn element_count(tensors: &MatmulTensors<MatmulSinkOutput>) -> usize {
    tensors.out().shape().iter().product()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::UnitRegistersMatmulRoutine;
    use crate::kernels::tensor::{PlainTensor, StoredTensor};
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::std::tensor::TensorHandle;
    use cubek_microkernel::matmul::MatmulRowsKind;
    use cubek_std::Hardware;
    use cubek_std::routine::Routine;
    use cubek_test_utils::client;

    fn zeros(shape: &[usize]) -> StoredTensor {
        let element = ElemType::Float(FloatKind::F32);
        StoredTensor::plain(PlainTensor::from_handle(TensorHandle::zeros(
            &client(),
            shape.to_vec(),
            element,
        )))
    }

    #[test]
    fn a_sink_read_for_other_rows_declines() {
        let (client, hw) = (client(), Hardware::from_client(&client()));
        let tiled = MatmulTensors::new(
            &client,
            zeros(&[4, 8]),
            zeros(&[8, 16]),
            MatmulRowsKind::Tiled,
        )
        .expect("dense float operands");
        let (blueprint, grid) =
            UnitRegistersMatmulRoutine::prepare_first_served(&hw, &tiled.problem())
                .expect("the unit routine serves a small product");
        let sink = MatmulTensors::sink(
            &client,
            zeros(&[4, 8]),
            zeros(&[8, 16]),
            MatmulRowsKind::Whole,
        )
        .expect("dense float operands");

        let declined =
            MatmulSinkLaunch::<UnitRegistersMatmulRoutine, _>::new(sink, blueprint, grid).err();

        assert_eq!(declined, Some(MATMUL_TENSORS_READ_FOR_OTHER_ROWS));
    }
}
