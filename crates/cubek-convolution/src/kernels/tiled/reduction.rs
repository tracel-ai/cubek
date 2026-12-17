use cubecl::ir::ElemType;
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubecl::zspace::{Shape, Strides};
use cubek_reduce::{ReduceCandidate, ReduceElements, ReduceKey, ReduceOperation, ReduceTensors};
use cubek_std::Hardware;
use cubek_std::routine::ROUTINE_LISTS_NO_SETTING;

use super::ConvDecline;

/// The sum of a split contraction's partials into its output, prepared before anything launches.
pub struct ConvReduction {
    tensors: ReduceTensors,
    /// The first listed setting that prepares the sum, a unit's where it serves.
    candidate: ReduceCandidate,
}

impl ConvReduction {
    /// Dense `f32` partials for `piece_count` pieces of `out`, and their sum into it in `element`. The
    /// partials are returned for the contraction to write.
    ///
    /// # Errors
    ///
    /// [`ConvDecline::PermutedTiled`], where `out` is tiled, or why the device cannot sum them.
    pub fn new(
        client: &Client,
        mut out: TensorBinding,
        piece_count: usize,
        element: ElemType,
    ) -> Result<(TensorBinding, Self), Decline> {
        if out.tiling.is_tiled() {
            return Err(ConvDecline::PermutedTiled.into());
        }
        let sum = f32::elem_type_native();
        let shape: Vec<usize> = [piece_count]
            .into_iter()
            .chain(out.shape.to_vec())
            .collect();
        let partials = TensorHandle::empty(client, shape, sum).binding();
        let shape: Vec<usize> = [1].into_iter().chain(out.shape.to_vec()).collect();
        let first = out.strides.first().copied().unwrap_or(1) * out.shape[0];
        let strides: Vec<usize> = [first].into_iter().chain(out.strides.to_vec()).collect();
        out.shape = Shape::from(shape);
        out.strides = Strides::new(&strides);
        let elements = ReduceElements {
            input: sum,
            accumulator: sum,
            out: element,
        };
        let tensors = ReduceTensors::new(
            client,
            partials.clone(),
            out,
            0,
            ReduceOperation::Sum,
            elements,
        )
        .expect("the output is the partials' shape with one piece");
        let key = ReduceKey::from(&tensors);
        let candidate = ReduceCandidate::list(&Hardware::from_client(client))
            .into_iter()
            .find(|candidate| candidate.prepared(&key).is_some())
            .ok_or(ROUTINE_LISTS_NO_SETTING)?;
        let reduction = Self { tensors, candidate };
        Ok((partials, reduction))
    }

    /// The partials summed, once the contraction that writes them has launched.
    ///
    /// # Errors
    ///
    /// Why the sum cannot launch after all.
    pub fn launch(self) -> Result<(), Decline> {
        self.candidate.launch(&self.tensors)
    }
}

impl core::fmt::Debug for ConvReduction {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ConvReduction").finish_non_exhaustive()
    }
}
