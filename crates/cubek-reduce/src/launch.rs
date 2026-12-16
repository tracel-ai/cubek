//! Thin execution facade ([`Reduce`]) delegating reductions to `cubek-compose`.

use cubecl::client::Client;
use cubecl::tile::launch::Decline;
use cubek_compose::{ComposedOp, GraphInputs, Strategy};
use cubek_std::Hardware;
use cubek_std::tensor::PlainTensor;

use crate::problem::{ReduceOp, ReduceProblem};

/// Declined when axis is out of range or input/output shapes are incompatible.
pub const REDUCE_SHAPE_MISMATCH: Decline = Decline::Unserved {
    why: "reduce requires valid axis and output shape matching input with the reduced axis removed or kept as 1",
};

/// Compositional reduction facade.
#[derive(Debug, Clone, Default)]
pub struct Reduce {
    strategy: Strategy,
}

impl Reduce {
    /// Create a [`Reduce`] facade using `strategy`.
    pub fn new(strategy: Strategy) -> Self {
        Self { strategy }
    }

    /// Execute reduction `op` along `axis` of `input`, writing into `output`.
    ///
    /// Accepts `output` either with the reduced dimension removed or kept with extent `1`
    /// (keepdim). For rank-1 full reductions, `output` has shape `[1]`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if `axis` or shapes are invalid or planning fails.
    pub fn execute(
        &self,
        client: &Client,
        input: PlainTensor,
        output: PlainTensor,
        axis: usize,
        op: ReduceOp,
    ) -> Result<(), Decline> {
        let in_shape = input.shape().clone();
        if in_shape.is_empty() || axis >= in_shape.len() {
            return Err(REDUCE_SHAPE_MISMATCH);
        }

        // Normalize rank-1 full reductions by prepending a synthetic leading batch dim of extent 1
        // so `output` cleanly binds as a 1-D `[1]` tensor over the shared Space.
        let (norm_shape, norm_axis, norm_in, norm_out) = if in_shape.len() == 1 {
            if output.shape().as_slice() != [1] {
                return Err(REDUCE_SHAPE_MISMATCH);
            }
            let mut in_binding = input.binding().clone();
            let stride0 = in_binding.strides[0];
            in_binding.shape.insert(0, 1);
            in_binding.strides.insert(0, stride0 * in_shape[0]);
            let norm_in = PlainTensor::new(in_binding, input.elem());
            (vec![1, in_shape[0]], 1usize, norm_in, output)
        } else {
            let squeezed_shape: Vec<usize> = in_shape
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != axis)
                .map(|(_, &ext)| ext)
                .collect();
            let mut keepdim_shape = in_shape.clone();
            keepdim_shape[axis] = 1;

            let out_shape = output.shape();
            let norm_out = if out_shape.as_slice() == squeezed_shape.as_slice() {
                output
            } else if out_shape.as_slice() == keepdim_shape.as_slice() {
                // Squeeze the extent-1 reduced axis out of output's metadata so its dimensions match
                // the composition's reduced output subspace.
                let mut out_binding = output.binding().clone();
                out_binding.shape.remove(axis);
                out_binding.strides.remove(axis);
                PlainTensor::new(out_binding, output.elem())
            } else {
                return Err(REDUCE_SHAPE_MISMATCH);
            };
            (in_shape.to_vec(), axis, input, norm_out)
        };

        let problem = ReduceProblem {
            shape: norm_shape,
            axis: norm_axis,
            op,
            in_elem: norm_in.elem(),
            out_elem: norm_out.elem(),
        };
        let hw = Hardware::from_client(client);
        let composed = ComposedOp::<()>::new(problem.composition()).map_err(|_| Decline::Unserved {
            why: "invalid reduction composition",
        })?;
        composed.launch(
            client,
            &hw,
            &self.strategy,
            &GraphInputs::new(vec![norm_in], vec![norm_out]),
        )
    }
}
