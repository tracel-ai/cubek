//! Compositional 2-D max pooling over `cubek-compose` using [`PoolMicrokernelSet`].

mod microkernel;
mod problem;

pub use microkernel::PoolMicrokernelSet;
pub use problem::{C, IH, IW, MaxPool2dProblem, MaxPool2dTransform, N, OH, OW};

use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::prelude::TensorBinding;
use cubecl::tile::launch::Decline;
use cubek_compose::{ComposedOp, GraphInputs, Strategy};
use cubek_std::Hardware;
use cubek_std::tensor::PlainTensor;

use crate::definition::MaxPoolOptions;

/// Execute 2-D NHWC max pooling via `cubek-compose`.
///
/// # Errors
///
/// Returns [`Decline`] if composition planning or launch fails.
pub fn launch_max_pool2d(
    client: &Client,
    input: TensorBinding,
    output: TensorBinding,
    options: &MaxPoolOptions<2>,
    dtype: ElemType,
) -> Result<(), Decline> {
    let problem = MaxPool2dProblem {
        batch: input.shape[0],
        in_h: input.shape[1],
        in_w: input.shape[2],
        out_h: output.shape[1],
        out_w: output.shape[2],
        channels: input.shape[3],
        elem: dtype,
        transform: MaxPool2dTransform::from(options),
    };
    let hw = Hardware::from_client(client);
    let op = ComposedOp::<MaxPool2dTransform, PoolMicrokernelSet>::new(problem.composition())
        .map_err(|_| Decline::Unserved {
            why: "invalid max_pool2d composition",
        })?;
    op.launch(
        client,
        &hw,
        &Strategy::Heuristic,
        &GraphInputs::new(
            vec![PlainTensor::new(input, dtype)],
            vec![PlainTensor::new(output, dtype)],
        ),
    )
}
