//! Compositional 2-D NHWC interpolation over `cubek-compose` using [`InterpolateMicrokernelSet`].

mod microkernel;
mod problem;

pub use microkernel::InterpolateMicrokernelSet;
pub use problem::{C, IH, IW, InterpolateComposeProblem, InterpolateTransform, N, OH, OW};

use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::prelude::TensorBinding;
use cubecl::tile::launch::Decline;
use cubek_compose::{ComposedOp, GraphInputs, Strategy};
use cubek_std::Hardware;
use cubek_std::tensor::PlainTensor;

use crate::definition::InterpolateOptions;

/// Strategy selecting how interpolation runs through `cubek-compose`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InterpolateStrategy {
    #[default]
    Selected,
    Cube,
    CubeStaged,
}

/// Execute 2-D NHWC interpolation via `cubek-compose`.
///
/// # Errors
///
/// Returns [`Decline`] if composition planning or launch fails.
pub fn launch_interpolate(
    client: &Client,
    input: TensorBinding,
    output: TensorBinding,
    options: InterpolateOptions,
    dtype: ElemType,
) -> Result<(), Decline> {
    let problem = InterpolateComposeProblem {
        batch: input.shape[0],
        in_h: input.shape[1],
        in_w: input.shape[2],
        out_h: output.shape[1],
        out_w: output.shape[2],
        channels: input.shape[3],
        elem: dtype,
        options,
    };
    let hw = Hardware::from_client(client);
    let op =
        ComposedOp::<InterpolateTransform, InterpolateMicrokernelSet>::new(problem.composition())
            .map_err(|_| Decline::Unserved {
                why: "invalid interpolate composition",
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
