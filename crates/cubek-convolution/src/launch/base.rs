use cubecl::client::Client;
use cubek_matmul::definition::MatmulElems;
use cubek_std::Hardware;

use crate::{
    components::ConvSetupError,
    kernels::tiled::ConvTensors,
    launch::{ConvolutionArgs, ConvolutionInputs, Strategy, unit},
};

/// Launches the pass `inputs` states, through `strategy`.
///
/// # Errors
///
/// A [`ConvSetupError`] when `strategy` does not serve the pass, its operands or the device.
#[allow(
    clippy::result_large_err,
    reason = "the launch error carries the refusal; boxing it would change every launch fn's signature"
)]
pub fn launch_ref<const N_SPATIAL: usize>(
    strategy: &Strategy,
    client: &Client,
    inputs: ConvolutionInputs,
    args: ConvolutionArgs<N_SPATIAL>,
    dtypes: MatmulElems,
) -> Result<(), ConvSetupError> {
    let hw = || Hardware::from_client(client);
    let tensors = |inputs| ConvTensors::of(client, inputs, &args.windows(), dtypes.clone());
    match strategy {
        Strategy::Tile(routine) => Ok(routine.launch_on(&hw(), tensors(inputs)?)?),
        Strategy::SplitTile(split) => Ok(split.launch_on(&hw(), tensors(inputs)?)?),
        Strategy::Unit(strategy) => unit::launch(*strategy, client, inputs, args, dtypes),
    }
}
