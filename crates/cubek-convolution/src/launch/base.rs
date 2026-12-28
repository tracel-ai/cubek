use cubecl::client::Client;
use cubek_matmul::definition::MatmulElems;
use cubek_std::Hardware;

use crate::{
    components::ConvSetupError,
    kernels::tiled::{ConvLauncher, ConvRoutineKind, ConvTensors},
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
    match strategy {
        Strategy::Tile(routine) => launch_tile(routine, client, inputs, args, dtypes),
        Strategy::Unit(strategy) => unit::launch(*strategy, client, inputs, args, dtypes),
    }
}

/// `inputs` launched by the tiled `routine`.
#[allow(
    clippy::result_large_err,
    reason = "the launch error carries the refusal; boxing it would change every launch fn's signature"
)]
fn launch_tile<const N_SPATIAL: usize>(
    routine: &ConvRoutineKind,
    client: &Client,
    inputs: ConvolutionInputs,
    args: ConvolutionArgs<N_SPATIAL>,
    dtypes: MatmulElems,
) -> Result<(), ConvSetupError> {
    let tensors = ConvTensors::of(client, inputs, &args.windows(), dtypes)?;
    let hw = Hardware::from_client(client);
    Ok(ConvLauncher::new(*routine).launch(&hw, tensors)?)
}
