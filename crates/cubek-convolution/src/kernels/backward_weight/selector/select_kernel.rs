use crate::{
    backward_weight::args::{ConcreteArgs, ConcreteInputsFactory, ConcreteOutputFactory},
    components::{ConvSetupError, ConvolutionProblem, global::args::RuntimeArgs},
};
use cubecl::{client::Client, prelude::TensorBinding};
use cubek_matmul::{
    definition::MatmulElems,
    multi_level::{
        BatchMatmulRoutine, LaunchInfo,
        args::{InputArg, OutputArg},
    },
};
use cubek_std::InputBinding;

/// Launch the kernel of the launch info `select_kernel` returned.
///
/// Only works for concrete tensor inputs and output.
#[allow(clippy::result_large_err, clippy::too_many_arguments)]
pub fn launch_kernel_concrete<Args: ConcreteArgs<A>, A: BatchMatmulRoutine<RuntimeArgs>>(
    client: &Client,
    input: InputBinding,
    out_grad: InputBinding,
    weight_grad: TensorBinding,
    (problem, launch_info): (ConvolutionProblem, LaunchInfo<A::Blueprint>),
    dtypes: &MatmulElems,
) -> Result<(), ConvSetupError> {
    let (input, runtime_args) = <InputArg<Args> as ConcreteInputsFactory<A>>::create(
        input,
        out_grad,
        &launch_info.blueprint,
        &problem,
        dtypes,
    );
    let output = <OutputArg<Args> as ConcreteOutputFactory<A>>::create(
        weight_grad,
        &launch_info.blueprint,
        &problem,
    );

    cubek_matmul::multi_level::launch_kernel::<Args, A>(
        client,
        input,
        output,
        runtime_args,
        launch_info,
    )
    .map_err(ConvSetupError::Matmul)
}
