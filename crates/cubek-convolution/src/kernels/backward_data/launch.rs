use crate::{
    backward_data::args::{ConcreteArgs, ConcreteInputsFactory, ConcreteOutputFactory},
    components::{ConvSetupError, ConvolutionOperation, ConvolutionProblem, Dimensionality},
    launch::ConvolutionArgs,
    routines::Routine,
};
use cubecl::{client::Client, prelude::*};
use cubek_matmul::{
    definition::{AccumulatorOperand, AvailableVectorSizes, MatmulElems, MatmulVectorSizes},
    multi_level::{
        BatchMatmulRoutine,
        args::{InputArg, OutputArg},
    },
    routine::BlueprintStrategy,
};
use cubek_std::{InputBinding, MatrixLayout};

/// Backward-data dispatch helper.
///
/// Called by `cubek_convolution::launch_ref` after the routine and
/// blueprint-strategy have been resolved.
#[allow(clippy::result_large_err, clippy::too_many_arguments)]
pub(crate) fn launch_internal<const N_SPATIAL: usize, Rt: Routine>(
    client: &Client,
    out_grad: InputBinding,
    weights: InputBinding,
    in_grad: TensorBinding,
    args: ConvolutionArgs<N_SPATIAL>,
    blueprint_strategy: &BlueprintStrategy<Rt::MatmulRoutine>,
    dtypes: MatmulElems,
) -> Result<(), ConvSetupError>
where
    Rt::Args: ConcreteArgs<Rt::MatmulRoutine>,
{
    let ConvolutionArgs {
        stride,
        padding,
        dilation,
    } = args;

    let dimensionality = match N_SPATIAL {
        1 => Dimensionality::Dim1,
        2 => Dimensionality::Dim2,
        3 => Dimensionality::Dim3,
        other => unimplemented!("Unsupported dimensionality {other}"),
    };

    launch_with_routine::<Rt>(
        client,
        out_grad,
        weights,
        in_grad,
        (&stride, &padding, &dilation),
        dimensionality,
        blueprint_strategy,
        dtypes,
    )
}

#[allow(clippy::too_many_arguments)]
fn launch_with_routine<Rt: Routine>(
    client: &Client,
    out_grad: InputBinding,
    weights: InputBinding,
    in_grad: TensorBinding,
    (stride, padding, dilation): (&[usize], &[usize], &[usize]),
    dimensionality: Dimensionality,
    blueprint_strategy: &BlueprintStrategy<Rt::MatmulRoutine>,
    dtypes: MatmulElems,
) -> Result<(), ConvSetupError>
where
    Rt::Args: ConcreteArgs<Rt::MatmulRoutine>,
{
    let rank = in_grad.shape.len();
    let dim_c = rank - 1;

    let n = in_grad.shape[0];
    let c = in_grad.shape[dim_c];

    let out_c = out_grad.shape()[dim_c];

    let in_shape = &in_grad.shape[1..dim_c];
    let kernel_shape = &weights.shape()[1..dim_c];
    let out_shape = &out_grad.shape()[1..dim_c];

    let address_type = out_grad
        .required_address_type()
        .max(weights.required_address_type())
        .max(in_grad.required_address_type(dtypes.acc_global.size()));

    let problem = ConvolutionProblem {
        m: n * in_shape.iter().product::<usize>(),
        n: c,
        k: out_c * kernel_shape.iter().product::<usize>(),

        lhs_strides: out_grad.data().strides.clone(),
        rhs_strides: weights.data().strides.clone(),
        lhs_layout: MatrixLayout::RowMajor,
        rhs_layout: MatrixLayout::RowMajor,
        kernel_size: kernel_shape.iter().map(|it| *it as u32).collect(),
        stride: stride.iter().map(|it| *it as u32).collect(),
        padding: padding.iter().map(|it| *it as i32).collect(),
        dilation: dilation.iter().map(|it| *it as u32).collect(),

        batches: n,
        in_shape: in_shape.into(),
        out_shape: out_shape.into(),
        channels: c,
        out_channels: out_c,

        padded_channels: out_c,
        operation: ConvolutionOperation::BackwardData,

        dimensionality,
        global_dtypes: dtypes.as_global_elems(),
        address_type,
    };

    launch_kernel::<Rt>(
        client,
        out_grad,
        weights,
        in_grad,
        problem,
        blueprint_strategy,
        dtypes,
    )
}

#[allow(clippy::result_large_err, clippy::too_many_arguments)]
pub fn launch_kernel<Rt: Routine>(
    client: &Client,
    out_grad: InputBinding,
    weights: InputBinding,
    in_grad: TensorBinding,
    problem: ConvolutionProblem,
    blueprint_strategy: &BlueprintStrategy<Rt::MatmulRoutine>,
    dtypes: MatmulElems,
) -> Result<(), ConvSetupError>
where
    Rt::Args: ConcreteArgs<Rt::MatmulRoutine>,
{
    // The channel axis is the last dim of every operand, and the vectors run along it where its
    // stride is 1, so the sizes are picked as for row-major strides.
    let vector_sizes = Rt::filter_vector_sizes(AvailableVectorSizes::from_type_sizes(
        client,
        out_grad.data_elem_size(),
        weights.data_elem_size(),
        dtypes.acc_global.size(),
    ))
    .filter_lhs_with_tensor(
        &out_grad.data().strides,
        &out_grad.data().shape,
        MatrixLayout::RowMajor,
    )
    .filter_rhs_with_tensor(
        &weights.data().strides,
        &weights.data().shape,
        MatrixLayout::RowMajor,
    )
    .filter_out_with_tensor(&in_grad.strides, &in_grad.shape)
    .pick_max()?;

    launch_kernel_concrete::<Rt::Args, Rt::MatmulRoutine>(
        client,
        out_grad,
        weights,
        in_grad,
        problem,
        vector_sizes,
        blueprint_strategy,
        &dtypes,
    )
}

/// Plans the matmul of `problem`, then binds the tensors and launches it.
#[allow(clippy::result_large_err, clippy::too_many_arguments)]
fn launch_kernel_concrete<Args: ConcreteArgs<A>, A: BatchMatmulRoutine<()>>(
    client: &Client,
    out_grad: InputBinding,
    weights: InputBinding,
    in_grad: TensorBinding,
    problem: ConvolutionProblem,
    vector_sizes: MatmulVectorSizes,
    blueprint_strategy: &BlueprintStrategy<A>,
    dtypes: &MatmulElems,
) -> Result<(), ConvSetupError> {
    let mut view_vector_sizes = vector_sizes;

    if let InputBinding::Quantized { scheme, .. } = out_grad {
        view_vector_sizes.lhs *= scheme.num_quants();
    }
    if let InputBinding::Quantized { scheme, .. } = weights {
        view_vector_sizes.rhs *= scheme.num_quants();
    }

    let device_settings = A::device_settings(client, view_vector_sizes);
    let expand_info = A::expand_blueprint(
        &problem.as_matmul_problem(AccumulatorOperand::Absent),
        &device_settings,
        blueprint_strategy,
    )?;

    let problem = Args::adjust_problem(client, problem, dtypes);
    let launch_info = A::prepare(
        &problem.as_matmul_problem(AccumulatorOperand::Absent),
        &device_settings,
        expand_info,
    )?;

    let input = <InputArg<Args> as ConcreteInputsFactory<A>>::create(
        out_grad,
        weights,
        &launch_info.blueprint,
        &problem,
    );
    let output = <OutputArg<Args> as ConcreteOutputFactory<A>>::create(
        in_grad,
        &launch_info.blueprint,
        &problem,
    );

    let result =
        cubek_matmul::multi_level::launch_kernel::<Args, A>(client, input, output, (), launch_info);

    result.map_err(ConvSetupError::Matmul)
}
