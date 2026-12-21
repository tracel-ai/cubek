use crate::{
    backward_data::args::ConcreteArgs,
    components::{
        ConvSetupError, ConvolutionOperation, ConvolutionProblem, Dimensionality,
        global::args::RuntimeArgs,
    },
    kernels::backward_data::selector::launch_kernel_concrete,
    launch::ConvolutionArgs,
    routines::{Routine, copy::Refusal},
};
use cubecl::{client::Client, prelude::*};
use cubek_matmul::{
    definition::{AccumulatorOperand, AvailableVectorSizes, MatmulElems, MatmulSetupError},
    multi_level::{BatchMatmulRoutine, LaunchInfo},
    routine::BlueprintStrategy,
};
use cubek_std::{InputBinding, MatrixLayout};

/// Backward-data dispatch helper.
///
/// Called by `cubek_convolution::launch_ref` after the routine and
/// blueprint-strategy have been resolved. Backward-data does not currently
/// support the TMA reading strategy: requesting it here returns a setup error.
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

    let op = ConvolutionOperation::BackwardData;

    let problem_of = |out_grad: &InputBinding, weights: &InputBinding| {
        let address_type = out_grad
            .required_address_type()
            .max(weights.required_address_type())
            .max(in_grad.required_address_type(dtypes.acc_global.size()));

        ConvolutionProblem {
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
            operation: op,

            dimensionality,
            global_dtypes: dtypes.as_global_elems(),
            address_type,
        }
    };

    Rt::refused_before_copy(
        [
            (&out_grad, dtypes.lhs_global),
            (&weights, dtypes.rhs_global),
        ],
        op,
        |[out_grad, weights]| {
            let problem = problem_of(&out_grad, &weights);
            select_kernel::<Rt>(
                client,
                [&out_grad, &weights],
                &in_grad,
                problem,
                blueprint_strategy,
                &dtypes,
            )
            .map(drop)
        },
    )
    .map_err(Refusal::into_error)?;

    let out_grad_data =
        Rt::correct_layout(client, out_grad.clone().into_data(), dtypes.lhs_global, op)?;
    let weights_data =
        Rt::correct_layout(client, weights.clone().into_data(), dtypes.rhs_global, op)?;

    let mut out_grad = out_grad.clone();
    let mut weights = weights.clone();

    *out_grad.data_mut() = out_grad_data;
    *weights.data_mut() = weights_data;

    let problem = problem_of(&out_grad, &weights);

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
    let selected = select_kernel::<Rt>(
        client,
        [&out_grad, &weights],
        &in_grad,
        problem,
        blueprint_strategy,
        &dtypes,
    )
    .map_err(Refusal::into_error)?;

    launch_kernel_concrete::<Rt::Args, Rt::MatmulRoutine>(
        client, out_grad, weights, in_grad, selected, &dtypes,
    )
}

/// The launch the routine prepares for the operands as they lie, nothing allocated or copied.
fn select_kernel<Rt: Routine>(
    client: &Client,
    [out_grad, weights]: [&InputBinding; 2],
    in_grad: &TensorBinding,
    problem: ConvolutionProblem,
    blueprint_strategy: &BlueprintStrategy<Rt::MatmulRoutine>,
    dtypes: &MatmulElems,
) -> Result<(ConvolutionProblem, LaunchInfo<Rt::Blueprint>), Refusal>
where
    Rt::Args: ConcreteArgs<Rt::MatmulRoutine>,
{
    // Shape/strides are treated as k-major, with the last dim always being the contiguous one.
    // So for the sake of selecting a vector size, the shape/strides are always row-major.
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

    let packed = |operand: &InputBinding| match operand {
        InputBinding::Quantized { scheme, .. } => scheme.num_quants(),
        InputBinding::Normal(..) => 1,
    };
    let mut view_vector_sizes = vector_sizes;
    view_vector_sizes.lhs *= packed(out_grad);
    view_vector_sizes.rhs *= packed(weights);

    let device_settings = <Rt::MatmulRoutine as BatchMatmulRoutine<RuntimeArgs>>::device_settings(
        client,
        view_vector_sizes,
    );
    let expand_info = <Rt::MatmulRoutine as BatchMatmulRoutine<RuntimeArgs>>::expand_blueprint(
        &problem.as_matmul_problem(AccumulatorOperand::Absent),
        &device_settings,
        blueprint_strategy,
    )?;

    let problem = <Rt::Args as ConcreteArgs<Rt::MatmulRoutine>>::adjust_problem(
        client,
        problem,
        &expand_info.blueprint,
        dtypes,
    );
    let launch_info = <Rt::MatmulRoutine as BatchMatmulRoutine<RuntimeArgs>>::prepare(
        &problem.as_matmul_problem(AccumulatorOperand::Absent),
        &device_settings,
        expand_info,
    )?;
    Ok((problem, launch_info))
}

/// Returned by the unified `launch_ref` when the requested routine is not
/// supported for backward-data. Currently only the TMA reading strategy is
/// rejected.
#[allow(dead_code)]
pub(crate) fn unsupported_tma_error() -> ConvSetupError {
    ConvSetupError::Matmul(MatmulSetupError::InvalidConfig(Box::new(
        "Data backprop doesn't yet work with current TMA tiling strategy",
    )))
}
