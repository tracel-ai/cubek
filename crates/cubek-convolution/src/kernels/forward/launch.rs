use crate::{
    components::{
        ConvSetupError, ConvolutionOperation, ConvolutionProblem, Dimensionality,
        global::args::RuntimeArgs,
    },
    forward::args::ConcreteArgs,
    kernels::forward::selector::launch_kernel_concrete,
    launch::ConvolutionArgs,
    routines::{Routine, copy::Refusal},
};
use cubecl::{client::Client, prelude::*};
use cubek_matmul::{
    definition::{AccumulatorOperand, AvailableVectorSizes, MatmulElems},
    multi_level::{BatchMatmulRoutine, LaunchInfo},
    routine::BlueprintStrategy,
};
use cubek_std::{InputBinding, MatrixLayout};

/// Forward-convolution dispatch helper.
///
/// Called by `cubek_convolution::launch_ref` after the routine and
/// blueprint-strategy have been resolved. Not meant for direct external use.
#[allow(clippy::result_large_err, clippy::too_many_arguments)]
pub(crate) fn launch_internal<const N_SPATIAL: usize, Rt: Routine>(
    client: &Client,
    input: InputBinding,
    weight: InputBinding,
    bias: Option<InputBinding>,
    out: TensorBinding,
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
        input,
        weight,
        bias,
        out,
        (&stride, &padding, &dilation),
        dimensionality,
        blueprint_strategy,
        dtypes,
    )
}

#[allow(clippy::too_many_arguments)]
fn launch_with_routine<Rt: Routine>(
    client: &Client,
    input: InputBinding,
    weight: InputBinding,
    bias: Option<InputBinding>,
    out: TensorBinding,
    (stride, padding, dilation): (&[usize], &[usize], &[usize]),
    dimensionality: Dimensionality,
    blueprint_strategy: &BlueprintStrategy<Rt::MatmulRoutine>,
    dtypes: MatmulElems,
) -> Result<(), ConvSetupError>
where
    Rt::Args: ConcreteArgs<Rt::MatmulRoutine>,
{
    let rank = input.data().shape.len();
    let dim_c = rank - 1;

    let n = input.data().shape[0];
    let c = input.data().shape[dim_c];

    let out_c = weight.data().shape[0];

    let in_shape = &input.data().shape[1..dim_c];
    let kernel_shape = &weight.data().shape[1..dim_c];
    let out_shape = &out.shape[1..dim_c];

    let op = ConvolutionOperation::Forward;

    let problem_of = |input: &InputBinding, weight: &InputBinding| {
        let address_type = input
            .required_address_type()
            .max(weight.required_address_type())
            .max(
                bias.clone()
                    .map(|bias| bias.required_address_type())
                    .unwrap_or_default(),
            )
            .max(out.required_address_type(dtypes.acc_global.size()));

        ConvolutionProblem {
            m: n * out_shape.iter().product::<usize>(),
            n: out_c,
            k: c * kernel_shape.iter().product::<usize>(),
            lhs_strides: input.data().strides.clone(),
            rhs_strides: weight.data().strides.clone(),
            lhs_layout: MatrixLayout::RowMajor,
            rhs_layout: MatrixLayout::ColMajor,
            kernel_size: kernel_shape.iter().map(|it| *it as u32).collect(),
            stride: stride.iter().map(|it| *it as u32).collect(),
            padding: padding.iter().map(|it| *it as i32).collect(),
            dilation: dilation.iter().map(|it| *it as u32).collect(),

            batches: n,
            in_shape: in_shape.into(),
            out_shape: out_shape.into(),
            channels: c,
            out_channels: out_c,

            padded_channels: c,
            operation: op,

            dimensionality,
            global_dtypes: dtypes.as_global_elems(),
            address_type,
        }
    };

    Rt::refused_before_copy(
        [(&input, dtypes.lhs_global), (&weight, dtypes.rhs_global)],
        op,
        |[input, weight]| {
            let problem = problem_of(&input, &weight);
            select_kernel::<Rt>(
                client,
                [&input, &weight],
                bias.is_some(),
                &out,
                problem,
                blueprint_strategy,
                &dtypes,
            )
            .map(drop)
        },
    )
    .map_err(Refusal::into_error)?;

    let input_data = Rt::correct_layout(client, input.clone().into_data(), dtypes.lhs_global, op)?;
    let weight_data =
        Rt::correct_layout(client, weight.clone().into_data(), dtypes.rhs_global, op)?;

    let mut input = input.clone();
    let mut weight = weight.clone();

    *input.data_mut() = input_data;
    *weight.data_mut() = weight_data;

    let problem = problem_of(&input, &weight);

    launch_kernel::<Rt>(
        client,
        input,
        weight,
        bias,
        out,
        problem,
        blueprint_strategy,
        dtypes,
    )
}

#[allow(clippy::result_large_err, clippy::too_many_arguments)]
pub fn launch_kernel<Rt: Routine>(
    client: &Client,
    input: InputBinding,
    weight: InputBinding,
    bias: Option<InputBinding>,
    out: TensorBinding,
    problem: ConvolutionProblem,
    blueprint_strategy: &BlueprintStrategy<Rt::MatmulRoutine>,
    dtypes: MatmulElems,
) -> Result<(), ConvSetupError>
where
    Rt::Args: ConcreteArgs<Rt::MatmulRoutine>,
{
    let selected = select_kernel::<Rt>(
        client,
        [&input, &weight],
        bias.is_some(),
        &out,
        problem,
        blueprint_strategy,
        &dtypes,
    )
    .map_err(Refusal::into_error)?;

    launch_kernel_concrete::<Rt::Args, Rt::MatmulRoutine>(
        client, input, weight, bias, out, selected, &dtypes,
    )
}

/// The launch the routine prepares for the operands as they lie, nothing allocated or copied.
fn select_kernel<Rt: Routine>(
    client: &Client,
    [input, weight]: [&InputBinding; 2],
    has_bias: bool,
    out: &TensorBinding,
    problem: ConvolutionProblem,
    blueprint_strategy: &BlueprintStrategy<Rt::MatmulRoutine>,
    dtypes: &MatmulElems,
) -> Result<(ConvolutionProblem, LaunchInfo<Rt::Blueprint>), Refusal>
where
    Rt::Args: ConcreteArgs<Rt::MatmulRoutine>,
{
    // The bias is read into the accumulator through a stage of its own, which the
    // blueprint's shared-memory budget has to charge.
    let accumulator = match has_bias {
        true => AccumulatorOperand::Present,
        false => AccumulatorOperand::Absent,
    };

    // Shape/strides are treated as k-major, with the last dim always being the contiguous one.
    // So for the sake of selecting a vector size, the shape/strides are always row-major.
    let mut vector_sizes = Rt::filter_vector_sizes(AvailableVectorSizes::from_type_sizes(
        client,
        input.data_elem_size(),
        weight.data_elem_size(),
        dtypes.acc_global.size(),
    ))
    .filter_lhs_with_tensor(
        &input.data().strides,
        &input.data().shape,
        MatrixLayout::RowMajor,
    )
    .filter_rhs_with_tensor(
        &weight.data().strides,
        &weight.data().shape,
        MatrixLayout::RowMajor,
    )
    .filter_out_with_tensor(&out.strides, &out.shape)
    .pick_max()?;

    // The large vector size resulting from dequantizing ends up slower due to restrictions on
    // algorithms. Use this as a quick and dirty fix.
    vector_sizes.lhs = input.scale().map_or(vector_sizes.lhs, |_| 1);
    vector_sizes.rhs = weight.scale().map_or(vector_sizes.rhs, |_| 1);

    let packed = |operand: &InputBinding| match operand {
        InputBinding::Quantized { scheme, .. } => scheme.num_quants(),
        InputBinding::Normal(..) => 1,
    };
    let mut view_vector_sizes = vector_sizes;
    view_vector_sizes.lhs *= packed(input);
    view_vector_sizes.rhs *= packed(weight);

    let device_settings = <Rt::MatmulRoutine as BatchMatmulRoutine<RuntimeArgs>>::device_settings(
        client,
        view_vector_sizes,
    );
    let expand_info = <Rt::MatmulRoutine as BatchMatmulRoutine<RuntimeArgs>>::expand_blueprint(
        &problem.as_matmul_problem(accumulator),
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
        &problem.as_matmul_problem(accumulator),
        &device_settings,
        expand_info,
    )?;
    Ok((problem, launch_info))
}
