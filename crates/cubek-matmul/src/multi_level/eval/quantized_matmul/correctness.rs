use cubecl::{
    client::Client,
    ir::{ElemType, FloatKind},
    std::tensor::TensorHandle,
    zspace::Shape,
};
use cubek_quant::{dequantize, scheme::QuantScheme};
use cubek_test_utils::{
    ExecutionOutcome, HostData, HostDataType, HostMatmul, KernelResultError, Progress,
};

use crate::{definition::MatmulElems, launch::launch_ref, strategy::Strategy};

use super::{
    Layout, Mode, QuantSide, QuantizedMatmulProblem,
    benchmark::{
        Operand, QuantOperand, alloc_shape, float_operand, quantize_operand, to_binding,
        validate_spec,
    },
};

/// Correctness oracle for the `quantized_matmul` benchmark category.
pub struct QuantizedMatmulCorrectness;

fn build_operand(
    client: &Client,
    logical: &[usize],
    layout: Layout,
    seed: u64,
    quantize: Option<QuantScheme>,
) -> Operand {
    let f32_elem = ElemType::Float(FloatKind::F32);
    let alloc = alloc_shape(logical, layout);
    let float = float_operand(client, alloc, f32_elem, seed);
    match quantize {
        Some(scheme) => Operand::Quant(Box::new(quantize_operand(client, float, &scheme))),
        None => Operand::Float(float),
    }
}

fn dequantize_to_f32(client: &Client, q: &QuantOperand) -> Result<TensorHandle, String> {
    let f32_elem = ElemType::Float(FloatKind::F32);
    let out = TensorHandle::empty(client, q.shape.clone(), f32_elem);
    dequantize::launch_ref(
        client,
        q.data.clone().binding(),
        out.clone().binding(),
        &[q.scale.clone().binding()],
        &q.scheme,
        f32_elem,
    )
    .map_err(|e| format!("dequantize reference failed: {e:?}"))?;
    Ok(out)
}

fn transpose_last_two(handle: TensorHandle) -> TensorHandle {
    let rank = handle.shape().len();
    let mut shape = handle.shape().clone();
    let mut strides = handle.strides().clone();
    shape.swap(rank - 2, rank - 1);
    strides.swap(rank - 2, rank - 1);
    TensorHandle::new(handle.handle, shape, strides, handle.dtype)
}

fn dequantized_host(
    client: &Client,
    operand: &Operand,
    layout: Layout,
) -> Result<HostData, String> {
    let handle = match operand {
        Operand::Float(t) => t.clone(),
        Operand::Quant(q) => dequantize_to_f32(client, q)?,
    };
    let handle = match layout {
        Layout::ColMajor => transpose_last_two(handle),
        Layout::RowMajor => handle,
    };
    Ok(HostData::from_tensor_handle(
        client,
        handle,
        HostDataType::F32,
    ))
}

fn schemes_for(mode: Mode) -> (Option<QuantScheme>, Option<QuantScheme>) {
    match mode {
        Mode::Float => (None, None),
        Mode::Quant { scheme, side } => match side {
            QuantSide::LhsOnly => (Some(scheme), None),
            QuantSide::RhsOnly => (None, Some(scheme)),
            QuantSide::Both => (Some(scheme), Some(scheme)),
        },
    }
}

impl cubek_test_utils::Correctness for QuantizedMatmulCorrectness {
    type Problem = QuantizedMatmulProblem;
    type Strategy = Strategy;

    fn kernel_result(
        &self,
        strategy: &Strategy,
        problem: &QuantizedMatmulProblem,
        seeds: &[u64],
    ) -> Result<HostData, KernelResultError> {
        if seeds.len() < 2 {
            return Err(KernelResultError::NotRun(format!(
                "expected at least 2 seeds, got {}",
                seeds.len()
            )));
        }
        validate_spec(problem).map_err(KernelResultError::NotRun)?;
        let client = cubecl::test_device().client();
        let f32_elem = ElemType::Float(FloatKind::F32);
        let (lhs_scheme, rhs_scheme) = schemes_for(problem.mode);
        let lhs = build_operand(
            &client,
            &[problem.b, problem.m, problem.k],
            problem.lhs_layout,
            seeds[0],
            lhs_scheme,
        );
        let rhs = build_operand(
            &client,
            &[problem.b, problem.k, problem.n],
            problem.rhs_layout,
            seeds[1],
            rhs_scheme,
        );
        let out = TensorHandle::empty(
            &client,
            Shape::new([problem.b, problem.m, problem.n]),
            f32_elem,
        );
        let mut dtypes = MatmulElems::from_single_dtype(f32_elem);
        launch_ref(
            strategy,
            &client,
            to_binding(lhs, problem.lhs_layout),
            to_binding(rhs, problem.rhs_layout),
            out.clone().binding(),
            &mut dtypes,
        )?;
        ExecutionOutcome::of_outputs(&client, &[&out.handle]).into_kernel_result()?;
        Ok(HostData::from_tensor_handle(
            &client,
            out,
            HostDataType::F32,
        ))
    }

    fn reference_result(
        &self,
        problem: &QuantizedMatmulProblem,
        seeds: &[u64],
        progress: Option<&Progress>,
    ) -> Result<HostData, String> {
        if seeds.len() < 2 {
            return Err(format!("expected at least 2 seeds, got {}", seeds.len()));
        }
        validate_spec(problem)?;
        let client = cubecl::test_device().client();
        let f32_elem = ElemType::Float(FloatKind::F32);
        let (lhs_scheme, rhs_scheme) = schemes_for(problem.mode);
        let lhs = build_operand(
            &client,
            &[problem.b, problem.m, problem.k],
            problem.lhs_layout,
            seeds[0],
            lhs_scheme,
        );
        let rhs = build_operand(
            &client,
            &[problem.b, problem.k, problem.n],
            problem.rhs_layout,
            seeds[1],
            rhs_scheme,
        );
        let lhs_host = dequantized_host(&client, &lhs, problem.lhs_layout)?;
        let rhs_host = dequantized_host(&client, &rhs, problem.rhs_layout)?;
        Ok(HostMatmul::evaluate(
            &lhs_host, &rhs_host, f32_elem, progress,
        ))
    }
}
