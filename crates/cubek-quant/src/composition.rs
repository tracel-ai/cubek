//! Elementary [`ProblemComposition`] builders for quantization and dequantization stages.

use cubecl::ir::{ElemType, FloatKind, UIntKind};
use cubecl::quant::scheme::{QuantScheme, QuantStore, QuantValue};
use cubecl::tile::{Dimension, Space};
use cubek_compose::problem::{ElementaryProblem, MapOp, ProblemComposition, ProblemNode};
use cubek_std::layout::ColumnRoles;
use cubek_std::operand::{NodeId, OperandSpec, ProjectionKind, TensorId};

/// Builds a [`ProblemComposition`] describing pointwise quantization from `input_elem` into
/// `scheme` over a tensor of `shape`.
pub fn quantize_composition(
    shape: &[usize],
    input_elem: ElemType,
    scheme: QuantScheme,
) -> ProblemComposition {
    let (space, dims) = build_space(shape);
    let in_spec = OperandSpec {
        id: TensorId::new(0),
        scheme: native_float_scheme(input_elem),
        storage_elem: input_elem,
        dims: dims.clone(),
        codebook: None,
        projection: ProjectionKind::Direct,
        roles: ColumnRoles::Single,
        is_scalar: false,
    };
    let out_spec = OperandSpec {
        id: TensorId::new(1),
        scheme,
        storage_elem: storage_elem_of(&scheme),
        dims: dims.clone(),
        codebook: None,
        projection: ProjectionKind::Direct,
        roles: ColumnRoles::Single,
        is_scalar: false,
    };
    let dynamic_dims = dims.first().copied().into_iter().collect();
    ProblemComposition {
        space,
        operands: vec![in_spec, out_spec],
        nodes: vec![ProblemNode {
            id: NodeId::new(0),
            problem: ElementaryProblem::Map(MapOp::QuantizeTo {
                target_scheme: scheme,
            }),
            inputs: vec![TensorId::new(0)],
            outputs: vec![TensorId::new(1)],
            subspace_dims: dims,
        }],
        inputs: vec![TensorId::new(0)],
        outputs: vec![TensorId::new(1)],
        dynamic_dims,
    }
}

/// Builds a [`ProblemComposition`] describing pointwise dequantization from `scheme` into
/// `output_elem` over a tensor of `shape`.
pub fn dequantize_composition(
    shape: &[usize],
    output_elem: ElemType,
    scheme: QuantScheme,
) -> ProblemComposition {
    let (space, dims) = build_space(shape);
    let in_spec = OperandSpec {
        id: TensorId::new(0),
        scheme,
        storage_elem: storage_elem_of(&scheme),
        dims: dims.clone(),
        codebook: None,
        projection: ProjectionKind::Direct,
        roles: ColumnRoles::Single,
        is_scalar: false,
    };
    let out_spec = OperandSpec {
        id: TensorId::new(1),
        scheme: native_float_scheme(output_elem),
        storage_elem: output_elem,
        dims: dims.clone(),
        codebook: None,
        projection: ProjectionKind::Direct,
        roles: ColumnRoles::Single,
        is_scalar: false,
    };
    let dynamic_dims = dims.first().copied().into_iter().collect();
    ProblemComposition {
        space,
        operands: vec![in_spec, out_spec],
        nodes: vec![ProblemNode {
            id: NodeId::new(0),
            problem: ElementaryProblem::Map(MapOp::Cast),
            inputs: vec![TensorId::new(0)],
            outputs: vec![TensorId::new(1)],
            subspace_dims: dims,
        }],
        inputs: vec![TensorId::new(0)],
        outputs: vec![TensorId::new(1)],
        dynamic_dims,
    }
}

fn build_space(shape: &[usize]) -> (Space, Vec<Dimension>) {
    let mut pairs = Vec::with_capacity(shape.len());
    let mut dims = Vec::with_capacity(shape.len());
    for (index, &extent) in shape.iter().enumerate() {
        let dim = Dimension(u8::try_from(index).expect("tensor rank fits in u8"));
        pairs.push((dim, extent));
        dims.push(dim);
    }
    (Space::new(&pairs), dims)
}

fn storage_elem_of(scheme: &QuantScheme) -> ElemType {
    match scheme.store {
        QuantStore::Native => ElemType::from_quant_value(scheme.value),
        QuantStore::PackedU32(_) | QuantStore::PackedNative(_) => ElemType::UInt(UIntKind::U32),
    }
}

fn native_float_scheme(elem: ElemType) -> QuantScheme {
    let value = match elem {
        ElemType::Float(FloatKind::F16) => QuantValue::F16,
        ElemType::Float(FloatKind::BF16) => QuantValue::BF16,
        _ => QuantValue::F32,
    };
    QuantScheme::new(value, QuantStore::Native)
}

#[cfg(test)]
mod tests {
    use super::{dequantize_composition, quantize_composition};
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::prelude::LaunchError;
    use cubecl::quant::scheme::QuantScheme;
    use cubecl::std::tensor::TensorHandle;
    use cubek_compose::{ExecutionPlan, Pattern};
    use cubek_std::devices;

    const F32: ElemType = ElemType::Float(FloatKind::F32);

    #[test]
    fn quantize_and_dequantize_compositions_compile_as_pointwise() {
        let hw = devices::h100();
        let scheme = QuantScheme::nvfp4();

        let q_plan = ExecutionPlan::compile(&hw, quantize_composition(&[16, 64], F32, scheme), &[])
            .expect("quantize composition compiles");
        assert_eq!(q_plan.stages().len(), 1);
        assert_eq!(q_plan.stages()[0].problem.pattern, Pattern::Pointwise);

        let dq_plan =
            ExecutionPlan::compile(&hw, dequantize_composition(&[16, 64], F32, scheme), &[])
                .expect("dequantize composition compiles");
        assert_eq!(dq_plan.stages().len(), 1);
        assert_eq!(dq_plan.stages()[0].problem.pattern, Pattern::Pointwise);
    }

    #[test]
    fn packed_native_returns_launch_error_instead_of_panicking() {
        let client = cubecl::test_device().client();
        let scheme = QuantScheme::nvfp4();
        let input = TensorHandle::zeros(&client, vec![1, 16], F32);
        let output = TensorHandle::zeros(&client, vec![1, 2], F32);
        let scale = TensorHandle::zeros(&client, vec![1, 1], F32);
        let outer = TensorHandle::zeros(&client, vec![1], F32);
        let scales = [scale.clone().binding(), outer.clone().binding()];

        let q_err = crate::quantize::launch_ref(
            &client,
            input.clone().binding(),
            output.clone().binding(),
            &scales,
            &scales,
            &scheme,
            F32,
        )
        .expect_err("PackedNative quantize must return an error");
        assert!(matches!(q_err, LaunchError::Unknown { .. }));

        let dq_err = crate::dequantize::launch_ref(
            &client,
            output.binding(),
            input.binding(),
            &scales,
            &scheme,
            F32,
        )
        .expect_err("PackedNative dequantize must return an error");
        assert!(matches!(dq_err, LaunchError::Unknown { .. }));
    }
}
