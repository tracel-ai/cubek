use cubecl::bytes::Bytes;
use cubecl::client::Client;
use cubecl::tile::Geometry;
use cubecl::tile::launch::Decline;
use cubecl::{
    ir::{ElemType, FloatKind},
    prelude::*,
    std::tensor::TensorHandle,
    zspace::{Shape, Strides},
};
use cubek_reduce::{
    Reduce, ReduceElements, ReduceError, ReduceKernel, ReduceOperation, ReduceOutputMode,
    ReduceStrategy, ReduceWorkspace,
};
use cubek_test_utils::{
    Distribution, HostData, HostDataType, HostDataVec, ScopeChecker, StridedLayout, TestInput,
    TestOutcome, Written, assert_equals_approx, supports_f16_arithmetic,
};

/// The unit kernel: a unit reduces each row.
pub const UNIT: ReduceStrategy = ReduceStrategy::Specific(ReduceKernel::Unit);
/// The plane kernel: a plane reduces each row, its lanes meeting by shuffles.
pub const PLANE: ReduceStrategy = ReduceStrategy::Specific(ReduceKernel::PlaneShuffle);
/// The cube kernel: a cube reduces each row, its planes meeting through shared memory.
pub const CUBE: ReduceStrategy = ReduceStrategy::Specific(ReduceKernel::CubeStaged);
/// The last-arrival hypercube: a row split across cubes, the last cube to arrive merging the parts.
pub const HYPERCUBE: ReduceStrategy = ReduceStrategy::Specific(ReduceKernel::HypercubeLastArrival);
/// The atomic hypercube: a row split across cubes, each adding atomically into a zeroed output.
pub const HYPERCUBE_ATOMIC: ReduceStrategy =
    ReduceStrategy::Specific(ReduceKernel::HypercubeAtomic);
/// The heuristic policy, which picks among the kernels by the problem and the device.
pub const RULE: ReduceStrategy = ReduceStrategy::Heuristic;

/// Allocates a caller-owned [`ReduceWorkspace`] sized by [`ReduceWorkspace::bytes_for`].
pub fn allocate_workspace(
    client: &Client,
    shape: &[usize],
    axis: usize,
    operation: ReduceOperation,
    elements: ReduceElements,
    output_mode: ReduceOutputMode,
) -> ReduceWorkspace {
    let bytes = ReduceWorkspace::bytes_for(client, shape, axis, operation, elements, output_mode);
    let at_least_one = |bytes: u64| (bytes as usize).max(size_of::<u32>());
    let counters = at_least_one(bytes.arrivals_bytes) / size_of::<u32>();
    ReduceWorkspace {
        partials: client.empty(at_least_one(bytes.partials_bytes)),
        partial_indices: client.empty(at_least_one(bytes.partial_indices_bytes)),
        arrivals: client.create(Bytes::from_elems(vec![0u32; counters])),
    }
}

/// Evaluates `operation` along `axis` of `input` on the host using
/// [`ReduceOperation::reference_cells`].
pub fn host_reference(input: &HostData, axis: usize, operation: ReduceOperation) -> HostData {
    let mut out_shape = input.shape.as_slice().to_vec();
    out_shape[axis] = operation.written_per_row();
    let out = Geometry::row_major(&out_shape);
    let mut rows_shape = out_shape.clone();
    rows_shape[axis] = 1;
    let mut data = vec![0.0; out_shape.iter().product()];
    let total_rows: usize = rows_shape.iter().product();
    let mut coord = vec![0usize; rows_shape.len()];
    for linear in 0..total_rows {
        let mut rest = linear;
        for d in (0..rows_shape.len()).rev() {
            coord[d] = rest % rows_shape[d];
            rest /= rows_shape[d];
        }
        let row: Vec<f32> = (0..input.shape[axis])
            .map(|i| {
                let mut read_coord = coord.clone();
                read_coord[axis] = i;
                input.get_f32(&read_coord)
            })
            .collect();
        let first: usize = coord.iter().zip(out.strides()).map(|(c, s)| c * s).sum();
        for (slot, cell) in operation.reference_cells(&row).into_iter().enumerate() {
            data[first + slot * out.strides()[axis]] = cell;
        }
    }
    HostData {
        data: HostDataVec::F32(data),
        strides: Strides::new(out.strides()),
        shape: Shape::from(out_shape),
    }
}

/// The input of a reduction, and the kernel that reduces it.
#[derive(Clone)]
pub struct TestCase {
    /// The input's extent along each axis, read by axis (Position Usage).
    pub shape: Shape,
    /// The input's stride along each axis, read by axis (Position Usage).
    pub stride: Strides,
    pub axis: usize,
    pub strategy: ReduceStrategy,
    pub input_dtype: ElemType,
    /// The input's values in row-major order (Arrival Usage), where they are not drawn.
    pub custom_input: Option<Vec<f32>>,
}

impl core::fmt::Debug for TestCase {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("TestCase")
            .field("shape", &self.shape)
            .field("stride", &self.stride)
            .field("axis", &self.axis)
            .field("strategy", &self.strategy)
            .field("input_dtype", &self.input_dtype)
            .finish()
    }
}

impl TestCase {
    pub fn new<E: Scalar>(
        shape: Shape,
        stride: Strides,
        axis: usize,
        strategy: ReduceStrategy,
    ) -> Self {
        let input_dtype = E::elem_type_native();
        Self {
            shape,
            stride,
            axis,
            strategy,
            input_dtype,
            custom_input: None,
        }
    }

    pub fn with_data(&self, data: Vec<f32>) -> Self {
        Self {
            custom_input: Some(data),
            ..self.clone()
        }
    }

    pub fn reduced_by(&self, op: Op) -> Reduction {
        Reduction {
            case: self.clone(),
            op,
        }
    }
}

/// Where a value lies: its coordinate along the reduced axis, the row it reduces into, and how
/// many values that row holds.
#[derive(Debug, Clone, Copy)]
pub struct ValuePlace {
    pub coordinate: usize,
    pub row: usize,
    pub row_value_count: usize,
}

pub fn values_by_place(shape: &Shape, axis: usize, value: impl Fn(ValuePlace) -> f32) -> Vec<f32> {
    let row_value_count = shape[axis];
    let inner = shape.iter().skip(axis + 1).product::<usize>();
    (0..shape.iter().product::<usize>())
        .map(|linear| {
            let outer = linear / (inner * row_value_count);
            value(ValuePlace {
                coordinate: (linear / inner) % row_value_count,
                row: outer * inner + linear % inner,
                row_value_count,
            })
        })
        .collect()
}

pub fn is_the_references(
    client: &Client,
    written: TensorHandle,
    host: HostDataType,
    input: &HostData,
    axis: usize,
    operation: ReduceOperation,
) {
    let written = HostData::from_tensor_handle(client, written, host);
    let reference = host_reference(input, axis, operation);
    assert_equals_approx(&written, &reference, 0.0)
        .as_test_outcome()
        .enforce();
}

pub fn ran(launched: Result<(), ReduceError>) -> bool {
    let declined = match launched {
        Ok(()) => return true,
        Err(ReduceError::Declined(why)) => why,
        Err(why) => panic!("{why}"),
    };
    TestOutcome::refused(&"the call", &declined).enforce();
    false
}

fn flag_probability(case: &TestCase) -> f32 {
    const SET_FLAG_COUNT: f32 = 1.5;
    let axis_len = case.shape[case.axis].max(1) as f32;
    (SET_FLAG_COUNT / axis_len).min(1.0)
}

fn input_of(case: &TestCase, distribution: Distribution) -> (TensorHandle, HostData) {
    let input = TestInput::builder(cubecl::test_device().client(), case.shape.clone())
        .dtype(case.input_dtype)
        .layout(StridedLayout::Explicit(
            case.stride.iter().copied().collect(),
        ));
    let input = match &case.custom_input {
        Some(data) => input.custom(data.clone()),
        None => input.random(1234, distribution),
    };
    input.generate_with_f32_host_data()
}

fn output_of(
    case: &TestCase,
    client: &Client,
    output_dtype: ElemType,
    output_shape: &Shape,
    operation: ReduceOperation,
) -> TensorHandle {
    let axis = case.axis;
    let is_parallel = case.stride[axis] == 1;
    let strides = match operation {
        ReduceOperation::ArgTopK { k } | ReduceOperation::TopK { k } if is_parallel => {
            parallel_multiple_output_strides(case.shape.as_slice(), &case.stride, axis, k)
        }
        _ => Strides::new(Geometry::row_major(output_shape.as_slice()).strides()),
    };
    let poison = match output_dtype {
        ElemType::Float(_) => f32::NAN,
        _ => 77_777.0,
    };
    TestInput::builder(client.clone(), output_shape.clone())
        .dtype(output_dtype)
        .layout(StridedLayout::Explicit(strides.iter().copied().collect()))
        .custom(vec![poison; output_shape.num_elements()])
        .generate_without_host_data()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    Sum,
    Mean,
    Prod,
    Min,
    Max,
    MaxAbs,
    Any,
    All,
    ArgMax,
    ArgMin,
    ArgTopK(usize),
    TopK(usize),
    TopKWithIndices(usize),
    MinWithIndices,
    MaxWithIndices,
}

impl Op {
    fn operation(self) -> ReduceOperation {
        match self {
            Op::Sum => ReduceOperation::Sum,
            Op::Mean => ReduceOperation::Mean,
            Op::Prod => ReduceOperation::Prod,
            Op::Min | Op::MinWithIndices => ReduceOperation::Min,
            Op::Max | Op::MaxWithIndices => ReduceOperation::Max,
            Op::MaxAbs => ReduceOperation::MaxAbs,
            Op::Any => ReduceOperation::Any,
            Op::All => ReduceOperation::All,
            Op::ArgMax => ReduceOperation::ArgMax,
            Op::ArgMin => ReduceOperation::ArgMin,
            Op::ArgTopK(k) => ReduceOperation::ArgTopK { k },
            Op::TopK(k) | Op::TopKWithIndices(k) => ReduceOperation::TopK { k },
        }
    }

    fn output_mode(self) -> ReduceOutputMode {
        match self {
            Op::TopKWithIndices(_) | Op::MinWithIndices | Op::MaxWithIndices => {
                ReduceOutputMode::WithIndices
            }
            _ => ReduceOutputMode::Single,
        }
    }

    fn output_dtypes(self, input: ElemType) -> impl Iterator<Item = ElemType> {
        let index = u32::elem_type_native();
        let first = match self {
            Op::Any | Op::All | Op::ArgMax | Op::ArgMin | Op::ArgTopK(_) => index,
            _ => input,
        };
        let extra = match self.output_mode() {
            ReduceOutputMode::Single => None,
            ReduceOutputMode::WithIndices => Some(index),
        };
        core::iter::once(first).chain(extra)
    }

    fn distribution_at_flag_probability(self, flag_probability: f32) -> Distribution {
        match self {
            Op::Any => Distribution::Bernoulli(flag_probability),
            Op::All => Distribution::Bernoulli(1.0 - flag_probability),
            Op::Prod => PRODUCT_FACTORS,
            _ => SIGNED_VALUES,
        }
    }

    fn references(self, input: &HostData, axis: usize) -> Vec<HostData> {
        let operation = self.operation();
        let picked = match self {
            Op::TopKWithIndices(k) => Some(ReduceOperation::ArgTopK { k }),
            Op::MinWithIndices => Some(ReduceOperation::ArgMin),
            Op::MaxWithIndices => Some(ReduceOperation::ArgMax),
            _ => None,
        };
        core::iter::once(operation)
            .chain(picked)
            .map(|operation| host_reference(input, axis, operation))
            .collect()
    }

    fn tolerance(self, output: ElemType) -> f32 {
        match self {
            Op::Sum | Op::Mean | Op::Prod => rounding_of(output),
            Op::Min
            | Op::Max
            | Op::MaxAbs
            | Op::TopK(_)
            | Op::TopKWithIndices(_)
            | Op::MinWithIndices
            | Op::MaxWithIndices
            | Op::Any
            | Op::All
            | Op::ArgMax
            | Op::ArgMin
            | Op::ArgTopK(_) => 0.,
        }
    }
}

const PRODUCT_FACTORS: Distribution = Distribution::Uniform(0.9, 1.1);
const SIGNED_VALUES: Distribution = Distribution::Uniform(-1., 1.);

fn rounding_of(output: ElemType) -> f32 {
    match output {
        ElemType::Float(FloatKind::F16) => 2e-3,
        _ => 1e-4,
    }
}

const NO_F16_ARITHMETIC: Decline = Decline::Unserved {
    why: "the device computes no f16",
};

#[derive(Debug, Clone)]
pub struct Reduction {
    pub case: TestCase,
    pub op: Op,
}

fn input_reduced(reduction: &Reduction) -> (TensorHandle, HostData) {
    let probability = flag_probability(&reduction.case);
    let distribution = reduction.op.distribution_at_flag_probability(probability);
    input_of(&reduction.case, distribution)
}

pub struct ReduceScopeChecker;

impl ScopeChecker for ReduceScopeChecker {
    type Case = Reduction;

    fn launch(&self, client: &Client, reduction: &Reduction) -> Result<Vec<Written>, Decline> {
        let case = &reduction.case;
        let runs =
            case.input_dtype != half::f16::elem_type_native() || supports_f16_arithmetic(client);
        if !runs {
            return Err(NO_F16_ARITHMETIC);
        }
        let (op, axis, operation) = (reduction.op, case.axis, reduction.op.operation());
        let (input, host) = input_reduced(reduction);
        let outputs: Vec<(ElemType, TensorHandle)> = op
            .output_dtypes(case.input_dtype)
            .zip(op.references(&host, axis))
            .map(|(dtype, reference)| {
                let output = output_of(case, client, dtype, &reference.shape, operation);
                (dtype, output)
            })
            .collect();
        let elements =
            ReduceElements::for_operation(operation, case.input_dtype, Some(outputs[0].0));
        let workspace = allocate_workspace(
            client,
            &case.shape,
            axis,
            operation,
            elements,
            op.output_mode(),
        );
        let reduce = Reduce::new(case.strategy).with_workspace(workspace);
        let launched = match op.output_mode() {
            ReduceOutputMode::WithIndices => reduce.execute_with_indices(
                client,
                input.binding(),
                outputs[0].1.clone().binding(),
                outputs[1].1.clone().binding(),
                axis,
                operation,
                elements,
                outputs[1].0,
            ),
            ReduceOutputMode::Single => reduce.execute(
                client,
                input.binding(),
                outputs[0].1.clone().binding(),
                axis,
                operation,
                elements,
            ),
        };
        match launched {
            Ok(()) => {}
            Err(ReduceError::Declined(decline)) => return Err(decline),
            Err(why) => panic!("{reduction:?}: {why}"),
        }
        let names = match op.output_mode() {
            ReduceOutputMode::WithIndices => ["values", "indices"].as_slice(),
            ReduceOutputMode::Single => ["output"].as_slice(),
        };
        Ok(names
            .iter()
            .zip(outputs)
            .map(|(&name, (_, tensor))| Written {
                name,
                tensor,
                host: HostDataType::F32,
            })
            .collect())
    }

    fn reference(&self, reduction: &Reduction) -> Vec<HostData> {
        let (op, case) = (reduction.op, &reduction.case);
        let (_, host) = input_reduced(reduction);
        op.references(&host, case.axis)
            .into_iter()
            .zip(op.output_dtypes(case.input_dtype))
            .map(|(reference, dtype)| cast_host_through_dtype(reference, dtype))
            .collect()
    }

    fn tolerance(&self, reduction: &Reduction) -> f32 {
        let case = &reduction.case;
        let written = reduction.op.output_dtypes(case.input_dtype).next();
        let output = written.expect("a reduction writes one output at least");
        reduction.op.tolerance(output)
    }

    fn tolerance_of(&self, reduction: &Reduction, name: &'static str) -> f32 {
        match name {
            "indices" => 0.,
            _ => self.tolerance(reduction),
        }
    }
}

fn parallel_multiple_output_strides(
    input_shape: &[usize],
    input_strides: &[usize],
    reduce_axis: usize,
    k: usize,
) -> Strides {
    let rank = input_shape.len();
    let size_r = input_shape[reduce_axis];

    let v = (0..rank)
        .filter(|&d| d != reduce_axis)
        .min_by_key(|&d| input_strides[d])
        .unwrap_or(0);
    let size_v = input_shape[v];

    let mut out = vec![0usize; rank];
    out[reduce_axis] = size_v;
    out[v] = 1;
    for d in (0..rank).filter(|&d| d != reduce_axis && d != v) {
        out[d] = input_strides[d] * k / size_r;
    }
    Strides::new(&out)
}

fn cast_host_through_dtype(host: HostData, dtype: ElemType) -> HostData {
    let data = match (host.data, dtype) {
        (HostDataVec::F32(values), ElemType::Float(FloatKind::F16)) => {
            HostDataVec::F32(values.into_iter().map(value_through_f16).collect())
        }
        (data, _) => data,
    };
    HostData { data, ..host }
}

fn value_through_f16(value: f32) -> f32 {
    half::f16::from_f32(value).to_f32()
}
