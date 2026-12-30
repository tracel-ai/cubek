//! The RMS norm of `input + residual` in every scope, plain and packed, against the host.

use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::server::Handle;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubecl::zspace::{Shape, Strides, shape};
use cubek_matmul::kernels::tensor::{PlainTensor, StoredTensor};
use cubek_rms_norm::kernels::{
    RMS_NORM_OUTPUT_UNREAD, RmsNormCall, RmsNormCandidate, RmsNormTensors,
};
use cubek_std::Hardware;
use cubek_std::layout::tile_order::nvfp4_row_scheme;
use cubek_std::matmul_dimensions::{K, M};
use cubek_test_utils::{
    HostData, HostDataType, HostDataVec, Nvfp4Out, ScopeChecker, TestInput, Written,
};

use crate::rms_norm::{BF16, EPSILON, F16, F32, RmsNorm, Rows, rounded};

const ODD_DIM: usize = 111;
const WIDE_DIM: usize = 5120;
const BLOCKED_DIM: usize = 192;
const TENSOR_SCALE: f32 = 1.0 / 256.0;
const PACKED_TOLERANCE: f32 = 0.3;

#[test]
fn plane_routine_normalizes_the_residual_sum() {
    let hw = hardware();
    ResidualRmsNorm.check(cases(RmsNormCandidate::list_plane(&hw), plain_shapes()));
}

#[test]
fn cube_routine_normalizes_the_residual_sum() {
    let hw = hardware();
    ResidualRmsNorm.check(cases(RmsNormCandidate::list_cube(&hw), plain_shapes()));
}

#[test]
fn cube_groups_routine_normalizes_the_residual_sum() {
    let hw = hardware();
    ResidualRmsNorm.check(cases(
        RmsNormCandidate::list_cube_groups(&hw),
        plain_shapes(),
    ));
}

#[test]
fn cube_routine_encodes_the_residual_sum_norm() {
    let hw = hardware();
    PackedResidualRmsNorm.check_some(cases(RmsNormCandidate::list_cube(&hw), packed_shapes()));
}

#[test]
fn cube_groups_routine_encodes_the_residual_sum_norm() {
    let hw = hardware();
    PackedResidualRmsNorm.check_some(cases(
        RmsNormCandidate::list_cube_groups(&hw),
        packed_shapes(),
    ));
}

#[test]
fn every_scope_normalizes_the_residual_sum_of_laid_out_tensors() {
    let hw = hardware();
    let scopes = [
        RmsNormCandidate::list_plane(&hw),
        RmsNormCandidate::list_cube(&hw),
        RmsNormCandidate::list_cube_groups(&hw),
    ];
    let cases = scopes
        .into_iter()
        .flat_map(|candidates| candidates.into_iter().take(1))
        .flat_map(|candidate| {
            Layout::EVERY.map(|layout| LaidOutCase {
                candidate: candidate.clone(),
                layout,
            })
        })
        .collect::<Vec<_>>();
    LaidOutResidualRmsNorm.check(cases);
}

fn hardware() -> Hardware {
    Hardware::from_client(&cubecl::test_device().client())
}

fn plain_shapes() -> [Rows; 3] {
    [
        Rows::new(3, ODD_DIM),
        Rows::new(2, WIDE_DIM),
        Rows::new(6, ODD_DIM).weight_a_row(),
    ]
}

fn packed_shapes() -> [Rows; 2] {
    [Rows::new(3, BLOCKED_DIM), Rows::new(2, WIDE_DIM)]
}

#[derive(Clone)]
struct ResidualCase {
    candidate: RmsNormCandidate,
    element: ElemType,
    rows: Rows,
    sum_written: bool,
}

impl ResidualCase {
    fn residual(&self) -> Vec<f32> {
        (0..self.rows.rows * self.rows.dim)
            .map(|i| ((i * 13) % 31) as f32 / 16.0 - 1.0)
            .collect()
    }

    /// The sum as the element holds it.
    fn sum(&self) -> Vec<f32> {
        let element = self.element;
        self.rows
            .input()
            .into_iter()
            .zip(self.residual())
            .map(|(x, r)| {
                let sum = rounded(x, element) + rounded(r, element);
                rounded(sum as f32, element) as f32
            })
            .collect()
    }

    fn call(&self, client: &Client) -> (RmsNormCall, PlainTensor) {
        let Rows { rows, dim, .. } = self.rows;
        let tensor = |values, shape: Shape| RmsNorm::tensor(client, values, shape, self.element);
        let call = RmsNormCall {
            client: client.clone(),
            input: tensor(self.rows.input(), shape![rows, dim]),
            weight: tensor(self.rows.weight(), shape![self.rows.weight().len()]),
            epsilon: EPSILON,
        };
        (call, tensor(self.residual(), shape![rows, dim]))
    }

    /// Dense, as the tensors take it: an allocator may pad the rows of an uneven width.
    fn sum_buffer(&self, client: &Client) -> Option<TensorHandle> {
        let Rows { rows, dim, .. } = self.rows;
        self.sum_written.then(|| {
            TestInput::builder(client.clone(), shape![rows, dim])
                .dtype(self.element)
                .custom(vec![0.0; rows * dim])
                .generate_without_host_data()
        })
    }

    fn written_sum(sum: Option<TensorHandle>) -> Option<Written> {
        sum.map(|tensor| Written {
            name: "sum",
            tensor,
            host: HostDataType::F32,
        })
    }

    fn expected_sum(&self) -> Option<HostData> {
        let shape = shape![self.rows.rows, self.rows.dim];
        self.sum_written
            .then(|| HostData::row_major(HostDataVec::F32(self.sum()), shape))
    }
}

impl core::fmt::Debug for ResidualCase {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{} {:?} at {:?}, sum written: {}",
            self.candidate.settings(),
            self.rows,
            self.element,
            self.sum_written
        )
    }
}

fn cases<const N: usize>(
    candidates: Vec<RmsNormCandidate>,
    shapes: [Rows; N],
) -> Vec<ResidualCase> {
    let mut cases = Vec::new();
    for candidate in candidates {
        for element in [F32, F16, BF16] {
            for rows in shapes {
                for sum_written in [false, true] {
                    cases.push(ResidualCase {
                        candidate: candidate.clone(),
                        element,
                        rows,
                        sum_written,
                    });
                }
            }
        }
    }
    cases
}

/// A refused sum buffer is a fault of the case, never a reason to skip it.
fn sum_taken<T>(case: &impl core::fmt::Debug, taken: Result<T, Decline>) -> Result<T, Decline> {
    assert_ne!(
        taken.as_ref().err(),
        Some(&RMS_NORM_OUTPUT_UNREAD),
        "{case:?}"
    );
    taken
}

struct ResidualRmsNorm;

impl ScopeChecker for ResidualRmsNorm {
    type Case = ResidualCase;

    fn launch(&self, client: &Client, case: &Self::Case) -> Result<Vec<Written>, Decline> {
        let (call, residual) = case.call(client);
        let sum = case.sum_buffer(client);
        let launched = case.candidate.launch_residual(&call, residual, sum.clone());
        let out = sum_taken(case, launched)?;
        let out = Written {
            name: "out",
            tensor: out,
            host: HostDataType::F32,
        };
        Ok([out]
            .into_iter()
            .chain(ResidualCase::written_sum(sum))
            .collect())
    }

    fn reference(&self, case: &Self::Case) -> Vec<HostData> {
        [case.rows.reference_of(case.sum(), case.element)]
            .into_iter()
            .chain(case.expected_sum())
            .collect()
    }

    fn tolerance(&self, case: &Self::Case) -> f32 {
        match case.element {
            F16 => 4e-3,
            BF16 => 1e-2,
            _ => 1e-5,
        }
    }

    fn tolerance_of(&self, case: &Self::Case, name: &'static str) -> f32 {
        match name {
            "sum" => 0.0,
            _ => self.tolerance(case),
        }
    }
}

struct PackedResidualRmsNorm;

impl ScopeChecker for PackedResidualRmsNorm {
    type Case = ResidualCase;

    fn launch(&self, client: &Client, case: &Self::Case) -> Result<Vec<Written>, Decline> {
        let Rows { rows, dim, .. } = case.rows;
        let (call, residual) = case.call(client);
        let out = Nvfp4Out::new(client, rows, dim, TENSOR_SCALE);
        let stored = StoredTensor::new(
            PlainTensor::from_handle(out.words.clone()),
            PlainTensor::from_handle(out.scales.clone()),
            Some(PlainTensor::from_handle(out.tensor_scale.clone())),
            nvfp4_row_scheme(),
            K,
            None,
            [(M, out.rows), (K, out.dim)],
        );
        let sum = case.sum_buffer(client);
        let hw = Hardware::from_client(client);
        let tensors = RmsNormTensors::encoded(client, &hw, call.input, call.weight, stored)?
            .with_residual(&hw, residual, sum.clone());
        let tensors = sum_taken(case, tensors)?;
        case.candidate
            .launch_staged_encoded(&tensors, call.epsilon)?;
        let decoded = TestInput::builder(client.clone(), shape![rows, dim])
            .dtype(F32)
            .custom(out.decoded(client))
            .generate_without_host_data();
        let decoded = Written {
            name: "decoded",
            tensor: decoded,
            host: HostDataType::F32,
        };
        Ok([decoded]
            .into_iter()
            .chain(ResidualCase::written_sum(sum))
            .collect())
    }

    fn reference(&self, case: &Self::Case) -> Vec<HostData> {
        [case.rows.reference_of(case.sum(), case.element)]
            .into_iter()
            .chain(case.expected_sum())
            .collect()
    }

    fn tolerance(&self, _case: &Self::Case) -> f32 {
        PACKED_TOLERANCE
    }

    fn tolerance_of(&self, case: &Self::Case, name: &'static str) -> f32 {
        match name {
            "sum" => 0.0,
            _ => self.tolerance(case),
        }
    }
}

/// Where a case's tensors lie.
#[derive(Debug, Clone, Copy)]
enum Layout {
    /// The residual stored a column after the other.
    ColumnMajorResidual,
    /// The residual and the sum each one element into its buffer.
    OneElementIn,
    /// Every tensor's rows in two batch entries.
    Batched,
}

impl Layout {
    const EVERY: [Self; 3] = [Self::ColumnMajorResidual, Self::OneElementIn, Self::Batched];
}

#[derive(Debug, Clone)]
struct LaidOutCase {
    candidate: RmsNormCandidate,
    layout: Layout,
}

impl LaidOutCase {
    const ROWS: usize = 6;

    /// The same values the dense cases hold.
    fn values(&self) -> ResidualCase {
        ResidualCase {
            candidate: self.candidate.clone(),
            element: F16,
            rows: Rows::new(Self::ROWS, ODD_DIM),
            sum_written: true,
        }
    }

    fn shape(&self) -> Shape {
        match self.layout {
            Layout::Batched => shape![2, Self::ROWS / 2, ODD_DIM],
            _ => shape![Self::ROWS, ODD_DIM],
        }
    }

    /// `values` in a buffer of their own, `lead` elements into it.
    fn stored(client: &Client, values: Vec<f32>, lead: usize) -> Handle {
        let data: Vec<f32> = core::iter::repeat_n(0.0, lead).chain(values).collect();
        let buffer = TestInput::builder(client.clone(), shape![data.len()])
            .dtype(F16)
            .custom(data)
            .generate_without_host_data();
        buffer.handle.offset_start((lead * F16.size()) as u64)
    }

    fn dense(&self, client: &Client, values: Vec<f32>, lead: usize) -> TensorHandle {
        TensorHandle::new_contiguous(self.shape(), Self::stored(client, values, lead), F16)
    }

    fn lead(&self) -> usize {
        match self.layout {
            Layout::OneElementIn => 1,
            _ => 0,
        }
    }

    fn column_major(&self, client: &Client, values: Vec<f32>) -> TensorHandle {
        let columns = (0..ODD_DIM)
            .flat_map(|d| (0..Self::ROWS).map(move |row| row * ODD_DIM + d))
            .map(|at| values[at])
            .collect();
        let strides = Strides::new(&[1, Self::ROWS]);
        let buffer = Self::stored(client, columns, 0);
        TensorHandle::new(buffer, self.shape(), strides, F16)
    }

    fn residual(&self, client: &Client, values: Vec<f32>) -> TensorHandle {
        match self.layout {
            Layout::ColumnMajorResidual => self.column_major(client, values),
            _ => self.dense(client, values, self.lead()),
        }
    }
}

struct LaidOutResidualRmsNorm;

impl ScopeChecker for LaidOutResidualRmsNorm {
    type Case = LaidOutCase;

    fn launch(&self, client: &Client, case: &Self::Case) -> Result<Vec<Written>, Decline> {
        let values = case.values();
        let call = RmsNormCall {
            client: client.clone(),
            input: PlainTensor::from_handle(case.dense(client, values.rows.input(), 0)),
            weight: RmsNorm::tensor(client, values.rows.weight(), shape![ODD_DIM], F16),
            epsilon: EPSILON,
        };
        let residual = PlainTensor::from_handle(case.residual(client, values.residual()));
        let sum = case.dense(client, vec![0.0; LaidOutCase::ROWS * ODD_DIM], case.lead());
        let launched = case
            .candidate
            .launch_residual(&call, residual, Some(sum.clone()));
        let out = Written {
            name: "out",
            tensor: sum_taken(case, launched)?,
            host: HostDataType::F32,
        };
        Ok([out]
            .into_iter()
            .chain(ResidualCase::written_sum(Some(sum)))
            .collect())
    }

    fn reference(&self, case: &Self::Case) -> Vec<HostData> {
        let values = case.values();
        let norm = values.rows.reference_of(values.sum(), F16).data;
        [norm, HostDataVec::F32(values.sum())]
            .map(|data| HostData::row_major(data, case.shape()))
            .into()
    }

    fn tolerance(&self, _case: &Self::Case) -> f32 {
        4e-3
    }

    fn tolerance_of(&self, case: &Self::Case, name: &'static str) -> f32 {
        match name {
            "sum" => 0.0,
            _ => self.tolerance(case),
        }
    }
}
