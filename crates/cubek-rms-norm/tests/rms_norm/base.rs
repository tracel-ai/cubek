//! Shared RMS-norm integration test cases and checker against `f64` host reference.

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::tile::launch::Decline;
use cubecl::zspace::{Shape, shape};
use cubek_matmul::kernels::tensor::PlainTensor;
use cubek_rms_norm::kernels::{RmsNormCall, RmsNormCandidate};
use cubek_test_utils::{HostData, HostDataType, HostDataVec, ScopeChecker, TestInput, Written};
use half::{bf16, f16};

pub const BF16: ElemType = ElemType::Float(FloatKind::BF16);
pub const F16: ElemType = ElemType::Float(FloatKind::F16);
pub const F32: ElemType = ElemType::Float(FloatKind::F32);

/// The `ε` every case adds to the mean of squares.
pub const EPSILON: f32 = 1e-6;

/// Which declines a candidate family may answer a case with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Declines {
    /// None: the family's floor, which must serve every case.
    Never,
    /// Unserved declines matching `expected_reason` when the device lacks committed plane width.
    Expected(&'static str),
}

/// `rows` rows of `dim`, scaled by one weight row, or by a weight row for each row.
#[derive(Debug, Clone, Copy)]
pub struct Rows {
    pub rows: usize,
    pub dim: usize,
    pub weight: WeightRows,
}

/// How many rows the weight holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightRows {
    One,
    EachRow,
}

impl Rows {
    pub const fn new(rows: usize, dim: usize) -> Self {
        Self {
            rows,
            dim,
            weight: WeightRows::One,
        }
    }

    pub const fn weight_a_row(self) -> Self {
        Self {
            weight: WeightRows::EachRow,
            ..self
        }
    }

    /// Every case a candidate is held to.
    pub fn awkward() -> [Self; 9] {
        [
            Self::new(1, 2560),
            Self::new(16, 128),
            Self::new(37, 1024),
            Self::new(300, 128),
            Self::new(3, 96),
            Self::new(2, 111),
            Self::new(1, 4100),
            Self::new(2, 8192),
            Self::new(6, 128).weight_a_row(),
        ]
    }

    pub fn input(&self) -> Vec<f32> {
        (0..self.rows * self.dim)
            .map(|i| Self::wobble(i, 1))
            .collect()
    }

    pub fn weight(&self) -> Vec<f32> {
        let rows = match self.weight {
            WeightRows::One => 1,
            WeightRows::EachRow => self.rows,
        };
        (0..rows * self.dim)
            .map(|i| Self::wobble(i, 2) / 2.0)
            .collect()
    }

    /// The norm of the input's rows scaled by the weight, both as `element` holds them, in `f64`.
    pub fn reference(&self, element: ElemType) -> HostData {
        self.reference_of(self.input(), element)
    }

    /// [`reference`](Self::reference) over `input` in place of this case's.
    pub fn reference_of(&self, input: Vec<f32>, element: ElemType) -> HostData {
        let weight = self.weight();
        let rounded = |value: f32| rounded(value, element);
        let mut out = Vec::with_capacity(input.len());
        for row in 0..self.rows {
            let values: Vec<f64> = input[row * self.dim..(row + 1) * self.dim]
                .iter()
                .map(|&x| rounded(x))
                .collect();
            let mean = values.iter().map(|x| x * x).sum::<f64>() / self.dim as f64;
            let scale = 1.0 / (mean + EPSILON as f64).sqrt();
            let weight_row = match self.weight {
                WeightRows::One => 0,
                WeightRows::EachRow => row,
            };
            for (d, x) in values.iter().enumerate() {
                out.push((x * scale * rounded(weight[weight_row * self.dim + d])) as f32);
            }
        }
        HostData::row_major(HostDataVec::F32(out), shape![self.rows, self.dim])
    }

    fn wobble(i: usize, salt: usize) -> f32 {
        ((i.wrapping_mul(2654435761) + salt * 40503) % 2048) as f32 / 512.0 - 2.0
    }
}

/// `value` as `element` holds it.
pub fn rounded(value: f32, element: ElemType) -> f64 {
    match element {
        F16 => f16::from_f32(value).to_f32() as f64,
        BF16 => bf16::from_f32(value).to_f32() as f64,
        _ => value as f64,
    }
}

/// One RMS-norm candidate, on one case, in one element.
#[derive(Clone)]
pub struct RmsNormCase {
    candidate: RmsNormCandidate,
    element: ElemType,
    rows: Rows,
}

impl core::fmt::Debug for RmsNormCase {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{} {:?} at {:?}",
            self.candidate.settings(),
            self.rows,
            self.element
        )
    }
}

/// An RMS-norm checker verifying candidates against the reference.
pub struct RmsNorm {
    declines: Declines,
}

impl RmsNorm {
    pub fn new(declines: Declines) -> Self {
        Self { declines }
    }

    /// Expands `candidates` across `f32` and `f16` and every awkward row shape.
    pub fn cases(candidates: Vec<RmsNormCandidate>) -> Vec<RmsNormCase> {
        candidates
            .into_iter()
            .flat_map(|candidate| {
                [F32, F16].into_iter().flat_map(move |element| {
                    let candidate = candidate.clone();
                    Rows::awkward().map(move |rows| RmsNormCase {
                        candidate: candidate.clone(),
                        element,
                        rows,
                    })
                })
            })
            .collect()
    }

    /// `values` uploaded as `element`, row-major in `shape`.
    pub fn tensor(
        client: &Client,
        values: Vec<f32>,
        shape: Shape,
        element: ElemType,
    ) -> PlainTensor {
        let handle = TestInput::builder(client.clone(), shape)
            .dtype(element)
            .custom(values)
            .generate_without_host_data();
        PlainTensor::from_handle(handle)
    }
}

impl ScopeChecker for RmsNorm {
    type Case = RmsNormCase;

    fn launch(&self, client: &Client, case: &Self::Case) -> Result<Vec<Written>, Decline> {
        let rows = case.rows;
        let call = RmsNormCall {
            client: client.clone(),
            input: Self::tensor(
                client,
                rows.input(),
                shape![rows.rows, rows.dim],
                case.element,
            ),
            weight: Self::tensor(
                client,
                rows.weight(),
                shape![rows.weight().len()],
                case.element,
            ),
            epsilon: EPSILON,
        };
        let out = match (case.candidate.launch(&call), self.declines) {
            (Ok(out), _) => out,
            (Err(why), Declines::Expected(expected))
                if why == (Decline::Unserved { why: expected }) =>
            {
                return Err(why);
            }
            (Err(why), _) => panic!("{case:?} refused: {why:?}"),
        };
        Ok(vec![Written {
            name: "out",
            tensor: out,
            host: HostDataType::F32,
        }])
    }

    fn reference(&self, case: &Self::Case) -> Vec<HostData> {
        vec![case.rows.reference(case.element)]
    }

    fn tolerance(&self, case: &Self::Case) -> f32 {
        match case.element {
            F16 => 4e-3,
            _ => 1e-5,
        }
    }
}
