//! What every RMS norm microkernel computes alone: each row divided by its root mean square and
//! scaled by the weight, `out = x / sqrt(mean(x²) + ε) · γ`.

use crate::launch::rms_norm::{RmsNormLaunch, RmsNormSettings};
use crate::launch::{Lines, RowBatch};
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubecl::zspace::shape;
use cubek_std::Hardware;
use cubek_test_utils::{HostData, HostDataType, HostDataVec, ScopeChecker, TestInput, Written};

pub const F16: ElemType = ElemType::Float(FloatKind::F16);
pub const F32: ElemType = ElemType::Float(FloatKind::F32);

/// The `ε` every case adds to the mean of squares.
const EPSILON: f32 = 1e-5;

/// An RMS norm on the host: its rows and weight, eighths exact in `f16`, and what it writes.
struct HostRmsNorm {
    input: Vec<f32>,
    weight: Vec<f32>,
    batch: RowBatch,
}

impl HostRmsNorm {
    fn new(batch: RowBatch) -> Self {
        let RowBatch { rows, dim } = batch;
        Self {
            input: RowBatch::eighths(rows * dim),
            weight: (0..dim).map(|i| ((i * 11) % 17) as f32 / 8.0).collect(),
            batch,
        }
    }

    /// Every row normalized and scaled, `[1, rows, dim]`.
    fn out(&self) -> HostData {
        let RowBatch { rows, dim } = self.batch;
        let out = self
            .input
            .chunks(dim)
            .flat_map(|row| {
                // In `f64`: an `f32` sum of a long row's squares drifts past the tolerance.
                let mean = row.iter().map(|&x| f64::from(x * x)).sum::<f64>() / dim as f64;
                let factor = (1.0 / (mean + f64::from(EPSILON)).sqrt()) as f32;
                row.iter()
                    .zip(&self.weight)
                    .map(move |(x, w)| x * factor * w)
            })
            .collect();
        HostData::row_major(HostDataVec::F32(out), shape![1, rows, dim])
    }
}

/// The RMS norm microkernel `hw` picks for each case.
pub struct RmsNorm {
    pub hw: Hardware,
}

/// Rows of `element`, `dim` wide, normalized by the microkernel `settings` pick, planned at the
/// width `planned` says and its operands bound as `bound` says.
#[derive(Debug, Clone, Copy)]
pub struct RmsNormCase {
    pub element: ElemType,
    pub batch: RowBatch,
    pub settings: RmsNormSettings,
    pub planned: Lines,
    pub bound: Lines,
}

impl RmsNormCase {
    /// Every shape in `f16` and `f32` at each of `settings`: bound a value a line, as wide as the
    /// microkernel admits, and planned that wide but bound a value a line, which its Guarantee of
    /// every narrower width promises.
    pub fn every_shape(settings: impl IntoIterator<Item = RmsNormSettings>) -> Vec<Self> {
        let [one, widest] = Lines::EVERY.map(|lines| (lines, lines));
        let widths = [one, widest, (Lines::Widest, Lines::One)];
        settings
            .into_iter()
            .flat_map(|settings| {
                [F16, F32].into_iter().flat_map(move |element| {
                    widths.into_iter().flat_map(move |(planned, bound)| {
                        RowBatch::SHAPES.map(|batch| Self {
                            element,
                            batch,
                            settings,
                            planned,
                            bound,
                        })
                    })
                })
            })
            .collect()
    }
}

impl RmsNorm {
    /// # Errors
    ///
    /// Why the device runs no RMS norm microkernel at `case`.
    fn launch_at(&self, case: &RmsNormCase) -> Result<RmsNormLaunch, Decline> {
        RmsNormLaunch::new(
            &self.hw,
            case.element,
            case.batch,
            &case.settings,
            case.planned,
            case.bound,
        )
    }
}

impl ScopeChecker for RmsNorm {
    type Case = RmsNormCase;

    fn launch(&self, client: &Client, case: &Self::Case) -> Result<Vec<Written>, Decline> {
        let launch = self.launch_at(case)?;
        let host = HostRmsNorm::new(case.batch);
        let tensor = |values: Vec<f32>, shape| {
            TestInput::builder(client.clone(), shape)
                .dtype(case.element)
                .custom(values)
                .generate_without_host_data()
        };
        let input = tensor(host.input, shape![1, case.batch.rows, case.batch.dim]);
        let weight = tensor(host.weight, shape![case.batch.dim]);
        let out = tensor(
            vec![-7.0; case.batch.rows * case.batch.dim],
            shape![1, case.batch.rows, case.batch.dim],
        );
        launch.launch(
            client,
            input.binding().into_tensor_arg(),
            weight.binding().into_tensor_arg(),
            out.clone().binding().into_tensor_arg(),
            EPSILON,
        )?;
        Ok(vec![Written {
            name: "out",
            tensor: out,
            host: HostDataType::F32,
        }])
    }

    fn reference(&self, case: &Self::Case) -> Vec<HostData> {
        vec![HostRmsNorm::new(case.batch).out()]
    }

    /// The output's own rounding: `f16` keeps ten bits.
    fn tolerance(&self, case: &Self::Case) -> f32 {
        match case.element {
            F32 => 1e-4,
            _ => 4e-3,
        }
    }
}
