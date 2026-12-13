//! What every SwiGLU microkernel computes alone: each fused row `[gate | up]` gated into
//! `silu(gate) ⊙ up`.

use crate::launch::swiglu::SwigluLaunch;
use crate::launch::{Lines, RowBatch};
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubecl::zspace::shape;
use cubek_microkernel::swiglu::cube::CubeSwigluMicrokernelSettings;
use cubek_std::Hardware;
use cubek_test_utils::{HostData, HostDataType, HostDataVec, ScopeChecker, TestInput, Written};

pub(crate) const F16: ElemType = ElemType::Float(FloatKind::F16);
pub(crate) const F32: ElemType = ElemType::Float(FloatKind::F32);

/// A SwiGLU on the host, the one reference every SwiGLU microkernel is checked against: its fused
/// rows `[rows, 2, dim]`, eighths between `-4` and `4`, exact in `f16`, and what it writes.
pub(crate) struct HostSwiglu {
    pub input: Vec<f32>,
    batch: RowBatch,
}

impl HostSwiglu {
    pub(crate) fn new(batch: RowBatch) -> Self {
        let RowBatch { rows, dim } = batch;
        let input = (0..rows * 2 * dim)
            .map(|i| ((i * 37) % 65) as f32 / 8.0 - 4.0)
            .collect();
        Self { input, batch }
    }

    /// `silu(gate) · up`, `[rows, dim]`.
    pub(crate) fn out(&self) -> HostData {
        let RowBatch { rows, dim } = self.batch;
        let out = (0..rows * dim)
            .map(|idx| {
                let (r, d) = (idx / dim, idx % dim);
                let gate = self.input[r * 2 * dim + d];
                let up = self.input[r * 2 * dim + dim + d];
                gate / (1.0 + (-gate).exp()) * up
            })
            .collect();
        HostData::row_major(HostDataVec::F32(out), shape![rows, dim])
    }
}

/// The SwiGLU microkernel `hw` picks for each case.
pub(crate) struct Swiglu {
    pub hw: Hardware,
}

/// Rows of `element`, each half `dim` wide, gated at the microkernel's `settings`, its operands
/// bound as `lines` says.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SwigluCase {
    pub element: ElemType,
    pub batch: RowBatch,
    pub settings: CubeSwigluMicrokernelSettings,
    pub lines: Lines,
}

impl Swiglu {
    /// # Errors
    ///
    /// Why the device runs no SwiGLU microkernel at `case`.
    fn launch_at(&self, case: &SwigluCase) -> Result<SwigluLaunch, Decline> {
        SwigluLaunch::new(
            &self.hw,
            case.element,
            case.batch,
            &case.settings,
            case.lines,
        )
    }
}

impl ScopeChecker for Swiglu {
    type Case = SwigluCase;

    fn launch(&self, client: &Client, case: &Self::Case) -> Result<Vec<Written>, Decline> {
        let launch = self.launch_at(case)?;
        let host = HostSwiglu::new(case.batch);
        let input = TestInput::builder(client.clone(), shape![case.batch.rows, 2, case.batch.dim])
            .dtype(case.element)
            .custom(host.input)
            .generate_without_host_data();
        let out = TestInput::builder(client.clone(), shape![case.batch.rows, case.batch.dim])
            .dtype(case.element)
            .custom(vec![-7.0; case.batch.rows * case.batch.dim])
            .generate_without_host_data();
        launch.launch(
            client,
            input.binding().into_tensor_arg(),
            out.clone().binding().into_tensor_arg(),
        )?;
        Ok(vec![Written {
            name: "out",
            tensor: out,
            host: HostDataType::F32,
        }])
    }

    fn reference(&self, case: &Self::Case) -> Vec<HostData> {
        vec![HostSwiglu::new(case.batch).out()]
    }

    /// The output's own rounding: `f16` keeps ten bits.
    fn tolerance(&self, case: &Self::Case) -> f32 {
        match case.element {
            F32 => 1e-5,
            _ => 2e-3,
        }
    }
}
