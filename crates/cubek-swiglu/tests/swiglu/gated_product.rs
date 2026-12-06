//! A product gated as each cube hands its box over ([`GatedProduct`]) against the product computed
//! on the host, then gated over the same pairs of runs.

use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::tile::launch::Decline;
use cubecl::zspace::shape;
use cubek_matmul::kernels::tensor::{PlainTensor, StoredTensor};
use cubek_matmul::kernels::{
    CubeStagedTmaStoredMatmulRoutine, CubeStagedTmaStoredMatmulRoutineSettings, MatmulRoutine,
};
use cubek_microkernel::matmul::MatmulOperands;
use cubek_std::Hardware;
use cubek_std::routine::Routine;
use cubek_swiglu::kernels::{GATED_HALF_UNREAD, GatedProduct};
use cubek_test_utils::{HostData, HostDataType, HostDataVec, ScopeChecker, TestInput, Written};
use half::f16;

use crate::swiglu::F16;

/// One product, `m × n × k` in `f16`, its columns gated in pairs of runs of `run`.
#[derive(Debug, Clone)]
struct GatedCase {
    settings: CubeStagedTmaStoredMatmulRoutineSettings,
    m: usize,
    n: usize,
    k: usize,
    run: usize,
}

impl GatedCase {
    /// Values in `[-1, 1)`, not periodic in any extent a case uses, offset by `seed`.
    fn values(count: usize, seed: usize) -> Vec<f32> {
        (0..count)
            .map(|i| {
                let i = i + seed * 7919;
                ((i.wrapping_mul(2654435761) + 40503) % 2048) as f32 / 1024.0 - 1.0
            })
            .collect()
    }

    /// `values` as `f16` holds them.
    fn rounded(values: &[f32]) -> Vec<f64> {
        values
            .iter()
            .map(|&value| f16::from_f32(value).to_f32() as f64)
            .collect()
    }

    fn uploaded(client: &Client, values: Vec<f32>, rows: usize, columns: usize) -> StoredTensor {
        let handle = TestInput::builder(client.clone(), shape![rows, columns])
            .dtype(F16)
            .custom(values)
            .generate_without_host_data();
        StoredTensor::plain(PlainTensor::of_handle(handle))
    }
}

/// The routine handing its boxes whole to the gate, on `hw`.
struct Gated {
    hw: Hardware,
}

impl ScopeChecker for Gated {
    type Case = GatedCase;

    fn launch(&self, client: &Client, case: &GatedCase) -> Result<Vec<Written>, Decline> {
        let lhs = GatedCase::uploaded(
            client,
            GatedCase::values(case.m * case.k, 1),
            case.m,
            case.k,
        );
        let rhs = GatedCase::uploaded(
            client,
            GatedCase::values(case.k * case.n, 2),
            case.k,
            case.n,
        );
        let half = TestInput::builder(client.clone(), shape![case.m, case.n / 2])
            .dtype(F16)
            .custom(vec![f32::NAN; case.m * case.n / 2])
            .generate_without_host_data();
        let product = CubeStagedTmaStoredMatmulRoutine.sink_launch_on(
            &self.hw,
            client,
            lhs,
            rhs,
            &case.settings,
            GatedProduct::sink(case.run),
        )?;
        GatedProduct::new(PlainTensor::of_handle(half.clone()), case.run)?.launch(product)?;
        Ok(vec![Written {
            name: "half",
            tensor: half,
            host: HostDataType::F32,
        }])
    }

    /// The product in `f64` over the inputs as `f16` holds them, rounded to `f16`, then each
    /// pair's `silu(gate) · up` in `f32`.
    fn reference(&self, case: &GatedCase) -> Vec<HostData> {
        let (m, n, k, run) = (case.m, case.n, case.k, case.run);
        let lhs = GatedCase::rounded(&GatedCase::values(m * k, 1));
        let rhs = GatedCase::rounded(&GatedCase::values(k * n, 2));
        let product = |row: usize, column: usize| {
            let sum: f64 = (0..k).map(|i| lhs[row * k + i] * rhs[i * n + column]).sum();
            f16::from_f64(sum).to_f32()
        };
        let mut out = Vec::with_capacity(m * n / 2);
        for row in 0..m {
            for column in 0..n / 2 {
                let gate_column = (column / run) * 2 * run + column % run;
                let (gate, up) = (product(row, gate_column), product(row, gate_column + run));
                out.push(f16::from_f32(gate / (1.0 + (-gate).exp()) * up).to_f32());
            }
        }
        vec![HostData::row_major(HostDataVec::F32(out), shape![m, n / 2])]
    }

    /// The product's sum taken in another order than the host's, rounded to `f16`.
    fn tolerance(&self, _case: &GatedCase) -> f32 {
        1e-2
    }
}

/// A product whose cubes hand their boxes whole, gated into half its width, equals the product
/// then a SwiGLU over the same pairs of runs: at every setting of the TMA-stored routine, beside no
/// filling plane and two, the run the widest every listed box holds whole pairs of, over rows no
/// box divides. A device with no bulk tensor copy lists no such setting, and skips.
#[test]
fn a_gated_product_equals_the_product_then_swiglu() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let float = MatmulOperands::all(None);
    let mut cases = Vec::new();
    if let Some(columns) = CubeStagedTmaStoredMatmulRoutine::whole_box_columns(&hw, &float) {
        let run = columns / 2;
        for settings in CubeStagedTmaStoredMatmulRoutine::settings(&hw) {
            for filling_planes in [0, 2] {
                for (m, n, k) in [(300, 512, 512), (1000, 256, 1024)] {
                    cases.push(GatedCase {
                        settings: CubeStagedTmaStoredMatmulRoutineSettings {
                            filling_planes,
                            ..settings
                        },
                        m,
                        n,
                        k,
                        run,
                    });
                }
            }
        }
    }
    Gated { hw }.check_some(cases);
}

/// A half that is not a dense float `[rows, columns]` matrix of whole runs declines.
#[test]
fn a_gated_product_declines_a_half_of_another_shape() {
    let client = cubecl::test_device().client();
    let zeros = |shape: Vec<usize>, element: ElemType| {
        PlainTensor::of_handle(cubecl::std::tensor::TensorHandle::zeros(
            &client, shape, element,
        ))
    };
    let u32 = ElemType::UInt(cubecl::ir::UIntKind::U32);

    assert!(GatedProduct::new(zeros(vec![4, 64], F16), 32).is_ok());
    for (half, run) in [
        (zeros(vec![4, 64], F16), 24),
        (zeros(vec![2, 4, 64], F16), 32),
        (zeros(vec![4, 64], u32), 32),
        (zeros(vec![4, 64], F16), 0),
    ] {
        assert_eq!(GatedProduct::new(half, run).err(), Some(GATED_HALF_UNREAD));
    }
}
