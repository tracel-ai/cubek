use cubecl::{
    benchmark::{Benchmark, ProfileDuration, TimingMethod},
    client::Client,
    future,
    ir::{ComplexKind, ElemType, FloatKind, UIntKind},
    quant::scheme::{
        BlockExtent, BlockScale, BlockSize, QuantScheme, QuantStore, QuantValue, ScaleDtype,
    },
    std::tensor::TensorHandle,
    tile::Dimension,
    zspace::Shape,
};
use cubecl_common::ue8m0;
use cubek_microkernel::matmul::MatmulRowsKind;
use cubek_std::{
    Hardware, InputBinding,
    layout::tile_order::nvfp4_row_scheme,
    matmul_dimensions::{K, M, N},
};
use cubek_test_utils::{Nvfp4Out, RunSamples, TestInput};

use crate::{
    Matmul, MatmulStrategy, MatmulTensors, MatmulWorkspace, PlainTensor, StoredTensor,
    definition::{MatmulElems, MatmulGlobalElems},
    launch::{ComplexMatmulOptions, launch_c32_ref},
};

use super::{TiledMatmulFormat, TiledMatmulSpec};

const MX_BLOCK: usize = 32;

/// Benchmarks tiled matmul for `spec` under `strategy`.
///
/// # Assumptions
///
/// `spec.m`, `spec.n`, and `spec.k` are positive. NVFP4 formats require `spec.k` to be a multiple
/// of 16, and MX / FP8 per-row formats require `spec.k` to be a multiple of 32.
///
/// # Panics
///
/// Panics if `num_samples == 0`.
pub fn bench(
    strategy: &MatmulStrategy,
    spec: &TiledMatmulSpec,
    num_samples: usize,
) -> Result<RunSamples, String> {
    validate_spec(spec)?;
    let bench = TiledMatmulBench {
        spec: *spec,
        strategy: strategy.clone(),
        client: cubecl::test_device().client(),
        samples: num_samples,
    };
    let durations = bench
        .run(cubek_test_utils::timing_method(TimingMethod::System))
        .map_err(|e| format!("benchmark failed: {e}"))?
        .durations;
    Ok(RunSamples::new(durations))
}

fn validate_spec(spec: &TiledMatmulSpec) -> Result<(), String> {
    if spec.m == 0 || spec.n == 0 || spec.k == 0 {
        return Err(format!(
            "tiled matmul dimensions must be positive, got {}x{}x{}",
            spec.m, spec.n, spec.k
        ));
    }
    let required_k = match spec.format {
        TiledMatmulFormat::Bf16 | TiledMatmulFormat::C32 => 1,
        TiledMatmulFormat::Nvfp4WeightOnly | TiledMatmulFormat::Nvfp4Both => Nvfp4Out::BLOCK,
        TiledMatmulFormat::Fp8PerRow
        | TiledMatmulFormat::Fp8UnitBlocksWeightOnly
        | TiledMatmulFormat::Fp8UnitBlocksBoth
        | TiledMatmulFormat::Mxfp4WeightOnly
        | TiledMatmulFormat::Mxfp4Both
        | TiledMatmulFormat::Mxfp8WeightOnly
        | TiledMatmulFormat::Mxfp8Both => MX_BLOCK,
    };
    if !spec.k.is_multiple_of(required_k) {
        return Err(format!(
            "k ({}) must be a multiple of {required_k} for {}",
            spec.k,
            spec.format.as_tag()
        ));
    }
    Ok(())
}

struct TiledMatmulBench {
    spec: TiledMatmulSpec,
    strategy: MatmulStrategy,
    client: Client,
    samples: usize,
}

#[derive(Clone)]
enum TiledInputs {
    Stored {
        lhs: Box<StoredTensor>,
        rhs: Box<StoredTensor>,
        out: TensorHandle,
        workspace: Option<MatmulWorkspace>,
    },
    Complex {
        lhs: TensorHandle,
        rhs: TensorHandle,
        out: TensorHandle,
    },
}

fn plain_uniform(client: &Client, shape: [usize; 2], elem: ElemType, seed: u64) -> StoredTensor {
    StoredTensor::plain(PlainTensor::from_handle(
        TestInput::builder(client.clone(), Shape::new(shape))
            .dtype(elem)
            .uniform(seed, -1.0, 1.0)
            .generate_without_host_data(),
    ))
}

fn nvfp4_matrix(client: &Client, rows: usize, k: usize, across: Dimension) -> StoredTensor {
    let encoded = Nvfp4Out::new(client, rows, k, 1.0 / 64.0);
    StoredTensor::new(
        PlainTensor::from_handle(encoded.words),
        PlainTensor::from_handle(encoded.scales),
        Some(PlainTensor::from_handle(encoded.tensor_scale)),
        nvfp4_row_scheme(),
        K,
        None,
        [(across, rows), (K, k)],
    )
}

fn mx_matrix(
    client: &Client,
    rows: usize,
    k: usize,
    across: Dimension,
    value: QuantValue,
) -> StoredTensor {
    let scheme = QuantScheme::default()
        .with_value(value)
        .with_levels([BlockScale::per_block([32], ScaleDtype::UE8M0)])
        .with_store(QuantStore::PackedU32(0));
    let u32_elem = ElemType::UInt(UIntKind::U32);
    let words = PlainTensor::from_handle(TensorHandle::zeros(
        client,
        Shape::new([rows, k / scheme.num_quants()]),
        u32_elem,
    ));
    let block = match scheme.levels().next().expect("block scale").size.extents[0] {
        BlockExtent::Values(v) => v.get() as usize,
        BlockExtent::WholeAxis => k,
    };
    let scales = PlainTensor::from_handle(TensorHandle::zeros(
        client,
        Shape::new([rows, k / block]),
        ElemType::from_scale_dtype(ScaleDtype::UE8M0),
    ));
    StoredTensor::new(
        words,
        scales,
        None,
        scheme,
        K,
        None,
        [(across, rows), (K, k)],
    )
}

/// An FP8 `[n, k]` weight of one scale a row, stated as blocks under scales all one.
fn fp8_unit_blocks_weight(client: &Client, n: usize, k: usize) -> StoredTensor {
    let scheme = QuantScheme::default()
        .with_value(QuantValue::E4M3)
        .with_levels([
            BlockScale::per_block([MX_BLOCK as u8], ScaleDtype::UE8M0),
            BlockScale::per_block(BlockSize::ROW, ScaleDtype::F32),
        ])
        .with_store(QuantStore::PackedU32(0));
    let words = TensorHandle::zeros(
        client,
        Shape::new([n, k / scheme.num_quants()]),
        ElemType::UInt(UIntKind::U32),
    );
    let blocks = k / MX_BLOCK;
    let block_scales = TensorHandle::new_contiguous(
        Shape::new([n, blocks]),
        client.create_from_slice(&vec![ue8m0::from_f32(1.0).to_bits(); n * blocks]),
        ElemType::from_scale_dtype(ScaleDtype::UE8M0),
    );
    StoredTensor::new(
        PlainTensor::from_handle(words),
        PlainTensor::from_handle(block_scales),
        Some(row_scales(client, n)),
        scheme,
        K,
        None,
        [(N, n), (K, k)],
    )
}

/// One `f32` scale for each of `rows` rows.
fn row_scales(client: &Client, rows: usize) -> PlainTensor {
    PlainTensor::from_handle(
        TestInput::builder(client.clone(), Shape::new([rows, 1]))
            .dtype(ElemType::Float(FloatKind::F32))
            .uniform(3, 0.5, 1.0)
            .generate_without_host_data(),
    )
}

fn fp8_per_row_matrix(client: &Client, rows: usize, k: usize) -> StoredTensor {
    let hw = Hardware::from_client(client);
    let values = PlainTensor::from_handle(TensorHandle::zeros(
        client,
        Shape::new([rows, k]),
        ElemType::Float(FloatKind::E4M3),
    ));
    StoredTensor::of_quantized(
        client,
        &hw,
        values.into_binding(),
        QuantScheme::fp8_per_row(),
        row_scales(client, rows),
        None,
        [M, K],
    )
    .expect("fp8 per-row matrix")
}

fn allocate_workspace(
    client: &Client,
    lhs: &StoredTensor,
    rhs: &StoredTensor,
    out: &TensorHandle,
) -> Option<MatmulWorkspace> {
    let hw = Hardware::from_client(client);
    let tensors = MatmulTensors::writing_into(
        client,
        lhs.clone(),
        rhs.clone(),
        PlainTensor::from_handle(out.clone()),
        MatmulRowsKind::Tiled,
    )
    .ok()?;
    let bytes = Matmul::workspace_bytes_for_problem(&hw, &tensors.problem())?;
    Some(MatmulWorkspace::allocate(client, bytes))
}

fn execute_complex(
    strategy: &MatmulStrategy,
    client: &Client,
    lhs: TensorHandle,
    rhs: TensorHandle,
    out: TensorHandle,
) -> Result<(), String> {
    let c32 = ElemType::Complex(ComplexKind::C32);
    let mut dtypes = MatmulElems::from_globals(&MatmulGlobalElems {
        lhs: c32,
        rhs: c32,
        out: c32,
    });
    launch_c32_ref(
        strategy,
        client,
        InputBinding::new(lhs.binding(), c32),
        InputBinding::new(rhs.binding(), c32),
        out.binding(),
        &mut dtypes,
        ComplexMatmulOptions::default(),
    )
    .map_err(|e| format!("{e}"))
}

fn execute_stored(
    strategy: &MatmulStrategy,
    client: &Client,
    lhs: StoredTensor,
    rhs: StoredTensor,
    out: TensorHandle,
    workspace: Option<MatmulWorkspace>,
) -> Result<(), String> {
    let mut matmul = Matmul::new(strategy.clone());
    if let Some(workspace) = workspace {
        matmul = matmul.with_workspace(workspace);
    }
    matmul
        .execute(client, lhs, rhs, PlainTensor::from_handle(out))
        .map_err(|e| format!("{e}"))
}

impl Benchmark for TiledMatmulBench {
    type Input = TiledInputs;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let s = self.spec;
        let bf16 = ElemType::Float(FloatKind::BF16);
        let c32 = ElemType::Complex(ComplexKind::C32);
        if s.format == TiledMatmulFormat::C32 {
            return TiledInputs::Complex {
                lhs: TensorHandle::zeros(&self.client, Shape::new([s.m, s.k]), c32),
                rhs: TensorHandle::zeros(&self.client, Shape::new([s.k, s.n]), c32),
                out: TensorHandle::zeros(&self.client, Shape::new([s.m, s.n]), c32),
            };
        }
        let (lhs, rhs) = match s.format {
            TiledMatmulFormat::Bf16 => (
                plain_uniform(&self.client, [s.m, s.k], bf16, 0),
                plain_uniform(&self.client, [s.k, s.n], bf16, 1),
            ),
            TiledMatmulFormat::Fp8PerRow => (
                fp8_per_row_matrix(&self.client, s.m, s.k),
                mx_matrix(&self.client, s.n, s.k, N, QuantValue::E4M3),
            ),
            TiledMatmulFormat::Fp8UnitBlocksWeightOnly => (
                plain_uniform(&self.client, [s.m, s.k], bf16, 0),
                fp8_unit_blocks_weight(&self.client, s.n, s.k),
            ),
            TiledMatmulFormat::Fp8UnitBlocksBoth => (
                fp8_per_row_matrix(&self.client, s.m, s.k),
                fp8_unit_blocks_weight(&self.client, s.n, s.k),
            ),
            TiledMatmulFormat::Nvfp4WeightOnly => (
                plain_uniform(&self.client, [s.m, s.k], bf16, 0),
                nvfp4_matrix(&self.client, s.n, s.k, N),
            ),
            TiledMatmulFormat::Nvfp4Both => (
                nvfp4_matrix(&self.client, s.m, s.k, M),
                nvfp4_matrix(&self.client, s.n, s.k, N),
            ),
            TiledMatmulFormat::Mxfp4WeightOnly => (
                plain_uniform(&self.client, [s.m, s.k], bf16, 0),
                mx_matrix(&self.client, s.n, s.k, N, QuantValue::E2M1),
            ),
            TiledMatmulFormat::Mxfp4Both => (
                mx_matrix(&self.client, s.m, s.k, M, QuantValue::E2M1),
                mx_matrix(&self.client, s.n, s.k, N, QuantValue::E2M1),
            ),
            TiledMatmulFormat::Mxfp8WeightOnly => (
                plain_uniform(&self.client, [s.m, s.k], bf16, 0),
                mx_matrix(&self.client, s.n, s.k, N, QuantValue::E4M3),
            ),
            TiledMatmulFormat::Mxfp8Both => (
                mx_matrix(&self.client, s.m, s.k, M, QuantValue::E4M3),
                mx_matrix(&self.client, s.n, s.k, N, QuantValue::E4M3),
            ),
            TiledMatmulFormat::C32 => unreachable!("handled above"),
        };
        let out = TensorHandle::zeros(&self.client, Shape::new([s.m, s.n]), bf16);
        let workspace = allocate_workspace(&self.client, &lhs, &rhs, &out);
        TiledInputs::Stored {
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
            out,
            workspace,
        }
    }

    fn execute(&self, input: Self::Input) -> Result<(), String> {
        match input {
            TiledInputs::Complex { lhs, rhs, out } => {
                execute_complex(&self.strategy, &self.client, lhs, rhs, out)
            }
            TiledInputs::Stored {
                lhs,
                rhs,
                out,
                workspace,
            } => execute_stored(&self.strategy, &self.client, *lhs, *rhs, out, workspace),
        }
    }

    fn num_samples(&self) -> usize {
        self.samples
    }

    fn name(&self) -> String {
        let s = self.spec;
        format!(
            "{}-tiled-matmul-{}-{}-{}x{}x{}",
            self.client.name(),
            self.strategy,
            s.format.as_tag(),
            s.m,
            s.n,
            s.k
        )
        .to_lowercase()
    }

    fn sync(&self) -> Result<(), String> {
        future::block_on(self.client.sync()).map_err(|err| format!("{err}"))
    }

    fn profile(&self, args: Self::Input) -> Result<ProfileDuration, String> {
        cubek_test_utils::profile_launch(&self.client, "tiled-matmul-bench", || self.execute(args))
    }
}
