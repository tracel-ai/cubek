use cubecl::{
    benchmark::{Benchmark, ProfileDuration, TimingMethod},
    client::Client,
    future,
    ir::{ComplexKind, ElemType, FloatKind, UIntKind},
    quant::scheme::{BlockExtent, BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype},
    std::tensor::TensorHandle,
    tile::Dimension,
    zspace::Shape,
};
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

pub fn bench(
    strategy: &MatmulStrategy,
    spec: &TiledMatmulSpec,
    num_samples: usize,
) -> Result<RunSamples, String> {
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

struct TiledMatmulBench {
    spec: TiledMatmulSpec,
    strategy: MatmulStrategy,
    client: Client,
    samples: usize,
}

#[derive(Clone)]
enum TiledInputs {
    Stored {
        lhs: StoredTensor,
        rhs: StoredTensor,
        out: TensorHandle,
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

fn fp8_per_row_matrix(client: &Client, rows: usize, k: usize) -> StoredTensor {
    let hw = Hardware::from_client(client);
    let values = PlainTensor::from_handle(TensorHandle::zeros(
        client,
        Shape::new([rows, k]),
        ElemType::Float(FloatKind::E4M3),
    ));
    let scales = PlainTensor::from_handle(
        TestInput::builder(client.clone(), Shape::new([rows, 1]))
            .dtype(ElemType::Float(FloatKind::F32))
            .uniform(3, 0.5, 1.0)
            .generate_without_host_data(),
    );
    StoredTensor::of_quantized(
        client,
        &hw,
        values.into_binding(),
        QuantScheme::fp8_per_row(),
        scales,
        None,
        [M, K],
    )
    .expect("fp8 per-row matrix")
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
        TiledInputs::Stored { lhs, rhs, out }
    }

    fn execute(&self, input: Self::Input) -> Result<(), String> {
        match input {
            TiledInputs::Complex { lhs, rhs, out } => {
                let c32 = ElemType::Complex(ComplexKind::C32);
                let mut dtypes = MatmulElems::from_globals(&MatmulGlobalElems {
                    lhs: c32,
                    rhs: c32,
                    out: c32,
                });
                launch_c32_ref(
                    &self.strategy,
                    &self.client,
                    InputBinding::new(lhs.binding(), c32),
                    InputBinding::new(rhs.binding(), c32),
                    out.binding(),
                    &mut dtypes,
                    ComplexMatmulOptions::default(),
                )
                .map_err(|e| format!("{e}"))
            }
            TiledInputs::Stored { lhs, rhs, out } => {
                let hw = Hardware::from_client(&self.client);
                let mut matmul = Matmul::new(self.strategy.clone());
                if let Ok(tensors) = MatmulTensors::writing_into(
                    &self.client,
                    lhs.clone(),
                    rhs.clone(),
                    PlainTensor::from_handle(out.clone()),
                    MatmulRowsKind::Tiled,
                ) && let Some(bytes) =
                    Matmul::workspace_bytes_for_problem(&hw, &tensors.problem())
                {
                    matmul = matmul.with_workspace(MatmulWorkspace::allocate(&self.client, bytes));
                }
                matmul
                    .execute(&self.client, lhs, rhs, PlainTensor::from_handle(out))
                    .map_err(|e| format!("{e}"))
            }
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
            s.format.tag(),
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
