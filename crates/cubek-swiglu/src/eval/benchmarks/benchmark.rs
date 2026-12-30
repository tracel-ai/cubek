use cubecl::{
    benchmark::{Benchmark, ProfileDuration, TimingMethod},
    client::Client,
    future,
    ir::{ElemType, FloatKind, UIntKind},
    std::tensor::TensorHandle,
    tile::{kind::Field, layout::Stagger},
    zspace::Shape,
};
use cubek_compose::PreparedLaunch;
use cubek_matmul::{
    kernels::tensor::{PlainTensor, StoredTensor},
    tiled::storage::{self, StoredValues, stored_tile, tile_words},
};
use cubek_microkernel::matmul::MatmulOperand;
use cubek_std::{
    Hardware,
    layout::{
        ColumnRoles,
        stored::Operand,
        tile_order::{self, TileOrder, nvfp4_row_scheme},
    },
    matmul_dimensions::{K, M, N},
};
use cubek_test_utils::{Nvfp4Out, RunSamples, TestInput};

use crate::kernels::{GatedCandidate, GatedOutput, GatedProductCall, SwigluCall, SwigluCandidate};

use super::{SwigluKind, SwigluSpec, SwigluStrategy};

const TENSOR_SCALE: f32 = 1.0 / 64.0;

/// Benchmarks SwiGLU or gated-matmul SwiGLU for `spec` under `strategy`.
///
/// # Assumptions
///
/// `spec.rows`, `spec.dim`, and any gated `k` are positive. NVFP4 variants require `spec.dim` (for
/// standalone) or `k` (for gated) to be a multiple of the NVFP4 block size (16).
///
/// # Panics
///
/// Panics if `num_samples == 0` or if `spec.rows == 0` or `spec.dim == 0`.
pub fn bench(
    strategy: &SwigluStrategy,
    spec: &SwigluSpec,
    num_samples: usize,
) -> Result<RunSamples, String> {
    validate_spec(strategy, spec)?;
    let bench = SwigluBench {
        spec: *spec,
        strategy: *strategy,
        client: cubecl::test_device().client(),
        samples: num_samples,
    };
    let durations = bench
        .run(cubek_test_utils::timing_method(TimingMethod::Device))
        .map_err(|e| format!("benchmark failed: {e}"))?
        .durations;
    Ok(RunSamples::new(durations))
}

fn validate_spec(strategy: &SwigluStrategy, spec: &SwigluSpec) -> Result<(), String> {
    match (strategy, spec.kind) {
        (SwigluStrategy::CubeSwiglu, SwigluKind::StandalonePlain) => Ok(()),
        (SwigluStrategy::CubeSwiglu, SwigluKind::StandaloneNvfp4) => {
            if !spec.dim.is_multiple_of(Nvfp4Out::BLOCK) {
                return Err(format!(
                    "dim ({}) must be a multiple of NVFP4 block size ({})",
                    spec.dim,
                    Nvfp4Out::BLOCK
                ));
            }
            Ok(())
        }
        (SwigluStrategy::CubeStagedGated, SwigluKind::GatedMatmulFloat { .. }) => Ok(()),
        (SwigluStrategy::CubeStagedGated, SwigluKind::GatedMatmulNvfp4 { k }) => {
            if !k.is_multiple_of(Nvfp4Out::BLOCK) {
                return Err(format!(
                    "k ({k}) must be a multiple of NVFP4 block size ({})",
                    Nvfp4Out::BLOCK
                ));
            }
            Ok(())
        }
        _ => Err("strategy does not serve this problem kind".into()),
    }
}

struct SwigluBench {
    spec: SwigluSpec,
    strategy: SwigluStrategy,
    client: Client,
    samples: usize,
}

#[derive(Clone)]
enum SwigluOut {
    Plain(TensorHandle),
    Encoded(Box<StoredTensor>),
}

#[derive(Clone)]
enum SwigluInputs {
    Standalone {
        candidate: SwigluCandidate,
        both: TensorHandle,
        out: SwigluOut,
    },
    Gated {
        candidate: GatedCandidate,
        call: Box<GatedProductCall>,
        prepared: PreparedLaunch,
    },
}

fn uniform(client: &Client, shape: Vec<usize>, elem: ElemType, seed: u64) -> TensorHandle {
    TestInput::builder(client.clone(), Shape::from(shape))
        .dtype(elem)
        .uniform(seed, -1.0, 1.0)
        .generate_without_host_data()
}

fn zero_tiled(client: &Client, mut tensor: TensorHandle) -> TensorHandle {
    let bytes = tensor.handle.size() as usize;
    tensor.handle = client.create_from_slice(&vec![0u8; bytes]);
    tensor
}

fn nvfp4_stored(client: &Client, rows: usize, dim: usize) -> StoredTensor {
    let encoded = Nvfp4Out::new(client, rows, dim, TENSOR_SCALE);
    StoredTensor::new(
        PlainTensor::from_handle(encoded.words),
        PlainTensor::from_handle(encoded.scales),
        Some(PlainTensor::from_handle(encoded.tensor_scale)),
        nvfp4_row_scheme(),
        K,
        None,
        [(M, encoded.rows), (K, encoded.dim)],
    )
}

fn nvfp4_paired_weight(
    client: &Client,
    hw: &Hardware,
    k: usize,
    n: usize,
    elem: ElemType,
) -> Result<StoredTensor, String> {
    let scheme = tile_order::nvfp4_scheme();
    let tile = stored_tile(hw, MatmulOperand::Rhs, StoredValues::Packed(scheme), elem)
        .ok_or_else(|| "device does not store NVFP4 weights in tiles for this dtype".to_string())?;
    let byte_bits = u8::BITS as usize;
    let transaction =
        Stagger::new(hw.transaction_bytes() * byte_bits, byte_bits).expect("bytes divide it");
    let order = TileOrder::laid(&scheme, tile_words(hw), (tile.extent(K), tile.extent(N)))
        .ok_or_else(|| "NVFP4 tile order unavailable".to_string())?
        .staggered(transaction)
        .for_matrix(k, n)
        .in_roles(ColumnRoles::Pairs);
    if !k.is_multiple_of(order.block()) {
        return Err(format!(
            "k ({k}) must be a multiple of NVFP4 block size ({})",
            order.block()
        ));
    }
    let word = ElemType::UInt(UIntKind::U32);
    let words_per_load = hw.load_values(word);
    let blocks = k / order.block();
    let block_scale = scheme.levels().next().expect("block scale level");

    let values = zero_tiled(
        client,
        storage::empty(
            client,
            &[2, n / 2, blocks, order.block()],
            &order.values_dimensions(N),
            word,
            Some(Field::from(scheme.value)),
            order.values_storage(N, words_per_load),
        )
        .map_err(|e| format!("{e}"))?,
    );
    let scales = match order.scales_storage(N, order.rows_a_load(N, words_per_load)) {
        None => PlainTensor::from_handle(TensorHandle::zeros(
            client,
            Shape::new([n, blocks]),
            ElemType::from_scale_dtype(block_scale.dtype),
        )),
        Some(storage_part) => PlainTensor::from_handle(zero_tiled(
            client,
            storage::empty(
                client,
                &[2, n / 2, blocks],
                &order.scales_dimensions(N),
                word,
                Some(Field::of_scale(block_scale.dtype)),
                storage_part,
            )
            .map_err(|e| format!("{e}"))?,
        )),
    };
    let words = PlainTensor::from_handle(values.clone())
        .viewed(tile_order::matrix_values(&values.metadata));
    let sized = [(K, k), (N, n)];
    let operand = Operand::of_scheme(&scheme, K, [K, N]).expect("NVFP4 blocks k");
    let tiles = StoredTensor::read_in_tiles(hw, sized, operand, &words.meta())
        .map_err(|e| format!("{e}"))?;
    let global = PlainTensor::from_handle(
        TestInput::builder(client.clone(), Shape::new([1, 1]))
            .dtype(ElemType::Float(FloatKind::F32))
            .custom(vec![1.0])
            .generate_without_host_data(),
    );
    Ok(StoredTensor::new(
        words,
        scales,
        Some(global),
        scheme,
        K,
        Some(tiles),
        sized,
    ))
}

fn prepare_standalone(
    client: &Client,
    hw: &Hardware,
    spec: SwigluSpec,
    out: SwigluOut,
) -> Result<SwigluInputs, String> {
    let candidate = SwigluCandidate::list(hw)
        .into_iter()
        .next()
        .ok_or_else(|| "SwigluCandidate lists no candidate".to_string())?;
    let both = uniform(
        client,
        vec![spec.rows, 2 * spec.dim],
        spec.dtype.as_elem(),
        0,
    );
    Ok(SwigluInputs::Standalone {
        candidate,
        both,
        out,
    })
}

fn prepare_gated_call(
    client: &Client,
    hw: &Hardware,
    spec: SwigluSpec,
    lhs: StoredTensor,
    rhs: StoredTensor,
) -> Result<SwigluInputs, String> {
    let elem = spec.dtype.as_elem();
    let half = TensorHandle::zeros(client, Shape::new([spec.rows, spec.dim]), elem);
    let call = Box::new(GatedProductCall {
        client: client.clone(),
        hw: hw.clone(),
        lhs,
        rhs,
        out: elem,
        output: GatedOutput::Half { half, amax: None },
    });
    let problem = call.problem().map_err(|e| format!("{e}"))?;
    let (candidate, prepared) = GatedCandidate::staged_list(hw)
        .into_iter()
        .find_map(|candidate| {
            candidate
                .prepare(&problem)
                .ok()
                .map(|prepared| (candidate, prepared))
        })
        .ok_or_else(|| "no staged gated candidate served the benchmark problem".to_string())?;
    Ok(SwigluInputs::Gated {
        candidate,
        call,
        prepared,
    })
}

fn prepare_gated_float(
    client: &Client,
    hw: &Hardware,
    spec: SwigluSpec,
    k: usize,
) -> Result<SwigluInputs, String> {
    let elem = spec.dtype.as_elem();
    let lhs = StoredTensor::plain(PlainTensor::from_handle(uniform(
        client,
        vec![spec.rows, k],
        elem,
        0,
    )));
    let rhs = StoredTensor::plain(PlainTensor::from_handle(uniform(
        client,
        vec![k, 2 * spec.dim],
        elem,
        1,
    )));
    prepare_gated_call(client, hw, spec, lhs, rhs)
}

fn prepare_gated_nvfp4(
    client: &Client,
    hw: &Hardware,
    spec: SwigluSpec,
    k: usize,
) -> Result<SwigluInputs, String> {
    let rhs = nvfp4_paired_weight(client, hw, k, 2 * spec.dim, spec.dtype.as_elem())?;
    let lhs = nvfp4_stored(client, spec.rows, k);
    prepare_gated_call(client, hw, spec, lhs, rhs)
}

fn execute_standalone(
    client: &Client,
    candidate: SwigluCandidate,
    both: TensorHandle,
    out: SwigluOut,
) -> Result<(), String> {
    let call = SwigluCall {
        client: client.clone(),
        both: PlainTensor::from_handle(both),
    };
    match out {
        SwigluOut::Plain(handle) => candidate
            .launch_contiguous(&call, handle)
            .map(|_| ())
            .map_err(|e| format!("{e}")),
        SwigluOut::Encoded(stored) => candidate
            .launch_encoded(&call, *stored)
            .map_err(|e| format!("{e}")),
    }
}

impl Benchmark for SwigluBench {
    type Input = Result<SwigluInputs, String>;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let s = self.spec;
        let hw = Hardware::from_client(&self.client);
        let elem = s.dtype.as_elem();
        match s.kind {
            SwigluKind::StandalonePlain => prepare_standalone(
                &self.client,
                &hw,
                s,
                SwigluOut::Plain(TensorHandle::zeros(
                    &self.client,
                    Shape::new([s.rows, s.dim]),
                    elem,
                )),
            ),
            SwigluKind::StandaloneNvfp4 => prepare_standalone(
                &self.client,
                &hw,
                s,
                SwigluOut::Encoded(Box::new(nvfp4_stored(&self.client, s.rows, s.dim))),
            ),
            SwigluKind::GatedMatmulFloat { k } => prepare_gated_float(&self.client, &hw, s, k),
            SwigluKind::GatedMatmulNvfp4 { k } => prepare_gated_nvfp4(&self.client, &hw, s, k),
        }
    }

    fn execute(&self, input: Self::Input) -> Result<(), String> {
        match input? {
            SwigluInputs::Standalone {
                candidate,
                both,
                out,
            } => execute_standalone(&self.client, candidate, both, out),
            SwigluInputs::Gated {
                candidate,
                call,
                prepared,
            } => candidate
                .launch_prepared(&call, &prepared)
                .map_err(|e| format!("{e}")),
        }
    }

    fn num_samples(&self) -> usize {
        self.samples
    }

    fn name(&self) -> String {
        let s = self.spec;
        let dims = match s.kind {
            SwigluKind::StandalonePlain | SwigluKind::StandaloneNvfp4 => {
                format!("{}x{}", s.rows, s.dim)
            }
            SwigluKind::GatedMatmulFloat { k } | SwigluKind::GatedMatmulNvfp4 { k } => {
                format!("{}x{}-k{k}", s.rows, s.dim)
            }
        };
        format!(
            "{}-swiglu-{:?}-{}-{}-{dims}",
            self.client.name(),
            self.strategy,
            s.kind.as_tag(),
            s.dtype.as_tag(),
        )
        .to_lowercase()
    }

    fn sync(&self) -> Result<(), String> {
        future::block_on(self.client.sync()).map_err(|err| format!("{err}"))
    }

    fn profile(&self, args: Self::Input) -> Result<ProfileDuration, String> {
        cubek_test_utils::profile_launch(&self.client, "swiglu-bench", || self.execute(args))
    }
}
