use cubecl::{
    benchmark::{Benchmark, ProfileDuration, TimingMethod},
    client::Client,
    future,
    ir::{ElemType, FloatKind, UIntKind},
    std::tensor::TensorHandle,
    tile::{kind::Field, layout::Stagger},
    zspace::Shape,
};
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
    routine::Routine,
};
use cubek_test_utils::{Nvfp4Out, RunSamples, TestInput};

use crate::kernels::{
    CubeStagedGatedProductRoutine, CubeSwigluRoutine, GatedOutput, GatedProductCall, SwigluCall,
    SwigluRoutineCandidate,
};

use super::{SwigluKind, SwigluSpec, SwigluStrategy};

const TENSOR_SCALE: f32 = 1.0 / 64.0;

pub fn bench(
    strategy: &SwigluStrategy,
    spec: &SwigluSpec,
    num_samples: usize,
) -> Result<RunSamples, String> {
    match (strategy, spec.kind) {
        (SwigluStrategy::CubeSwiglu, SwigluKind::StandalonePlain | SwigluKind::StandaloneNvfp4)
        | (
            SwigluStrategy::CubeStagedGated,
            SwigluKind::GatedMatmulFloat { .. } | SwigluKind::GatedMatmulNvfp4 { .. },
        ) => {}
        _ => return Err("strategy does not serve this problem kind".into()),
    }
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
    Standalone { both: TensorHandle, out: SwigluOut },
    Gated(Result<Box<GatedProductCall>, String>),
}

fn uniform(client: &Client, shape: Vec<usize>, elem: ElemType, seed: u64) -> TensorHandle {
    TestInput::builder(client.clone(), Shape::from(shape))
        .dtype(elem)
        .uniform(seed, -1.0, 1.0)
        .generate_without_host_data()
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

fn nvfp4_paired_weight(client: &Client, k: usize, n: usize) -> Result<StoredTensor, String> {
    let hw = Hardware::from_client(client);
    let scheme = tile_order::nvfp4_scheme();
    let f16_elem = ElemType::Float(FloatKind::F16);
    let tile = stored_tile(
        &hw,
        MatmulOperand::Rhs,
        StoredValues::Packed(scheme),
        f16_elem,
    )
    .ok_or_else(|| "device does not store NVFP4 weights in tiles".to_string())?;
    let byte_bits = u8::BITS as usize;
    let transaction =
        Stagger::new(hw.transaction_bytes() * byte_bits, byte_bits).expect("bytes divide it");
    let order = TileOrder::laid(&scheme, tile_words(&hw), (tile.extent(K), tile.extent(N)))
        .ok_or_else(|| "NVFP4 tile order unavailable".to_string())?
        .staggered(transaction)
        .for_matrix(k, n)
        .in_roles(ColumnRoles::Pairs);
    let word = ElemType::UInt(UIntKind::U32);
    let words_per_load = hw.load_values(word);
    let blocks = k / order.block();
    let block_scale = scheme.levels().next().expect("block scale level");

    let values = storage::empty(
        client,
        &[2, n / 2, blocks, order.block()],
        &order.values_dimensions(N),
        word,
        Some(Field::from(scheme.value)),
        order.values_storage(N, words_per_load),
    )
    .map_err(|e| format!("{e}"))?;
    let scales = match order.scales_storage(N, order.rows_a_load(N, words_per_load)) {
        None => PlainTensor::from_handle(TensorHandle::zeros(
            client,
            Shape::new([n, blocks]),
            ElemType::from_scale_dtype(block_scale.dtype),
        )),
        Some(storage_part) => PlainTensor::from_handle(
            storage::empty(
                client,
                &[2, n / 2, blocks],
                &order.scales_dimensions(N),
                word,
                Some(Field::of_scale(block_scale.dtype)),
                storage_part,
            )
            .map_err(|e| format!("{e}"))?,
        ),
    };
    let words = PlainTensor::from_handle(values.clone())
        .viewed(tile_order::matrix_values(&values.metadata));
    let sized = [(K, k), (N, n)];
    let operand = Operand::of_scheme(&scheme, K, [K, N]).expect("NVFP4 blocks k");
    let tiles = StoredTensor::read_in_tiles(&hw, sized, operand, &words.meta())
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

impl Benchmark for SwigluBench {
    type Input = SwigluInputs;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let s = self.spec;
        let elem = s.dtype.elem();
        match s.kind {
            SwigluKind::StandalonePlain => SwigluInputs::Standalone {
                both: uniform(&self.client, vec![s.rows, 2 * s.dim], elem, 0),
                out: SwigluOut::Plain(TensorHandle::zeros(
                    &self.client,
                    Shape::new([s.rows, s.dim]),
                    elem,
                )),
            },
            SwigluKind::StandaloneNvfp4 => SwigluInputs::Standalone {
                both: uniform(&self.client, vec![s.rows, 2 * s.dim], elem, 0),
                out: SwigluOut::Encoded(Box::new(nvfp4_stored(&self.client, s.rows, s.dim))),
            },
            SwigluKind::GatedMatmulFloat { k } => {
                let lhs = StoredTensor::plain(PlainTensor::from_handle(uniform(
                    &self.client,
                    vec![s.rows, k],
                    elem,
                    0,
                )));
                let rhs = StoredTensor::plain(PlainTensor::from_handle(uniform(
                    &self.client,
                    vec![k, 2 * s.dim],
                    elem,
                    1,
                )));
                let half = TensorHandle::zeros(&self.client, Shape::new([s.rows, s.dim]), elem);
                SwigluInputs::Gated(Ok(Box::new(GatedProductCall {
                    client: self.client.clone(),
                    hw: Hardware::from_client(&self.client),
                    lhs,
                    rhs,
                    out: elem,
                    output: GatedOutput::Half { half, amax: None },
                })))
            }
            SwigluKind::GatedMatmulNvfp4 { k } => {
                let call = nvfp4_paired_weight(&self.client, k, 2 * s.dim).map(|rhs| {
                    let lhs = nvfp4_stored(&self.client, s.rows, k);
                    let half = TensorHandle::zeros(&self.client, Shape::new([s.rows, s.dim]), elem);
                    Box::new(GatedProductCall {
                        client: self.client.clone(),
                        hw: Hardware::from_client(&self.client),
                        lhs,
                        rhs,
                        out: elem,
                        output: GatedOutput::Half { half, amax: None },
                    })
                });
                SwigluInputs::Gated(call)
            }
        }
    }

    fn execute(&self, input: Self::Input) -> Result<(), String> {
        let hw = Hardware::from_client(&self.client);
        match input {
            SwigluInputs::Standalone { both, out } => {
                let candidate = SwigluRoutineCandidate::list(CubeSwigluRoutine, &hw)
                    .into_iter()
                    .next()
                    .ok_or_else(|| "CubeSwigluRoutine lists no candidate".to_string())?;
                let call = SwigluCall {
                    client: self.client.clone(),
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
            SwigluInputs::Gated(call) => {
                let call = call?;
                let problem = call.problem().map_err(|e| format!("{e}"))?;
                let (blueprint, grid) =
                    CubeStagedGatedProductRoutine::prepare_first_served(&hw, &problem)
                        .map_err(|e| format!("{e}"))?;
                CubeStagedGatedProductRoutine
                    .launch(&call, blueprint, grid)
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
            "{}-swiglu-{:?}-{}-{}-{}x{}",
            self.client.name(),
            self.strategy,
            s.kind.tag(),
            s.dtype.tag(),
            s.rows,
            s.dim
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
