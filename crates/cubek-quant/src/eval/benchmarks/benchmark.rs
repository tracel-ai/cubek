use cubecl::{
    benchmark::{Benchmark, ProfileDuration, TimingMethod},
    client::Client,
    future,
    ir::{ElemType, FloatKind},
    std::tensor::TensorHandle,
    zspace::Shape,
};
use cubek_test_utils::{RunSamples, TestInput, quant_layout};

use crate::{dequantize, quantize, scheme::QuantScheme};

use super::{QuantSpec, QuantStrategy};

/// Benchmarks quantization or dequantization for `spec` under `strategy`.
///
/// # Assumptions
///
/// `spec.rows` and `spec.cols` are positive and `spec.cols` is divisible by the scheme's packing
/// factor and block size.
///
/// # Panics
///
/// Panics if `num_samples == 0` or if `spec` dimensions produce zero-sized packed or scale
/// buffers.
pub fn bench(
    strategy: &QuantStrategy,
    spec: &QuantSpec,
    num_samples: usize,
) -> Result<RunSamples, String> {
    let bench = QuantBench {
        spec: *spec,
        strategy: *strategy,
        client: cubecl::test_device().client(),
        samples: num_samples,
    };
    let durations = bench
        .run(cubek_test_utils::timing_method(TimingMethod::System))
        .map_err(|e| format!("benchmark failed: {e}"))?
        .durations;
    Ok(RunSamples::new(durations))
}

struct QuantBench {
    spec: QuantSpec,
    strategy: QuantStrategy,
    client: Client,
    samples: usize,
}

#[derive(Clone)]
struct QuantInputs {
    float_buf: TensorHandle,
    values: TensorHandle,
    scale_in: TensorHandle,
    scale_out: TensorHandle,
    global_in: Option<TensorHandle>,
    global_out: Option<TensorHandle>,
}

fn prepare_global_scales(
    client: &Client,
    scheme: &QuantScheme,
    f32_elem: ElemType,
) -> (Option<TensorHandle>, Option<TensorHandle>) {
    if scheme.levels().count() <= 1 {
        return (None, None);
    }
    let gin = TestInput::builder(client.clone(), Shape::new([1]))
        .dtype(f32_elem)
        .custom(vec![1.0])
        .generate_without_host_data();
    let gout = TensorHandle::zeros(client, Shape::new([1]), f32_elem);
    (Some(gin), Some(gout))
}

fn seed_dequantize_input(
    client: &Client,
    inputs: &QuantInputs,
    scheme: &QuantScheme,
    f32_elem: ElemType,
) -> Result<(), String> {
    launch_quantize(client, inputs.clone(), scheme, f32_elem)
}

fn launch_quantize(
    client: &Client,
    input: QuantInputs,
    scheme: &QuantScheme,
    f32_elem: ElemType,
) -> Result<(), String> {
    let mut in_b = vec![input.scale_in.binding()];
    let mut out_b = vec![input.scale_out.binding()];
    if let (Some(gin), Some(gout)) = (input.global_in, input.global_out) {
        in_b.push(gin.binding());
        out_b.push(gout.binding());
    }
    quantize::launch_ref(
        client,
        input.float_buf.binding(),
        input.values.binding(),
        &in_b,
        &out_b,
        scheme,
        f32_elem,
    )
    .map_err(|e| format!("{e:?}"))
}

fn launch_dequantize(
    client: &Client,
    input: QuantInputs,
    scheme: &QuantScheme,
    f32_elem: ElemType,
) -> Result<(), String> {
    let mut bindings = vec![input.scale_out.binding()];
    if let Some(gout) = input.global_out {
        bindings.push(gout.binding());
    }
    dequantize::launch_ref(
        client,
        input.values.binding(),
        input.float_buf.binding(),
        &bindings,
        scheme,
        f32_elem,
    )
    .map_err(|e| format!("{e:?}"))
}

impl Benchmark for QuantBench {
    type Input = Result<QuantInputs, String>;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let client = &self.client;
        let scheme = self.spec.kind.to_scheme();
        let f32_elem = ElemType::Float(FloatKind::F32);
        let dims = [self.spec.rows, self.spec.cols];
        let shape = Shape::new(dims);

        let float_buf = TestInput::builder(client.clone(), shape)
            .dtype(f32_elem)
            .uniform(0, -1.0, 1.0)
            .generate_without_host_data();
        let values = TensorHandle::zeros(
            client,
            Shape::from(quant_layout::values_shape(&scheme, &dims)),
            quant_layout::values_dtype(&scheme),
        );
        let scale_shape = Shape::from(quant_layout::scales_shape(&scheme, &dims));
        let scale_in = TestInput::builder(client.clone(), scale_shape.clone())
            .dtype(f32_elem)
            .uniform(1, 0.25, 1.0)
            .generate_without_host_data();
        let scale_out =
            TensorHandle::zeros(client, scale_shape, quant_layout::scales_dtype(&scheme));
        let (global_in, global_out) = prepare_global_scales(client, &scheme, f32_elem);

        let inputs = QuantInputs {
            float_buf,
            values,
            scale_in,
            scale_out,
            global_in,
            global_out,
        };
        if self.strategy == QuantStrategy::Dequantize {
            seed_dequantize_input(client, &inputs, &scheme, f32_elem)?;
        }
        Ok(inputs)
    }

    fn execute(&self, input: Self::Input) -> Result<(), String> {
        let input = input?;
        let scheme = self.spec.kind.to_scheme();
        let f32_elem = ElemType::Float(FloatKind::F32);
        match self.strategy {
            QuantStrategy::Quantize => launch_quantize(&self.client, input, &scheme, f32_elem),
            QuantStrategy::Dequantize => launch_dequantize(&self.client, input, &scheme, f32_elem),
        }
    }

    fn num_samples(&self) -> usize {
        self.samples
    }

    fn name(&self) -> String {
        format!(
            "{}-quant-{:?}-{}-{}x{}",
            self.client.name(),
            self.strategy,
            self.spec.kind.as_tag(),
            self.spec.rows,
            self.spec.cols
        )
        .to_lowercase()
    }

    fn sync(&self) -> Result<(), String> {
        future::block_on(self.client.sync()).map_err(|err| format!("{err}"))
    }

    fn profile(&self, args: Self::Input) -> Result<ProfileDuration, String> {
        cubek_test_utils::profile_launch(&self.client, "quant-bench", || self.execute(args))
    }
}
