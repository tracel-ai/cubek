use cubecl::{
    benchmark::{Benchmark, ProfileDuration, TimingMethod},
    client::Client,
    future,
    ir::{ElemType, FloatKind, UIntKind},
    std::tensor::TensorHandle,
    zspace::Shape,
};
use cubek_std::tensor::PlainTensor;
use cubek_test_utils::{RunSamples, TestInput};

use crate::{
    AllowedScoreRounding, Attention, AttentionScoring, AttentionStrategy, AttentionTensors,
    AttentionWorkspace, KvBitWidths, PackedAttentionCache, PackedAttentionOperand, QjlFixup,
    ScoreScale,
};

use super::{AttentionCacheKind, AttentionSpec};

const PACKED4_BITS: u32 = 4;
const PACKED4_PER_WORD: usize = 32 / PACKED4_BITS as usize;
const PAGE_SIZE: usize = 16;

/// Benchmarks forward attention for `spec` under `strategy`.
///
/// # Assumptions
///
/// `spec.batch`, `spec.heads`, `spec.kv_heads`, `spec.seq_q`, `spec.seq_kv`, and `spec.head_dim`
/// are positive. For [`AttentionCacheKind::Packed4Bit`], `spec.head_dim` is divisible by 8.
///
/// # Panics
///
/// Panics if `num_samples == 0` or if any tensor dimension in `spec` is zero.
pub fn bench(
    strategy: &AttentionStrategy,
    spec: &AttentionSpec,
    num_samples: usize,
) -> Result<RunSamples, String> {
    if matches!(spec.cache, AttentionCacheKind::Packed4Bit { .. })
        && (spec.head_dim == 0 || !spec.head_dim.is_multiple_of(PACKED4_PER_WORD))
    {
        return Err(format!(
            "packed 4-bit cache requires positive head_dim divisible by {PACKED4_PER_WORD}, got {}",
            spec.head_dim
        ));
    }
    let bench = AttentionBench {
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

struct AttentionBench {
    spec: AttentionSpec,
    strategy: AttentionStrategy,
    client: Client,
    samples: usize,
}

impl AttentionBench {
    fn uniform(&self, shape: Vec<usize>, elem: ElemType, seed: u64) -> TensorHandle {
        TestInput::builder(self.client.clone(), Shape::from(shape))
            .dtype(elem)
            .uniform(seed, -1.0, 1.0)
            .generate_without_host_data()
    }

    fn packed_operand(&self, bits: u32, seed: u64) -> PackedAttentionOperand {
        let s = self.spec;
        let per_word = 32 / bits as usize;
        let words = TensorHandle::zeros(
            &self.client,
            Shape::from(vec![s.batch, s.kv_heads, s.seq_kv, s.head_dim / per_word]),
            ElemType::UInt(UIntKind::U32),
        );
        let norms = self.uniform(
            vec![s.batch, s.kv_heads, s.seq_kv, 1],
            ElemType::Float(FloatKind::F32),
            seed,
        );
        let codebook = self.uniform(
            vec![1usize << bits],
            ElemType::Float(FloatKind::F32),
            seed + 1,
        );
        PackedAttentionOperand {
            words: PlainTensor::from_handle(words),
            norms: PlainTensor::from_handle(norms),
            codebook: PlainTensor::from_handle(codebook),
        }
    }

    fn prepare_dense(
        &self,
        query: PlainTensor,
        lengths: PlainTensor,
        scoring: AttentionScoring,
        out: PlainTensor,
        kv_elem: ElemType,
    ) -> Result<AttentionTensors, String> {
        let s = self.spec;
        let key = PlainTensor::from_handle(self.uniform(
            vec![s.batch, s.kv_heads, s.seq_kv, s.head_dim],
            kv_elem,
            1,
        ));
        let value = PlainTensor::from_handle(self.uniform(
            vec![s.batch, s.kv_heads, s.seq_kv, s.head_dim],
            kv_elem,
            2,
        ));
        AttentionTensors::new(&self.client, query, key, value, lengths, scoring, out)
            .map_err(|why| format!("{why}"))
    }

    fn prepare_paged(
        &self,
        query: PlainTensor,
        lengths: PlainTensor,
        scoring: AttentionScoring,
        out: PlainTensor,
        elem: ElemType,
    ) -> Result<AttentionTensors, String> {
        let s = self.spec;
        let u32_elem = ElemType::UInt(UIntKind::U32);
        let pages_per_seq = s.seq_kv.div_ceil(PAGE_SIZE);
        let total_pages = s.batch * pages_per_seq;
        let table: Vec<u32> = (0..total_pages as u32).collect();
        let pages = PlainTensor::from_handle(TensorHandle::new_contiguous(
            Shape::new([s.batch, pages_per_seq]),
            self.client.create_from_slice(bytemuck::cast_slice(&table)),
            u32_elem,
        ));
        let key = PlainTensor::from_handle(self.uniform(
            vec![total_pages, s.kv_heads, PAGE_SIZE, s.head_dim],
            elem,
            1,
        ));
        let value = PlainTensor::from_handle(self.uniform(
            vec![total_pages, s.kv_heads, PAGE_SIZE, s.head_dim],
            elem,
            2,
        ));
        AttentionTensors::paged(
            &self.client,
            query,
            key,
            value,
            pages,
            lengths,
            scoring,
            out,
        )
        .map_err(|why| format!("{why}"))
    }

    fn prepare_packed(
        &self,
        query: PlainTensor,
        lengths: PlainTensor,
        scoring: AttentionScoring,
        out: PlainTensor,
        qjl: bool,
    ) -> Result<AttentionTensors, String> {
        let s = self.spec;
        let f32_elem = ElemType::Float(FloatKind::F32);
        let key = self.packed_operand(PACKED4_BITS, 10);
        let value = self.packed_operand(PACKED4_BITS, 20);
        let fixup = qjl.then(|| QjlFixup {
            errs: PlainTensor::from_handle(self.uniform(
                vec![s.batch, s.kv_heads, s.seq_kv, 1],
                f32_elem,
                30,
            )),
            sign_codebook: PlainTensor::from_handle(self.uniform(
                vec![1usize << PACKED4_BITS],
                f32_elem,
                31,
            )),
        });
        let cache = PackedAttentionCache::new(
            key,
            value,
            KvBitWidths {
                key_bits: PACKED4_BITS,
                value_bits: PACKED4_BITS,
            },
            fixup,
        );
        AttentionTensors::packed(&self.client, query, cache, lengths, scoring, out)
            .map_err(|why| format!("{why}"))
    }
}

impl Benchmark for AttentionBench {
    type Input = Result<Box<AttentionTensors>, String>;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let s = self.spec;
        let elem = s.dtype.as_elem();
        let u32_elem = ElemType::UInt(UIntKind::U32);
        let scoring = AttentionScoring {
            scale: ScoreScale::Custom((s.head_dim as f32).sqrt().recip()),
            allowed_rounding: AllowedScoreRounding::EightBits,
            ..AttentionScoring::standard(s.visibility)
        };

        let query = PlainTensor::from_handle(self.uniform(
            vec![s.batch, s.heads, s.seq_q, s.head_dim],
            elem,
            0,
        ));
        let out = PlainTensor::from_handle(TensorHandle::zeros(
            &self.client,
            Shape::from(vec![s.batch, s.seq_q, s.heads, s.head_dim]),
            elem,
        ));
        let lengths = PlainTensor::from_handle(TensorHandle::new_contiguous(
            Shape::new([s.batch]),
            self.client
                .create_from_slice(bytemuck::cast_slice(&vec![s.seq_kv as u32; s.batch])),
            u32_elem,
        ));

        let tensors = match s.cache {
            AttentionCacheKind::Dense => self.prepare_dense(query, lengths, scoring, out, elem)?,
            AttentionCacheKind::Fp8E4m3 => self.prepare_dense(
                query,
                lengths,
                scoring,
                out,
                ElemType::Float(FloatKind::E4M3),
            )?,
            AttentionCacheKind::Paged16 => {
                self.prepare_paged(query, lengths, scoring, out, elem)?
            }
            AttentionCacheKind::Packed4Bit { qjl } => {
                self.prepare_packed(query, lengths, scoring, out, qjl)?
            }
        };

        let attention = Attention::new(self.strategy);
        let workspace =
            AttentionWorkspace::allocate(&self.client, attention.workspace_bytes(&tensors));
        Ok(Box::new(tensors.with_workspace(workspace)))
    }

    fn execute(&self, input: Self::Input) -> Result<(), String> {
        let tensors = input?;
        Attention::new(self.strategy)
            .execute(&tensors)
            .map_err(|why| format!("{why}"))
    }

    fn num_samples(&self) -> usize {
        self.samples
    }

    fn name(&self) -> String {
        let s = self.spec;
        format!(
            "{}-attention-{:?}-{}-{}-b{}-h{}-kv{}-q{}-s{}-d{}",
            self.client.name(),
            self.strategy,
            s.cache.as_tag(),
            s.dtype.as_tag(),
            s.batch,
            s.heads,
            s.kv_heads,
            s.seq_q,
            s.seq_kv,
            s.head_dim
        )
        .to_lowercase()
    }

    fn sync(&self) -> Result<(), String> {
        future::block_on(self.client.sync()).map_err(|err| format!("{err}"))
    }

    fn profile(&self, args: Self::Input) -> Result<ProfileDuration, String> {
        cubek_test_utils::profile_launch(&self.client, "attention-bench", || self.execute(args))
    }
}
