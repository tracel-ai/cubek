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
    Attention, AttentionScoring, AttentionStrategy, AttentionTensors, AttentionWorkspace,
    KvBitWidths, PackedAttentionCache, PackedAttentionOperand, QjlFixup, ScoreScale,
};

use super::{AttentionCacheKind, AttentionSpec};

pub fn bench(
    strategy: &AttentionStrategy,
    spec: &AttentionSpec,
    num_samples: usize,
) -> Result<RunSamples, String> {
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

#[derive(Clone)]
enum CacheInputs {
    Dense {
        key: TensorHandle,
        value: TensorHandle,
    },
    Paged {
        key: TensorHandle,
        value: TensorHandle,
        pages: TensorHandle,
    },
    Packed(Box<PackedAttentionCache>),
}

#[derive(Clone)]
struct AttentionInputs {
    query: TensorHandle,
    cache: CacheInputs,
    lengths: TensorHandle,
    out: TensorHandle,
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
}

impl Benchmark for AttentionBench {
    type Input = AttentionInputs;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let s = self.spec;
        let elem = s.dtype.elem();
        let u32_elem = ElemType::UInt(UIntKind::U32);
        let f32_elem = ElemType::Float(FloatKind::F32);

        let query = self.uniform(vec![s.batch, s.heads, s.seq_q, s.head_dim], elem, 0);
        let out = TensorHandle::zeros(
            &self.client,
            Shape::from(vec![s.batch, s.seq_q, s.heads, s.head_dim]),
            elem,
        );
        let lengths = TensorHandle::new_contiguous(
            Shape::new([s.batch]),
            self.client
                .create_from_slice(bytemuck::cast_slice(&vec![s.seq_kv as u32; s.batch])),
            u32_elem,
        );

        let cache = match s.cache {
            AttentionCacheKind::Dense => CacheInputs::Dense {
                key: self.uniform(vec![s.batch, s.kv_heads, s.seq_kv, s.head_dim], elem, 1),
                value: self.uniform(vec![s.batch, s.kv_heads, s.seq_kv, s.head_dim], elem, 2),
            },
            AttentionCacheKind::Fp8E4m3 => {
                let fp8 = ElemType::Float(FloatKind::E4M3);
                CacheInputs::Dense {
                    key: self.uniform(vec![s.batch, s.kv_heads, s.seq_kv, s.head_dim], fp8, 1),
                    value: self.uniform(vec![s.batch, s.kv_heads, s.seq_kv, s.head_dim], fp8, 2),
                }
            }
            AttentionCacheKind::Paged { page_size } => {
                let pages_per_seq = s.seq_kv.div_ceil(page_size);
                let total_pages = s.batch * pages_per_seq;
                let table: Vec<u32> = (0..total_pages as u32).collect();
                let pages = TensorHandle::new_contiguous(
                    Shape::new([s.batch, pages_per_seq]),
                    self.client.create_from_slice(bytemuck::cast_slice(&table)),
                    u32_elem,
                );
                CacheInputs::Paged {
                    key: self.uniform(
                        vec![total_pages, s.kv_heads, page_size, s.head_dim],
                        elem,
                        1,
                    ),
                    value: self.uniform(
                        vec![total_pages, s.kv_heads, page_size, s.head_dim],
                        elem,
                        2,
                    ),
                    pages,
                }
            }
            AttentionCacheKind::Packed4Bit { qjl } => {
                let bits = 4u32;
                let key = self.packed_operand(bits, 10);
                let value = self.packed_operand(bits, 20);
                let fixup = qjl.then(|| QjlFixup {
                    errs: PlainTensor::from_handle(self.uniform(
                        vec![s.batch, s.kv_heads, s.seq_kv, 1],
                        f32_elem,
                        30,
                    )),
                    sign_codebook: PlainTensor::from_handle(self.uniform(
                        vec![1usize << bits],
                        f32_elem,
                        31,
                    )),
                });
                CacheInputs::Packed(Box::new(PackedAttentionCache::new(
                    key,
                    value,
                    KvBitWidths {
                        key_bits: bits,
                        value_bits: bits,
                    },
                    fixup,
                )))
            }
        };

        AttentionInputs {
            query,
            cache,
            lengths,
            out,
        }
    }

    fn execute(&self, input: Self::Input) -> Result<(), String> {
        let scoring = AttentionScoring {
            visibility: self.spec.visibility,
            scale: ScoreScale::Custom((self.spec.head_dim as f32).sqrt().recip()),
        };
        let query = PlainTensor::from_handle(input.query);
        let lengths = PlainTensor::from_handle(input.lengths);
        let out = PlainTensor::from_handle(input.out);
        let tensors = match input.cache {
            CacheInputs::Dense { key, value } => AttentionTensors::new(
                &self.client,
                query,
                PlainTensor::from_handle(key),
                PlainTensor::from_handle(value),
                lengths,
                scoring,
                out,
            ),
            CacheInputs::Paged { key, value, pages } => AttentionTensors::paged(
                &self.client,
                query,
                PlainTensor::from_handle(key),
                PlainTensor::from_handle(value),
                PlainTensor::from_handle(pages),
                lengths,
                scoring,
                out,
            ),
            CacheInputs::Packed(cache) => {
                AttentionTensors::packed(&self.client, query, *cache, lengths, scoring, out)
            }
        }
        .map_err(|why| format!("{why}"))?;

        let attention = Attention::new(self.strategy);
        let workspace =
            AttentionWorkspace::allocate(&self.client, attention.workspace_bytes(&tensors));
        attention
            .execute(&tensors.with_workspace(workspace))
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
            s.cache.tag(),
            s.dtype.tag(),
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
