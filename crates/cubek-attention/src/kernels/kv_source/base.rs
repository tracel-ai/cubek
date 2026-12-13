//! Where an attention reads its keys and values from.

use crate::kernels::{AttentionCacheLayout, PackedAttentionCache};
#[cfg(doc)]
use crate::kernels::{PACKED_CACHE_UNREAD, PACKED_WIDTH_UNREAD};
use core::num::NonZeroUsize;
use cubecl::ir::{ElemType, FloatKind, UIntKind};
use cubecl::tile::launch::Decline;
use cubecl::tile::{TileSpec, TileTensorLaunch};
use cubek_microkernel::attention::{B, S};
use cubek_std::tensor::PlainTensor;

/// What an attention routine declines where the keys read through an index list are hidden from
/// a query by their position: a listed key's position is its slot in the list, not the cache's.
pub const INDEXED_VISIBILITY_UNREAD: Decline = Decline::Unserved {
    why: "keys read through an index list are attended whole: no mask places them by position",
};

/// What an attention routine declines where a listed block of keys would straddle two pages, or
/// the key and value buffers would place the blocks apart.
pub const KEY_BLOCK_SPLITS_A_PAGE: Decline = Decline::Unserved {
    why: "a block of listed keys lies in one page, and at the same place of the key and value \
          buffers",
};

/// What an attention routine declines where listed blocks of keys have no place of their own: a
/// buffer of no page or sequence, or one whose positions lie at stride zero.
pub const KEY_BLOCKS_UNPLACED: Decline = Decline::Unserved {
    why: "listed blocks of keys lie in a buffer of at least one page or sequence, its positions \
          apart",
};

/// What an attention declines before preparing anything: float keys and values that are no
/// `[b, kv, s, ·]`, or `[pages, kv, page_size, ·]`, agreeing on all but their last dim.
pub const CACHE_SHAPES_DISAGREE: Decline = Decline::Unserved {
    why: "keys and values are of rank four, and agree on their sequences or pages, key heads and \
          positions",
};

/// What an attention declines before preparing anything: a table of pages or of listed blocks that
/// is no `u32` row a sequence, none empty.
pub const PAGE_TABLE_UNREAD: Decline = Decline::Unserved {
    why: "a page or block table is u32 of rank two, one non-empty row a sequence, over a pool of \
          non-empty pages",
};

/// What an attention declines before preparing anything: a cache of other sequences than the
/// query's.
pub const CACHE_SEQUENCES_DISAGREE: Decline = Decline::Unserved {
    why: "a cache laid out as sequences holds one row a sequence of the query",
};

/// What an attention declines before preparing anything: a cache scale that is not one `f32` over
/// its whole side.
pub const CACHE_SCALE_UNREAD: Decline = Decline::Unserved {
    why: "a cache's scale is one f32 over its whole side",
};

/// The keys and values an attention reads, and where each sequence's positions lie in them.
///
/// Two choices, of which the entry declines the combinations no routine reads
/// ([`AttentionTensors::attention`](crate::kernels::AttentionTensors::attention)):
/// - what is stored, the [`cache`](Self::cache): float keys and values, under their scales and
///   read through the blocks a list names where it says, or a packed cache;
/// - where a position lies, the [`pages`](Self::pages): along each sequence's own positions, or in
///   pools of pages a table names.
///
/// A source only says how a tile of positions `[p, p + T)` of sequence `b` and key head `h` is
/// loaded: the attention gives the same answer wherever the pages break, so neither the pages nor
/// the index list is a dimension of the attention's space.
#[derive(Debug, Clone)]
pub struct KvSource {
    pub cache: AttentionCache,
    /// The `u32` table `[b, pages_per_sequence]` naming each sequence's pages in order: sequence
    /// `b`'s position `s` lies in page `pages[b, s / page_size]`, and the cache's buffers are pools
    /// of pages, `[pages, kv, page_size, ·]`, a packed cache's words, norms and residual lengths
    /// alike. `None` where the buffers are `[b, kv, s, ·]`.
    pub pages: Option<PlainTensor>,
}

/// The one scale each side of a float cache is stored under, over the whole tensor: the keys the
/// attention reads are the stored keys times [`key`](Self::key), its values the stored values
/// times [`value`](Self::value), as an FP8 cache quantized per tensor stores them. The routines
/// read the stored keys and values as they lie and apply each scale once, to the sums it enters.
#[derive(Debug, Clone, Default)]
pub struct CacheScales {
    /// The one-element `f32` tensor every key is multiplied by. `None` where the keys are read as
    /// stored.
    pub key: Option<PlainTensor>,
    /// The one-element `f32` tensor every value is multiplied by. `None` where the values are read
    /// as stored.
    pub value: Option<PlainTensor>,
}

/// The blocks of consecutive positions each sequence reads, in order: its keys are the blocks' keys
/// laid end to end, and its length counts them.
#[derive(Debug, Clone)]
pub struct KeyBlocks {
    /// The `u32` blocks `[b, n]`: sequence `b`'s `j`-th block is the positions
    /// `table[b, j]·p .. (table[b, j] + 1)·p` of its cache, `p` the `position_count`.
    pub table: PlainTensor,
    /// Positions a block holds.
    pub position_count: NonZeroUsize,
}

/// The keys and values an attention stores.
#[derive(Debug, Clone)]
#[expect(
    clippy::large_enum_variant,
    reason = "one per launch, kept by value as the launch's other operands are; both arms are tensors"
)]
pub enum AttentionCache {
    /// Float keys `[·, kv, s, d]` and values `[·, kv, s, dv]`, each side stored under its scale
    /// of `scales`, each sequence reading the blocks `blocks` lists in order, or, where `None`,
    /// every position its length attends.
    Float {
        key: PlainTensor,
        value: PlainTensor,
        scales: CacheScales,
        blocks: Option<KeyBlocks>,
    },
    /// A packed cache, decoded as it is read.
    Packed(PackedAttentionCache),
}

impl AttentionCache {
    /// Float keys and values read as stored, every attended position of them.
    pub fn float(key: PlainTensor, value: PlainTensor) -> Self {
        Self::Float {
            key,
            value,
            scales: CacheScales::default(),
            blocks: None,
        }
    }
}

impl KvSource {
    /// `cache`, laid out `[b, kv, s, ·]`, every attended position read.
    pub fn new(cache: AttentionCache) -> Self {
        Self { cache, pages: None }
    }

    /// The same source, its buffers pools of pages named by `pages` ([`pages`](Self::pages)).
    pub fn paged(self, pages: PlainTensor) -> Self {
        Self {
            pages: Some(pages),
            ..self
        }
    }
}

impl KvSource {
    /// Whether the source's buffers are as it says they lie, whatever the query and the blocks it
    /// lists.
    ///
    /// # Errors
    ///
    /// [`CACHE_SHAPES_DISAGREE`], [`CACHE_SCALE_UNREAD`], [`PACKED_CACHE_UNREAD`],
    /// [`PACKED_WIDTH_UNREAD`] and [`PAGE_TABLE_UNREAD`].
    pub(crate) fn admit(&self) -> Result<(), Decline> {
        match &self.cache {
            AttentionCache::Float {
                key, value, scales, ..
            } => Self::admit_float(key, value, scales)?,
            AttentionCache::Packed(cache) => cache.admit()?,
        }
        match &self.pages {
            Some(pages) => self.admit_pages(pages),
            None => Ok(()),
        }
    }

    /// Whether `key` and `value` agree on all but their last dim, each scale of `scales` one `f32`.
    ///
    /// # Errors
    ///
    /// [`CACHE_SHAPES_DISAGREE`] and [`CACHE_SCALE_UNREAD`].
    fn admit_float(
        key: &PlainTensor,
        value: &PlainTensor,
        scales: &CacheScales,
    ) -> Result<(), Decline> {
        let (key, value) = (key.shape(), value.shape());
        if key.rank() != 4 || value.rank() != 4 || key[..3] != value[..3] {
            return Err(CACHE_SHAPES_DISAGREE);
        }
        for scale in [&scales.key, &scales.value].into_iter().flatten() {
            if scale.elem() != ElemType::Float(FloatKind::F32) || scale.shape().num_elements() != 1
            {
                return Err(CACHE_SCALE_UNREAD);
            }
        }
        Ok(())
    }

    /// Whether `pages` is a table of rank two over the cache's pools: the pool, its pages and the
    /// table's rows not empty.
    ///
    /// # Errors
    ///
    /// [`PAGE_TABLE_UNREAD`].
    fn admit_pages(&self, pages: &PlainTensor) -> Result<(), Decline> {
        let [pool, page_size] = self.rows();
        if pool == 0 || page_size == 0 || pages.shape().rank() != 2 {
            return Err(PAGE_TABLE_UNREAD);
        }
        Self::admit_table(pages, pages.shape()[0])
    }

    /// Whether the source holds one row a sequence of `sequences`: of its buffers, or of the table
    /// that names its pages.
    ///
    /// # Errors
    ///
    /// [`PAGE_TABLE_UNREAD`] and [`CACHE_SEQUENCES_DISAGREE`].
    pub(crate) fn admit_sequences(&self, sequences: usize) -> Result<(), Decline> {
        match &self.pages {
            Some(pages) => Self::admit_table(pages, sequences),
            None if self.rows()[0] == sequences => Ok(()),
            None => Err(CACHE_SEQUENCES_DISAGREE),
        }
    }

    /// Whether `table` is `u32` of rank two, a non-empty row for each of `sequences`.
    ///
    /// # Errors
    ///
    /// [`PAGE_TABLE_UNREAD`].
    pub(crate) fn admit_table(table: &PlainTensor, sequences: usize) -> Result<(), Decline> {
        let shape = table.shape();
        let rows = shape.rank() == 2 && shape[0] == sequences && shape[1] > 0;
        match rows && table.elem() == ElemType::UInt(UIntKind::U32) {
            true => Ok(()),
            false => Err(PAGE_TABLE_UNREAD),
        }
    }

    /// The page table ([`pages`](Self::pages)) bound for a launch, where the cache lies in pages:
    /// keyed by the batch and the keys' positions, it covers the launch, its rows the batch and
    /// its columns the keys.
    pub(crate) fn to_page_table(&self) -> Option<TileTensorLaunch> {
        self.pages.as_ref().map(|pages| {
            TileTensorLaunch::new(
                pages.binding().clone().into_tensor_arg(),
                ElemType::UInt(UIntKind::U32),
                1,
                TileSpec::direct(&[B, S]),
            )
        })
    }

    /// What the cache's buffers hold, `[sequences or pages, positions]`.
    fn rows(&self) -> [usize; 2] {
        let buffer = match &self.cache {
            AttentionCache::Float { key, .. } => key,
            AttentionCache::Packed(cache) => &cache.key.words,
        };
        let shape = buffer.shape();
        [shape[0], shape[2]]
    }

    /// Key heads.
    pub(crate) fn num_kv_heads(&self) -> usize {
        match &self.cache {
            AttentionCache::Float { key, .. } => key.shape()[1],
            AttentionCache::Packed(cache) => cache.key.words.shape()[1],
        }
    }

    /// Keys each sequence holds, attended or not: a pool's are its table's pages.
    pub(crate) fn seq_kv(&self) -> usize {
        let [_, positions] = self.rows();
        match &self.pages {
            Some(pages) => pages.shape()[1] * positions,
            None => positions,
        }
    }

    /// Coordinates of a key as the scores read it: a packed cache's are its codes' head dim, which
    /// a query widened by the QJL fix-up doubles.
    pub(crate) fn key_dim(&self) -> usize {
        match &self.cache {
            AttentionCache::Float { key, .. } => key.shape()[3],
            AttentionCache::Packed(cache) => cache.coords(),
        }
    }

    /// Elements of a value.
    pub(crate) fn val_dim(&self) -> usize {
        match &self.cache {
            AttentionCache::Float { value, .. } => value.shape()[3],
            AttentionCache::Packed(cache) => cache.coords(),
        }
    }

    /// How the keys and values lie, for a source the routines read, listing no blocks. A packed
    /// cache is packed wherever it lies: its pages are its binding's, which reads them through the
    /// table as it decodes ([`PackedAttentionCache::bind`]).
    pub(crate) fn layout(&self) -> AttentionCacheLayout {
        match (&self.cache, &self.pages) {
            (AttentionCache::Packed(cache), _) => AttentionCacheLayout::Packed(cache.layout()),
            (AttentionCache::Float { .. }, None) => AttentionCacheLayout::Sequences,
            (AttentionCache::Float { key, .. }, Some(_)) => AttentionCacheLayout::Pages {
                page_size: key.shape()[2],
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::AttentionStrategy;
    use crate::kernels::test_support::{attention_into, written};
    use crate::kernels::*;
    use core::num::NonZeroUsize;
    use cubecl::client::Client;
    use cubecl::prelude::*;
    use cubecl::zspace::Shape;
    use cubecl::zspace::metadata::Metadata;
    use cubek_std::tensor::PlainTensor;
    use cubek_test_utils::{HostData, TestInput, ValidationResult};

    /// Blocks of keys listed at a causal visibility or straddling a page are each declined by the
    /// one entry, before any routine is launched; the same queries and keys read contiguously, as
    /// listed blocks, or under per-tensor scales, and a packed cache in pages, are admitted.
    #[test]
    fn the_entry_declines_what_no_routine_reads() {
        let client: Client = cubecl::test_device().client();
        let tensor = |shape: &[usize], element: ElemType| {
            PlainTensor::from_handle(
                TestInput::builder(client.clone(), Shape::from(shape.to_vec()))
                    .dtype(element)
                    .zeros()
                    .generate_without_host_data(),
            )
        };
        let (f32, u32) = (f32::elem_type_native(), u32::elem_type_native());
        let lengths = || tensor(&[1], u32);
        let dense = || AttentionQueries::Dense {
            query: tensor(&[1, 4, 3, 8], f32),
            lengths: lengths(),
        };
        let cache = |scales, blocks| {
            KvSource::new(AttentionCache::Float {
                key: tensor(&[1, 2, 16, 8], f32),
                value: tensor(&[1, 2, 16, 8], f32),
                scales,
                blocks,
            })
        };
        let float = || cache(CacheScales::default(), None);
        let listed = |size| {
            let blocks = KeyBlocks {
                table: tensor(&[1, 2], u32),
                position_count: NonZeroUsize::new(size).unwrap(),
            };
            cache(CacheScales::default(), Some(blocks))
        };
        let scoring = AttentionScoring::standard(AttentionVisibility::Attended);
        let attention = |queries, kv| {
            attention_into(&client, queries, kv, scoring)
                .map(|_| ())
                .err()
        };

        assert_eq!(attention(dense(), float()), None);
        assert_eq!(attention(dense(), listed(4)), None);
        assert_eq!(attention(dense(), listed(3)), Some(KEY_BLOCK_SPLITS_A_PAGE));
        let causal = AttentionScoring::standard(AttentionVisibility::Causal {
            queries: QueryPlacement::Last,
        });
        assert_eq!(
            attention_into(&client, dense(), listed(4), causal)
                .map(|_| ())
                .err(),
            Some(INDEXED_VISIBILITY_UNREAD)
        );
        let operand = || PackedAttentionOperand {
            words: tensor(&[2, 2, 4, 1], u32),
            norms: tensor(&[2, 2, 4, 1], f32),
            codebook: tensor(&[16], f32),
        };
        let bits = KvBitWidths {
            key_bits: 4,
            value_bits: 4,
        };
        let packed = PackedAttentionCache::new(operand(), operand(), bits, None);
        let scales = CacheScales {
            key: Some(tensor(&[1], f32)),
            value: Some(tensor(&[1], f32)),
        };
        assert_eq!(attention(dense(), cache(scales, None)), None);
        let paged_packed =
            KvSource::new(AttentionCache::Packed(packed)).paged(tensor(&[1, 2], u32));
        assert_eq!(attention(dense(), paged_packed), None);
    }

    /// A table of no entry, over no sequence of a cache in pages, reads as itself, nothing
    /// launched to compose it with the pages.
    #[test]
    fn a_table_of_no_entry_reads_as_itself() {
        let client: Client = cubecl::test_device().client();
        let tensor = |shape: &[usize], element: ElemType| {
            PlainTensor::from_handle(
                TestInput::builder(client.clone(), Shape::from(shape.to_vec()))
                    .dtype(element)
                    .zeros()
                    .generate_without_host_data(),
            )
        };
        let (f32, u32) = (f32::elem_type_native(), u32::elem_type_native());
        let no_sequence = || tensor(&[1, 2], u32).viewed(Metadata::new([0, 2], [2, 1]));
        let kv = KvSource::new(AttentionCache::Float {
            key: tensor(&[2, 2, 16, 8], f32),
            value: tensor(&[2, 2, 16, 8], f32),
            scales: CacheScales::default(),
            blocks: Some(KeyBlocks {
                table: no_sequence(),
                position_count: NonZeroUsize::new(4).unwrap(),
            }),
        })
        .paged(no_sequence());

        let read = BlockPageReader::new(&client)
            .read(kv, AttentionVisibility::Attended)
            .expect("a table of no entry should read");

        let pages = read
            .pages
            .expect("listed blocks should read through a table");
        assert_eq!(pages.shape(), Shape::from(vec![0, 2]));
    }

    /// Attention over listed blocks of keys reads what attention over the same keys gathered into a
    /// cache of their own reads, from a cache laid out as sequences and from the same cache in
    /// pools of pages, at the lead of every kernel that serves the problem: two sequences of two
    /// key heads a group of two, each listing three blocks of four of its 32 positions, out of
    /// order, and attending 12 and 9 of them.
    #[test]
    fn listed_blocks_read_as_their_keys_gathered() {
        const SEQUENCES: usize = 2;
        const KV: usize = 2;
        const GROUP: usize = 2;
        const DIM: usize = 16;
        const SEQ: usize = 32;
        const PAGE: usize = 8;
        const BLOCK: usize = 4;
        const LISTED: [[u32; 3]; SEQUENCES] = [[5, 0, 6], [2, 7, 3]];
        // Each sequence's pages of the pool, in order.
        const PAGES: [[u32; SEQ / PAGE]; SEQUENCES] = [[3, 0, 6, 1], [7, 2, 5, 4]];
        let client: Client = cubecl::test_device().client();
        let random = |shape: Vec<usize>, seed| {
            let (_, host) = TestInput::builder(client.clone(), Shape::from(shape))
                .dtype(f32::elem_type_native())
                .uniform(seed, -1.0, 1.0)
                .generate_with_f32_host_data();
            host
        };
        let (key, value) = (
            random(vec![SEQUENCES, KV, SEQ, DIM], 1),
            random(vec![SEQUENCES, KV, SEQ, DIM], 2),
        );
        let query = random(vec![SEQUENCES, KV * GROUP, 1, DIM], 3);
        let laid = |shape: &[usize], at: &dyn Fn(&[usize]) -> f32| {
            let mut values = Vec::new();
            for a in 0..shape[0] {
                for b in 0..shape[1] {
                    for c in 0..shape[2] {
                        for d in 0..shape[3] {
                            values.push(at(&[a, b, c, d]));
                        }
                    }
                }
            }
            PlainTensor::from_handle(
                TestInput::builder(client.clone(), Shape::from(shape.to_vec()))
                    .dtype(f32::elem_type_native())
                    .custom(values)
                    .generate_without_host_data(),
            )
        };
        let listed_slots = LISTED[0].len() * BLOCK;
        let gathered = |host: &HostData| {
            laid(&[SEQUENCES, KV, listed_slots, DIM], &|at| {
                let position = LISTED[at[0]][at[2] / BLOCK] as usize * BLOCK + at[2] % BLOCK;
                host.get_f32(&[at[0], at[1], position, at[3]])
            })
        };
        let contiguous = |host: &HostData| laid(&[SEQUENCES, KV, SEQ, DIM], &|at| host.get_f32(at));
        let pool = |host: &HostData| {
            laid(&[SEQUENCES * SEQ / PAGE, KV, PAGE, DIM], &|at| {
                let (sequence, column) = (0..SEQUENCES)
                    .flat_map(|sequence| (0..SEQ / PAGE).map(move |column| (sequence, column)))
                    .find(|&(sequence, column)| PAGES[sequence][column] as usize == at[0])
                    .expect("every page of the pool is a sequence's");
                host.get_f32(&[sequence, at[1], column * PAGE + at[2], at[3]])
            })
        };
        let u32s = |shape: &[usize], values: &[u32]| PlainTensor::from_u32s(&client, shape, values);
        let lengths = || u32s(&[SEQUENCES], &[12, 9]);
        let listed = || u32s(&[SEQUENCES, LISTED[0].len()], LISTED.as_flattened());
        let block = NonZeroUsize::new(BLOCK).unwrap();
        let queries = || AttentionQueries::Dense {
            query: laid(&[SEQUENCES, KV * GROUP, 1, DIM], &|at| query.get_f32(at)),
            lengths: lengths(),
        };
        let float = |key, value| KvSource::new(AttentionCache::float(key, value));
        let listed_float = |key, value| {
            KvSource::new(AttentionCache::Float {
                key,
                value,
                scales: CacheScales::default(),
                blocks: Some(KeyBlocks {
                    table: listed(),
                    position_count: block,
                }),
            })
        };
        let scoring = AttentionScoring::standard(AttentionVisibility::Attended);
        let mut served = Vec::new();
        for kernel in AttentionKernel::ALL {
            let strategy = AttentionStrategy::Specific(kernel);
            let run = |kv: KvSource| written(&client, strategy, queries(), kv, scoring);
            let Ok(expected) = run(float(gathered(&key), gathered(&value))) else {
                continue;
            };
            let listed_sources = [
                listed_float(contiguous(&key), contiguous(&value)),
                listed_float(pool(&key), pool(&value))
                    .paged(u32s(&[SEQUENCES, SEQ / PAGE], PAGES.as_flattened())),
            ];
            for source in listed_sources {
                let actual = run(source).unwrap_or_else(|decline| {
                    panic!("{kernel:?} reads the gathered keys, and declines the listed: {decline}")
                });
                let compared = cubek_test_utils::assert_equals_approx(&actual, &expected, 1e-4);
                assert!(
                    matches!(compared, ValidationResult::Pass),
                    "{kernel:?}: {compared:?}"
                );
            }
            served.push(kernel);
        }
        assert!(
            served.contains(&AttentionKernel::Unit),
            "the unit routine serves any problem: {served:?}"
        );
    }
}
