//! Key and value sources on a device: the entries no routine reads, and pages and listed blocks
//! against the keys they gather.

use crate::AttentionStrategy;
use crate::kernels::test_support::{attention_into, holding, written, zeros};
use crate::kernels::*;
use core::num::NonZeroUsize;
use cubecl::client::Client;
use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubecl::zspace::Shape;
use cubecl::zspace::metadata::Metadata;
use cubek_std::tensor::PlainTensor;
use cubek_test_utils::{HostData, TestInput, TestOutcome};

/// Three queries of four heads, of head dim eight, over `kv`, seeing every key or under a causal
/// visibility: whether their attention is admitted, or why not.
fn admitted(kv: KvSource, causal: bool) -> Result<(), Decline> {
    let client: Client = cubecl::test_device().client();
    let queries = AttentionQueries::Dense {
        query: zeros(&[1, 4, 3, 8], f32::elem_type_native()),
        lengths: zeros(&[1], u32::elem_type_native()),
    };
    let visibility = AttentionVisibility::new(causal, None, QueryPlacement::Last);
    let scoring = AttentionScoring::standard(visibility);
    attention_into(&client, queries, kv, scoring).map(|_| ())
}

/// A float cache of one sequence's 16 keys of two heads, under `scales`, its keys listed in
/// blocks of `block` positions where it lists them.
fn float_cache(scales: CacheScales, block: Option<usize>) -> KvSource {
    let f32 = f32::elem_type_native();
    let blocks = block.map(|size| KeyBlocks {
        table: zeros(&[1, 2], u32::elem_type_native()),
        position_count: NonZeroUsize::new(size).expect("a block holds a position"),
    });
    KvSource::new(AttentionCache::Float {
        key: zeros(&[1, 2, 16, 8], f32),
        value: zeros(&[1, 2, 16, 8], f32),
        scales,
        blocks,
    })
}

/// Blocks of keys that straddle a page decline before any routine is launched; blocks that tile
/// it are admitted.
#[test]
fn listed_blocks_straddling_a_page_decline() {
    let listed = |size| admitted(float_cache(CacheScales::default(), Some(size)), false);

    assert_eq!(listed(4), Ok(()));
    assert_eq!(listed(3), Err(KEY_BLOCK_SPLITS_A_PAGE));
}

/// Blocks of keys listed under a causal visibility decline before any routine is launched.
#[test]
fn listed_blocks_under_a_causal_visibility_decline() {
    let listed = float_cache(CacheScales::default(), Some(4));

    assert_eq!(admitted(listed, true), Err(INDEXED_VISIBILITY_UNREAD));
}

/// A float cache under per-tensor scales is admitted.
#[test]
fn a_cache_under_per_tensor_scales_is_admitted() {
    let f32 = f32::elem_type_native();
    let scales = CacheScales {
        key: Some(zeros(&[1], f32)),
        value: Some(zeros(&[1], f32)),
    };

    assert_eq!(admitted(float_cache(scales, None), false), Ok(()));
}

/// A packed cache in pages is admitted.
#[test]
fn a_packed_cache_in_pages_is_admitted() {
    let (f32, u32) = (f32::elem_type_native(), u32::elem_type_native());
    let operand = || PackedAttentionOperand {
        words: zeros(&[2, 2, 4, 1], u32),
        norms: zeros(&[2, 2, 4, 1], f32),
        codebook: zeros(&[16], f32),
    };
    let bits = KvBitWidths {
        key_bits: 4,
        value_bits: 4,
    };
    let packed = PackedAttentionCache::new(operand(), operand(), bits, None);
    let paged = KvSource::new(AttentionCache::Packed(packed)).paged(zeros(&[1, 2], u32));

    assert_eq!(admitted(paged, false), Ok(()));
}

/// A table of no entry, over no sequence of a cache in pages, reads as itself, nothing
/// launched to compose it with the pages.
#[test]
fn a_table_of_no_entry_reads_as_itself() {
    let client: Client = cubecl::test_device().client();
    let (f32, u32) = (f32::elem_type_native(), u32::elem_type_native());
    let no_sequence = || zeros(&[1, 2], u32).viewed(Metadata::new([0, 2], [2, 1]));
    let kv = KvSource::new(AttentionCache::Float {
        key: zeros(&[2, 2, 16, 8], f32),
        value: zeros(&[2, 2, 16, 8], f32),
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
/// pools of pages, at the lead of every kernel: two sequences of two key heads a group of two,
/// each listing three blocks of four of its 32 positions, out of order, and attending 12 and 9
/// of them. A kernel that declines the gathered keys on this device is a skip, and a broken one
/// fails.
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
        holding(shape, f32::elem_type_native(), values)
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
    for kernel in AttentionKernel::ALL {
        let strategy = AttentionStrategy::Specific(kernel);
        let run = |kv: KvSource| written(&client, strategy, queries(), kv, scoring);
        let expected = match run(float(gathered(&key), gathered(&value))) {
            Ok(expected) => expected,
            Err(decline) => {
                TestOutcome::refused(&kernel, &decline).enforce();
                continue;
            }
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
            cubek_test_utils::assert_equals_approx(&actual, &expected, 1e-4)
                .as_test_outcome()
                .enforce();
        }
    }
}
