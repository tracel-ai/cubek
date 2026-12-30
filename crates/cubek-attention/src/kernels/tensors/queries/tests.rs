//! Packed queries on a device: their attention against a launch per sequence, and the reads past
//! a buffer's end.

use crate::AttentionStrategy;
use crate::kernels::test_support::{
    assert_past_reads_as_within, holding, random, written, written_with,
};
use crate::kernels::*;
use core::num::NonZeroUsize;
use cubecl::client::Client;
use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubek_std::Hardware;
use cubek_std::tensor::PlainTensor;
use cubek_test_utils::{HostData, HostDataType, TestOutcome, ValidationResult};

const HEAD_COUNT: usize = 4;
const KV_HEAD_COUNT: usize = 2;
const KEY_COUNT: usize = 64;
const HEAD_DIM: usize = 32;
/// Positions a page holds, where a case reads its keys from pools of pages.
const PAGE_KEY_COUNT: usize = 16;

/// Sequences' queries and the keys each attends: sequence `b`'s queries are the last
/// `queries[b]` of its first `lengths[b]` keys.
struct Case {
    name: &'static str,
    queries: &'static [usize],
    lengths: &'static [usize],
    /// Every sequence's length bound as one `[1]` length, at stride zero.
    one_length: bool,
    window: Option<usize>,
    paged: bool,
    /// The extent of a distance bias over the queries, where the case has one.
    distance_extent: Option<usize>,
}

const BASE: Case = Case {
    name: "three sequences",
    queries: &[5, 1, 40],
    lengths: &[12, 7, 48],
    one_length: false,
    window: None,
    paged: false,
    distance_extent: None,
};

/// Positions a distance bias reaches back over in the cases that have one: fewer than the longest
/// sequence's queries, so some of its distances run past the extent.
const DISTANCE_EXTENT: usize = 9;

/// The longest spans several boxes of queries, so the shorter sequences' later boxes lie past
/// their runs; a sequence with no queries holds an empty run; one sequence is a run alone;
/// mostly empty sequences stress the compacted packed-queries grid.
const CASES: [Case; 8] = [
    BASE,
    Case {
        name: "a sequence with no queries",
        queries: &[5, 0, 40],
        ..BASE
    },
    Case {
        name: "a sequence whose queries see no key",
        queries: &[5, 3, 40],
        lengths: &[12, 0, 48],
        ..BASE
    },
    Case {
        name: "mostly empty sequences with riding decode",
        queries: &[0, 0, 40, 0, 0, 0, 1, 0, 0, 0, 0, 0, 5, 0, 0, 0],
        lengths: &[0, 0, 48, 0, 0, 0, 16, 0, 0, 0, 0, 0, 12, 0, 0, 0],
        ..BASE
    },
    Case {
        name: "one sequence",
        queries: &[40],
        lengths: &[48],
        ..BASE
    },
    Case {
        name: "one length for every sequence",
        queries: &[5, 1, 40],
        lengths: &[48, 48, 48],
        one_length: true,
        ..BASE
    },
    Case {
        name: "a window",
        window: Some(8),
        ..BASE
    },
    Case {
        name: "keys in pages",
        paged: true,
        ..BASE
    },
];

/// The cube routines, the only ones that read packed queries, write each sequence's queries
/// as one launch of that sequence alone does, under the causal mask placed at the sequence's
/// own length, in every case.
#[test]
fn packed_queries_match_a_launch_per_sequence() {
    let failures = failures_of(&CASES);
    assert!(failures.is_empty(), "{failures:#?}");
}

/// The same under a distance bias laid over the packed queries as `[Σ q, h, extent]`: each run
/// reads the rows of its own queries, which the launch of its sequence alone reads as
/// `[1, h, q, extent]`.
#[test]
fn packed_queries_with_a_distance_bias_match_a_launch_per_sequence() {
    let failures = failures_of(&CASES.map(|case| Case {
        distance_extent: Some(DISTANCE_EXTENT),
        ..case
    }));
    assert!(failures.is_empty(), "{failures:#?}");
}

/// What each cube routine writes for `cases` that differs from a launch per sequence.
fn failures_of(cases: &[Case]) -> Vec<String> {
    let last_first = CubeStagedAttentionRoutineSettings {
        queries: QueryOrder::LastFirst,
        ..CubeStagedAttentionRoutineSettings::DEFAULT
    };
    let hypercube_multi_query = HypercubeLastArrivalShuffleAttentionRoutineSettings {
        microkernel: cubek_microkernel::dual_contract::hypercube::HypercubeUnstagedDualContractMicrokernelSettings {
            cube: cubek_microkernel::dual_contract::cube::CubeUnstagedDualContractMicrokernelSettings {
                plane: cubek_microkernel::dual_contract::plane::PlaneShuffleDualContractMicrokernelSettings {
                    seq_q: NonZeroUsize::new(4).unwrap(),
                    units_per_key: NonZeroUsize::new(32).unwrap(),
                    keys_in_flight: NonZeroUsize::new(2).unwrap(),
                },
                planes_along_keys: NonZeroUsize::new(2).unwrap(),
                ..cubek_microkernel::dual_contract::cube::CubeUnstagedDualContractMicrokernelSettings::DEFAULT
            },
        },
        cubes_along_keys: NonZeroUsize::new(4).unwrap(),
    };
    let launches = [
        (
            "cube staged",
            AttentionStrategy::Specific(AttentionKernel::CubeStaged),
        ),
        (
            "cube staged last-first",
            AttentionStrategy::Configured(last_first.into()),
        ),
        (
            "cube staged registers",
            AttentionStrategy::Specific(AttentionKernel::CubeStagedRegisters),
        ),
        (
            "cube shuffle",
            AttentionStrategy::Specific(AttentionKernel::CubeShuffle),
        ),
        (
            "hypercube last arrival shuffle",
            AttentionStrategy::Specific(AttentionKernel::HypercubeLastArrivalShuffle),
        ),
        (
            "hypercube last arrival shuffle multi-query",
            AttentionStrategy::Configured(AttentionRoutineSettings::HypercubeLastArrivalShuffle(
                hypercube_multi_query,
            )),
        ),
    ];
    cases
        .iter()
        .flat_map(|case| {
            launches
                .iter()
                .filter_map(move |(name, strategy)| check(case, name, *strategy))
        })
        .collect()
}

/// Whether `got` is further from `want` than a rounding of an `f16` operand explains; a NaN always
/// is.
fn differs(got: f32, want: f32) -> bool {
    got.is_nan() || (got - want).abs() > 5e-3 * (1. + want.abs())
}

/// What `strategy` writes, its output and its logsumexp `[b, h, q]` or `[Σ q, h]`, or `None` where
/// it declines on this device, which reports a skip. A broken launch fails.
fn lead(
    strategy: AttentionStrategy,
    client: &Client,
    queries: AttentionQueries,
    kv: KvSource,
    scoring: AttentionScoring,
    distance_bias: Option<PlainTensor>,
) -> Option<(HostData, HostData)> {
    // The query's shape without its head dim: `[b, h, q]` or `[Σ q, h]`.
    let (AttentionQueries::Dense { query, .. } | AttentionQueries::Packed { query, .. }) = &queries;
    let lse_shape = query.shape().as_slice()[..query.shape().rank() - 1].to_vec();
    let (lse_handle, lse) =
        PlainTensor::empty_contiguous(client, lse_shape.into(), f32::elem_type_native());
    let attach = |tensors: AttentionTensors| {
        let tensors = tensors
            .with_logsumexp(lse)
            .expect("a float cache's attention writes its logsumexp");
        match distance_bias {
            Some(table) => tensors
                .with_distance_bias(table)
                .expect("the table is a row of distances a query"),
            None => tensors,
        }
    };
    let out = written_with(client, strategy, queries, kv, scoring, attach)
        .inspect_err(|decline| TestOutcome::refused(&strategy, decline).enforce())
        .ok()?;
    let lse = HostData::from_tensor_handle(client, lse_handle, HostDataType::F32);
    Some((out, lse))
}

/// Where `launch` writes another value for `case`'s packed queries than for a launch per
/// sequence, the first such value.
fn check(case: &Case, name: &str, strategy: AttentionStrategy) -> Option<String> {
    let client: Client = cubecl::test_device().client();
    let (f16, u32) = (half::f16::elem_type_native(), u32::elem_type_native());
    // Values a few hundredths apart, so the softmax weighs every key differently.
    let values = |seed: usize, count: usize| -> Vec<f32> {
        (0..count)
            .map(|i| (((i * 7919 + seed * 104_729) % 97) as f32 - 48.) / 64.)
            .collect()
    };
    let scoring = AttentionScoring::standard(AttentionVisibility::new(
        true,
        case.window.and_then(NonZeroUsize::new),
        QueryPlacement::Last,
    ));
    let sequences = case.queries.len();
    let per_key = KV_HEAD_COUNT * KEY_COUNT * HEAD_DIM;
    let per_query = HEAD_COUNT * HEAD_DIM;
    let total: usize = case.queries.iter().sum();
    let (queries, keys, cached_values) = (
        values(1, total * per_query),
        values(2, sequences * per_key),
        values(3, sequences * per_key),
    );
    // `[b, kv, s, d]` from `[b, kv, s, d]` values, or the same keys in pools of pages, each
    // sequence's pages in order, read through a table of their own.
    let cache = |key: &[f32], value: &[f32], count: usize| {
        if !case.paged {
            let shape = [count, KV_HEAD_COUNT, KEY_COUNT, HEAD_DIM];
            return KvSource::new(AttentionCache::float(
                holding(&shape, f16, key.to_vec()),
                holding(&shape, f16, value.to_vec()),
            ));
        }
        let per_sequence = KEY_COUNT / PAGE_KEY_COUNT;
        let pooled = |values: &[f32]| -> Vec<f32> {
            let mut pool = Vec::with_capacity(values.len());
            for page in 0..count * per_sequence {
                let (sequence, first) = (page / per_sequence, page % per_sequence * PAGE_KEY_COUNT);
                for head in 0..KV_HEAD_COUNT {
                    for position in first..first + PAGE_KEY_COUNT {
                        let at =
                            ((sequence * KV_HEAD_COUNT + head) * KEY_COUNT + position) * HEAD_DIM;
                        pool.extend_from_slice(&values[at..at + HEAD_DIM]);
                    }
                }
            }
            pool
        };
        let shape = [
            count * per_sequence,
            KV_HEAD_COUNT,
            PAGE_KEY_COUNT,
            HEAD_DIM,
        ];
        let table: Vec<f32> = (0..count * per_sequence).map(|page| page as f32).collect();
        KvSource::new(AttentionCache::float(
            holding(&shape, f16, pooled(key)),
            holding(&shape, f16, pooled(value)),
        ))
        .paged(holding(&[count, per_sequence], u32, table))
    };
    let lengths = |lengths: &[usize]| {
        let lengths = match case.one_length {
            true => &lengths[..1],
            false => lengths,
        };
        let values = lengths.iter().map(|&length| length as f32).collect();
        holding(&[lengths.len()], u32, values)
    };
    let ends: Vec<f32> = case
        .queries
        .iter()
        .scan(0, |end, &queries| {
            *end += queries;
            Some(*end as f32)
        })
        .collect();
    let packed = AttentionQueries::Packed {
        query: holding(&[total, HEAD_COUNT, HEAD_DIM], f16, queries.clone()),
        ends: holding(&[sequences], u32, ends),
        longest: *case.queries.iter().max().unwrap(),
        lengths: lengths(case.lengths),
    };
    // A cell different from its neighbours' in every dimension, by the packed query it biases.
    let cell = |query: usize, head: usize, distance: usize| {
        ((5 * query + 3 * head + 7 * distance) % 13) as f32 / 4. - 1.5
    };
    let f32 = f32::elem_type_native();
    // The rows `[1, h, q, extent]` of the sequence whose queries are the `count` packed ones from
    // `first`.
    let own_table = |first: usize, count: usize| {
        case.distance_extent.map(|extent| {
            let mut cells = Vec::with_capacity(HEAD_COUNT * count * extent);
            for head in 0..HEAD_COUNT {
                for query in first..first + count {
                    cells.extend((0..extent).map(|d| cell(query, head, d)));
                }
            }
            holding(&[1, HEAD_COUNT, count, extent], f32, cells)
        })
    };
    let packed_table = case.distance_extent.map(|extent| {
        let mut cells = Vec::with_capacity(total * HEAD_COUNT * extent);
        for query in 0..total {
            for head in 0..HEAD_COUNT {
                cells.extend((0..extent).map(|d| cell(query, head, d)));
            }
        }
        holding(&[total, HEAD_COUNT, extent], f32, cells)
    });
    let (packed, packed_lse) = lead(
        strategy,
        &client,
        packed,
        cache(&keys, &cached_values, sequences),
        scoring,
        packed_table,
    )?;

    let mut start = 0;
    for (sequence, &count) in case.queries.iter().enumerate() {
        // A sequence with no queries writes nothing to compare.
        if count == 0 {
            continue;
        }
        // The sequence's queries `[1, h, q, d]` from its run of `[Σ q, h, d]`.
        let mut own = Vec::with_capacity(count * per_query);
        for head in 0..HEAD_COUNT {
            for query in 0..count {
                let at = ((start + query) * HEAD_COUNT + head) * HEAD_DIM;
                own.extend_from_slice(&queries[at..at + HEAD_DIM]);
            }
        }
        let own_keys = |all: &[f32]| all[sequence * per_key..(sequence + 1) * per_key].to_vec();
        let dense = AttentionQueries::Dense {
            query: holding(&[1, HEAD_COUNT, count, HEAD_DIM], f16, own),
            lengths: lengths(&case.lengths[sequence..=sequence]),
        };
        let kv = cache(&own_keys(&keys), &own_keys(&cached_values), 1);
        let table = own_table(start, count);
        let (dense, dense_lse) = lead(strategy, &client, dense, kv, scoring, table)
            .expect("what reads packed queries reads dense ones");
        for query in 0..count {
            for head in 0..HEAD_COUNT {
                let (want, got) = (
                    dense_lse.get_f32(&[0, head, query]),
                    packed_lse.get_f32(&[start + query, head]),
                );
                // A query that sees no key holds the minimum value, never a NaN or an infinity.
                let unseen = case.lengths[sequence] == 0 && !(got.is_finite() && got < -1e30);
                if unseen || differs(got, want) {
                    return Some(format!(
                        "{}, {name}: sequence {sequence} query {query} head {head} logsumexp: \
                         {got}, expected {want}",
                        case.name
                    ));
                }
                for c in 0..HEAD_DIM {
                    let want = dense.get_f32(&[0, query, head, c]);
                    let got = packed.get_f32(&[start + query, head, c]);
                    if differs(got, want) {
                        return Some(format!(
                            "{}, {name}: sequence {sequence} query {query} head {head} \
                             [{c}]: {got}, expected {want}",
                            case.name
                        ));
                    }
                }
            }
        }
        start += count;
    }
    None
}

/// Many sequences of one query at Devstral Small 2's heads, 32 of 128 over 8 key heads,
/// packed in one launch, write what the same sequences laid out as a batch do. The packed
/// query and output, viewed once per sequence with the batch at stride zero, are `2^36`
/// values as their logical shapes count them, past a `u32` whatever the width they are bound
/// at, against `2^24` in their buffers: the launch counts what the buffers hold.
#[test]
fn many_packed_sequences_match_a_batch() {
    const SEQUENCE_COUNT: usize = 4096;
    const HEAD_COUNT: usize = 32;
    const KV_HEAD_COUNT: usize = 8;
    const HEAD_DIM: usize = 128;
    /// Keys a page holds, every sequence's in one page of a pool of `POOL_PAGE_COUNT`.
    const PAGE_KEY_COUNT: usize = 16;
    const POOL_PAGE_COUNT: usize = 4;

    let client: Client = cubecl::test_device().client();
    if let Err(refusal) = Hardware::from_client(&client).plane_dim() {
        let why = format!("no plane on this device: {refusal}");
        return TestOutcome::Validated(ValidationResult::Skipped(why)).enforce();
    }
    let (f16, u32) = (half::f16::elem_type_native(), u32::elem_type_native());
    let values = |seed: usize, count: usize| -> Vec<f32> {
        (0..count)
            .map(|i| (((i * 7919 + seed * 104_729) % 97) as f32 - 48.) / 64.)
            .collect()
    };
    let queries = values(1, SEQUENCE_COUNT * HEAD_COUNT * HEAD_DIM);
    let pool = [POOL_PAGE_COUNT, KV_HEAD_COUNT, PAGE_KEY_COUNT, HEAD_DIM];
    let (keys, cached_values) = (
        values(2, pool.iter().product()),
        values(3, pool.iter().product()),
    );
    let table: Vec<f32> = (0..SEQUENCE_COUNT)
        .map(|b| (b % POOL_PAGE_COUNT) as f32)
        .collect();
    // Each sequence attends a length of its own, so a run read at another sequence's place
    // writes another value.
    let lengths: Vec<f32> = (0..SEQUENCE_COUNT)
        .map(|b| (1 + b % PAGE_KEY_COUNT) as f32)
        .collect();
    let cache = || {
        KvSource::new(AttentionCache::float(
            holding(&pool, f16, keys.clone()),
            holding(&pool, f16, cached_values.clone()),
        ))
        .paged(holding(&[SEQUENCE_COUNT, 1], u32, table.clone()))
    };
    let scoring =
        AttentionScoring::standard(AttentionVisibility::new(true, None, QueryPlacement::Last));
    let ends: Vec<f32> = (1..=SEQUENCE_COUNT).map(|end| end as f32).collect();
    let packed = || AttentionQueries::Packed {
        query: holding(
            &[SEQUENCE_COUNT, HEAD_COUNT, HEAD_DIM],
            f16,
            queries.clone(),
        ),
        ends: holding(&[SEQUENCE_COUNT], u32, ends.clone()),
        longest: 1,
        lengths: holding(&[SEQUENCE_COUNT], u32, lengths.clone()),
    };
    // `[Σ q, h, d]` at one query a sequence is `[b, h, 1, d]` in the same order.
    let batch = || AttentionQueries::Dense {
        query: holding(
            &[SEQUENCE_COUNT, HEAD_COUNT, 1, HEAD_DIM],
            f16,
            queries.clone(),
        ),
        lengths: holding(&[SEQUENCE_COUNT], u32, lengths.clone()),
    };
    let routines = [
        ("cube staged", AttentionKernel::CubeStaged),
        (
            "cube staged registers",
            AttentionKernel::CubeStagedRegisters,
        ),
        ("cube shuffle", AttentionKernel::CubeShuffle),
    ];
    for (name, kernel) in routines {
        let launch = |queries| {
            let strategy = AttentionStrategy::Specific(kernel);
            lead(strategy, &client, queries, cache(), scoring, None)
        };
        let Some((packed, packed_lse)) = launch(packed()) else {
            continue;
        };
        let (batch, batch_lse) =
            launch(batch()).expect("what reads packed queries reads dense ones");
        for sequence in 0..SEQUENCE_COUNT {
            for head in 0..HEAD_COUNT {
                let (want, got) = (
                    batch_lse.get_f32(&[sequence, head, 0]),
                    packed_lse.get_f32(&[sequence, head]),
                );
                assert!(
                    (got - want).abs() <= 5e-3 * (1. + want.abs()),
                    "{name}: sequence {sequence} head {head} logsumexp: {got}, expected {want}"
                );
                for c in 0..HEAD_DIM {
                    let want = batch.get_f32(&[sequence, 0, head, c]);
                    let got = packed.get_f32(&[sequence, head, c]);
                    assert!(
                        (got - want).abs() <= 5e-3 * (1. + want.abs()),
                        "{name}: sequence {sequence} head {head} [{c}]: {got}, expected {want}"
                    );
                }
            }
        }
    }
}

/// A length past the keys attends as a length of the keys there are, on every kernel at its
/// lead: one query seeing every key, and several queries under a causal visibility, which the
/// length places. The key head after another's keys in the
/// buffer is what a read past them would reach.
#[test]
fn a_length_past_the_keys_attends_the_keys() {
    const LENGTH_PAST_THE_KEYS: u32 = 3 * KEY_COUNT as u32;
    let client: Client = cubecl::test_device().client();
    let cache_shape = [1, KV_HEAD_COUNT, KEY_COUNT, HEAD_DIM];
    let cases = [
        (1, AttentionVisibility::All),
        (
            5,
            AttentionVisibility::new(true, None, QueryPlacement::Last),
        ),
    ];
    assert_past_reads_as_within(
        &every_launch(),
        &cases,
        |launch, (queries, visibility), past| {
            let length = match past {
                true => LENGTH_PAST_THE_KEYS,
                false => KEY_COUNT as u32,
            };
            let queries = AttentionQueries::Dense {
                query: random(&[1, HEAD_COUNT, queries, HEAD_DIM], 1),
                lengths: PlainTensor::from_u32s(&client, &[1], &[length]),
            };
            let kv = KvSource::new(AttentionCache::float(
                random(&cache_shape, 2),
                random(&cache_shape, 3),
            ));
            let scoring = AttentionScoring::standard(visibility);
            written(&client, launch, queries, kv, scoring)
        },
    );
}

/// An entry of a page table past the pool reads the pool's last page, on every kernel that
/// reads pages: the same as an entry naming that page.
#[test]
fn a_page_past_the_pool_reads_its_last_page() {
    const POOL_PAGE_COUNT: usize = KEY_COUNT / PAGE_KEY_COUNT;
    const PAGE_PAST_THE_POOL: u32 = 100 * POOL_PAGE_COUNT as u32;
    let client: Client = cubecl::test_device().client();
    let pool_shape = [POOL_PAGE_COUNT, KV_HEAD_COUNT, PAGE_KEY_COUNT, HEAD_DIM];
    let cases = [AttentionVisibility::All];
    assert_past_reads_as_within(&every_launch(), &cases, |launch, visibility, past| {
        let mut table: Vec<u32> = (0..POOL_PAGE_COUNT as u32).collect();
        if past {
            table[POOL_PAGE_COUNT - 1] = PAGE_PAST_THE_POOL;
        }
        let queries = AttentionQueries::Dense {
            query: random(&[1, HEAD_COUNT, 1, HEAD_DIM], 1),
            lengths: PlainTensor::from_u32s(&client, &[1], &[KEY_COUNT as u32]),
        };
        let kv = KvSource::new(AttentionCache::float(
            random(&pool_shape, 2),
            random(&pool_shape, 3),
        ))
        .paged(PlainTensor::from_u32s(
            &client,
            &[1, POOL_PAGE_COUNT],
            &table,
        ));
        let scoring = AttentionScoring::standard(visibility);
        written(&client, launch, queries, kv, scoring)
    });
}

/// A listed block past its sequence's pages lies in its last page, on every kernel that reads
/// listed blocks: the same as the block of that page in range. The sequence's pages are two,
/// so its first would be read were the block not capped.
#[test]
fn a_listed_block_past_the_pages_reads_the_last_page() {
    assert_past_reads_as_within(&every_launch(), &[()], |launch, (), past| {
        let mut blocks: Vec<u32> = (0..BLOCK_COUNT).collect();
        blocks[0] = match past {
            true => 1000 * BLOCK_COUNT + BLOCK_COUNT - 1,
            false => 2 * BLOCK_COUNT - 1,
        };
        launch_listed(launch, &[0, 1], &blocks)
    });
}

/// A page of the table past the pool is its last page, for listed blocks, on every kernel that
/// reads them: the same as a table naming that page.
#[test]
fn a_listed_page_past_the_pool_reads_its_last_page() {
    // The second page's blocks, read through the entry past the pool.
    let blocks: Vec<u32> = (BLOCK_COUNT..2 * BLOCK_COUNT).collect();
    assert_past_reads_as_within(&every_launch(), &[()], |launch, (), past| {
        let page = match past {
            true => 100,
            false => 1,
        };
        launch_listed(launch, &[0, page], &blocks)
    });
}

/// Positions a listed block holds.
const LISTED_BLOCK_KEY_COUNT: usize = 16;
/// Blocks a page of the listed tests holds.
const BLOCK_COUNT: u32 = (KEY_COUNT / LISTED_BLOCK_KEY_COUNT) as u32;

/// `launch` on one query attending the keys `blocks` lists, of a pool of two pages of
/// [`KEY_COUNT`] positions each, through the table `pages`.
fn launch_listed(
    launch: AttentionStrategy,
    pages: &[u32],
    blocks: &[u32],
) -> Result<HostData, Decline> {
    let client: Client = cubecl::test_device().client();
    let pool_shape = [2, KV_HEAD_COUNT, KEY_COUNT, HEAD_DIM];
    let kv = KvSource::new(AttentionCache::Float {
        key: random(&pool_shape, 2),
        value: random(&pool_shape, 3),
        scales: CacheScales::default(),
        blocks: Some(KeyBlocks {
            table: PlainTensor::from_u32s(&client, &[1, blocks.len()], blocks),
            position_count: NonZeroUsize::new(LISTED_BLOCK_KEY_COUNT)
                .expect("a block should hold keys"),
        }),
    })
    .paged(PlainTensor::from_u32s(&client, &[1, pages.len()], pages));
    let queries = AttentionQueries::Dense {
        query: random(&[1, HEAD_COUNT, 1, HEAD_DIM], 1),
        lengths: PlainTensor::from_u32s(&client, &[1], &[KEY_COUNT as u32]),
    };
    let scoring = AttentionScoring::standard(AttentionVisibility::All);
    written(&client, launch, queries, kv, scoring)
}

/// Queries lying end to end whose last end is past their count read and write no query past
/// them, and count no query past them: every query there is is written as under ends that stop
/// at the count, all seeing every key and under a causal visibility the count places, by the
/// cube routines, the only ones that read queries end to end.
#[test]
fn query_ends_past_the_queries_read_the_queries_there_are() {
    const RUNS: [u32; 2] = [3, 2];
    const END_PAST_THE_QUERIES: u32 = 1000;
    let client: Client = cubecl::test_device().client();
    let count = RUNS.iter().sum::<u32>() as usize;
    let cache_shape = [RUNS.len(), KV_HEAD_COUNT, KEY_COUNT, HEAD_DIM];
    let launches = [
        AttentionKernel::CubeStaged,
        AttentionKernel::CubeStagedRegisters,
        AttentionKernel::CubeShuffle,
    ]
    .map(|kernel| (kernel.to_string(), AttentionStrategy::Specific(kernel)));
    let cases = [
        AttentionVisibility::All,
        AttentionVisibility::new(true, None, QueryPlacement::Last),
    ];
    assert_past_reads_as_within(&launches, &cases, |launch, visibility, past| {
        let last = match past {
            true => END_PAST_THE_QUERIES,
            false => count as u32,
        };
        let queries = AttentionQueries::Packed {
            query: random(&[count, HEAD_COUNT, HEAD_DIM], 1),
            ends: PlainTensor::from_u32s(&client, &[RUNS.len()], &[RUNS[0], last]),
            longest: RUNS[0] as usize,
            lengths: PlainTensor::from_u32s(&client, &[1], &[KEY_COUNT as u32]),
        };
        let kv = KvSource::new(AttentionCache::float(
            random(&cache_shape, 2),
            random(&cache_shape, 3),
        ));
        let scoring = AttentionScoring::standard(visibility);
        written(&client, launch, queries, kv, scoring)
    });
}

/// Every kernel at its lead.
fn every_launch() -> [(String, AttentionStrategy); AttentionKernel::ALL.len()] {
    AttentionKernel::ALL.map(|kernel| (kernel.to_string(), AttentionStrategy::Specific(kernel)))
}
