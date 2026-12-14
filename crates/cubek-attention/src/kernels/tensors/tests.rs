//! Admission checks that read the caller's buffers on a device.

use crate::kernels::test_support::{attention_into, zeros};
use crate::kernels::*;
use core::num::NonZeroUsize;
use cubecl::client::Client;
use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubecl::zspace::metadata::Metadata;
use cubek_std::tensor::PlainTensor;

/// The attention of one sequence's three queries of four heads over four keys of two heads, of
/// head dim eight, written into `out`, `[1, 3, 4, 8]` at whatever strides it holds.
fn attend_into(client: &Client, out: PlainTensor) -> Result<AttentionTensors, Decline> {
    let f32 = f32::elem_type_native();
    let queries = AttentionQueries::Dense {
        query: zeros(&[1, 4, 3, 8], f32),
        lengths: zeros(&[1], u32::elem_type_native()),
    };
    let kv = KvSource::new(AttentionCache::float(
        zeros(&[1, 2, 4, 8], f32),
        zeros(&[1, 2, 4, 8], f32),
    ));
    let scoring = AttentionScoring::standard(AttentionVisibility::Attended);
    AttentionTensors::attention(client, queries, kv, scoring, out)
}

/// An output whose queries all lie at one address declines; the same output with each query a row
/// of its own is admitted.
#[test]
fn an_output_whose_cells_alias_declines() {
    let client: Client = cubecl::test_device().client();
    let out = zeros(&[1, 3, 4, 8], f32::elem_type_native());
    let aliased = out.viewed(Metadata::new([1, 3, 4, 8], [96, 0, 8, 1]));

    assert_eq!(
        attend_into(&client, aliased).err(),
        Some(ATTENTION_OUTPUT_OVERLAPS)
    );
    assert!(attend_into(&client, out).is_ok());
}

/// A logsumexp whose heads and queries step one value apart declines; a contiguous one is
/// admitted.
#[test]
fn a_logsumexp_whose_cells_alias_declines() {
    let client: Client = cubecl::test_device().client();
    let f32 = f32::elem_type_native();
    let tensors =
        attend_into(&client, zeros(&[1, 3, 4, 8], f32)).expect("the attention is admitted");
    let logsumexp = zeros(&[1, 4, 3], f32);
    let aliased = logsumexp.viewed(Metadata::new([1, 4, 3], [12, 1, 1]));

    assert_eq!(
        tensors.clone().with_logsumexp(aliased).err(),
        Some(ATTENTION_OUTPUT_OVERLAPS)
    );
    assert!(tensors.with_logsumexp(logsumexp).is_ok());
}

/// The shapes of a packed test cache: its keys' words and norms `[rows, 2, 4, 1]`, its values'
/// words and norms their own shapes, and the page table where the cache lies in pages.
struct PackedShapes<'a> {
    pub rows: usize,
    pub value_words: &'a [usize],
    pub value_norms: &'a [usize],
    pub pages: Option<[usize; 2]>,
}

/// The attention of one sequence's three queries of four heads, of head dim eight, over a
/// packed cache of four-bit keys and values of `shapes`.
fn attend_packed(shapes: PackedShapes) -> Option<Decline> {
    let client: Client = cubecl::test_device().client();
    let (f32, u32) = (f32::elem_type_native(), u32::elem_type_native());
    let operand = |words: &[usize], norms: &[usize]| PackedAttentionOperand {
        words: zeros(words, u32),
        norms: zeros(norms, f32),
        codebook: zeros(&[16], f32),
    };
    let rows = shapes.rows;
    let cache = PackedAttentionCache::new(
        operand(&[rows, 2, 4, 1], &[rows, 2, 4, 1]),
        operand(shapes.value_words, shapes.value_norms),
        KvBitWidths {
            key_bits: 4,
            value_bits: 4,
        },
        None,
    );
    let kv = KvSource::new(AttentionCache::Packed(cache));
    // A table of no column is a view of one cell, which no buffer holds empty.
    let kv = match shapes.pages {
        Some(shape) => kv.paged(zeros(&[1, 1], u32).viewed(Metadata::new(shape, [1, 1]))),
        None => kv,
    };
    let queries = AttentionQueries::Dense {
        query: zeros(&[1, 4, 3, 8], f32),
        lengths: zeros(&[1], u32),
    };
    let scoring = AttentionScoring::standard(AttentionVisibility::Attended);
    attention_into(&client, queries, kv, scoring).err()
}

/// Packed buffers that disagree on their positions state no cache.
#[test]
fn packed_buffers_of_other_positions_decline() {
    let declined = attend_packed(PackedShapes {
        rows: 1,
        value_words: &[1, 2, 8, 1],
        value_norms: &[1, 2, 8, 1],
        pages: None,
    });

    assert_eq!(declined, Some(PACKED_CACHE_UNREAD));
}

/// A packed operand's norms of another rank than its words' state no cache.
#[test]
fn packed_norms_not_of_rank_four_decline() {
    let declined = attend_packed(PackedShapes {
        rows: 1,
        value_words: &[1, 2, 4, 1],
        value_norms: &[1, 2, 4],
        pages: None,
    });

    assert_eq!(declined, Some(PACKED_CACHE_UNREAD));
}

/// A packed cache laid out as sequences holds one row a sequence of the query.
#[test]
fn packed_sequences_of_another_batch_than_the_query_decline() {
    let declined = attend_packed(PackedShapes {
        rows: 2,
        value_words: &[2, 2, 4, 1],
        value_norms: &[2, 2, 4, 1],
        pages: None,
    });

    assert_eq!(declined, Some(CACHE_SEQUENCES_DISAGREE));
}

/// A packed cache in pages is read through a table whose rows name pages.
#[test]
fn packed_pages_under_an_empty_table_row_decline() {
    let declined = attend_packed(PackedShapes {
        rows: 2,
        value_words: &[2, 2, 4, 1],
        value_norms: &[2, 2, 4, 1],
        pages: Some([1, 0]),
    });

    assert_eq!(declined, Some(PAGE_TABLE_UNREAD));
}

/// The attention of one sequence's three queries of four heads over four keys of two heads, of
/// head dim eight, float, attending `lengths`.
fn attend(
    query: &[usize],
    value: &[usize],
    lengths: PlainTensor,
) -> Result<AttentionTensors, Decline> {
    let client: Client = cubecl::test_device().client();
    let f32 = f32::elem_type_native();
    let queries = AttentionQueries::Dense {
        query: zeros(query, f32),
        lengths,
    };
    let kv = KvSource::new(AttentionCache::float(
        zeros(&[1, 2, 4, 8], f32),
        zeros(value, f32),
    ));
    let scoring = AttentionScoring::standard(AttentionVisibility::Attended);
    attention_into(&client, queries, kv, scoring).map(|(tensors, _)| tensors)
}

const QUERY: [usize; 4] = [1, 4, 3, 8];
const VALUE: [usize; 4] = [1, 2, 4, 8];

fn one_length() -> PlainTensor {
    zeros(&[1], u32::elem_type_native())
}

#[test]
fn a_query_not_of_rank_four_declines() {
    let declined = attend(&[4, 3, 8], &VALUE, one_length()).err();

    assert_eq!(declined, Some(ATTENTION_QUERIES_UNREAD));
}

#[test]
fn a_query_of_another_head_dim_declines() {
    let declined = attend(&[1, 4, 3, 4], &VALUE, one_length()).err();

    assert_eq!(declined, Some(ATTENTION_QUERIES_UNREAD));
}

#[test]
fn values_of_other_positions_than_the_keys_decline() {
    let declined = attend(&QUERY, &[1, 2, 5, 8], one_length()).err();

    assert_eq!(declined, Some(CACHE_SHAPES_DISAGREE));
}

#[test]
fn a_query_of_another_batch_declines() {
    let declined = attend(&[2, 4, 3, 8], &VALUE, one_length()).err();

    assert_eq!(declined, Some(CACHE_SEQUENCES_DISAGREE));
}

#[test]
fn float_lengths_decline() {
    let lengths = zeros(&[1], f32::elem_type_native());

    let declined = attend(&QUERY, &VALUE, lengths).err();

    assert_eq!(declined, Some(ATTENTION_LENGTHS_UNREAD));
}

#[test]
fn lengths_of_other_sequences_decline() {
    let lengths = zeros(&[3], u32::elem_type_native());

    let declined = attend(&QUERY, &VALUE, lengths).err();

    assert_eq!(declined, Some(ATTENTION_LENGTHS_UNREAD));
}

#[test]
fn a_mask_of_another_shape_than_the_scores_declines() {
    let tensors = attend(&QUERY, &VALUE, one_length()).expect("an attention");
    let mask = zeros(&[1, 4, 4, 3], u32::elem_type_native());

    let declined = tensors.with_mask(mask).err();

    assert_eq!(declined, Some(ATTENTION_MASK_UNREAD));
}

/// The causal attention of one sequence's queries, the queries its last positions.
fn causal() -> AttentionVisibility {
    AttentionVisibility::new(true, None, QueryPlacement::Last)
}

/// The causal attention of one sequence's three queries over float keys and values.
fn attend_causal() -> AttentionTensors {
    attend_over(float_kv(), causal()).expect("the attention is admitted")
}

#[test]
fn a_distance_bias_over_the_scores_heads_and_queries_is_taken() {
    let table = zeros(&[1, 4, 3, 5], f32::elem_type_native());

    assert!(attend_causal().with_distance_bias(table).is_ok());
}

#[test]
fn a_distance_bias_is_keyed_apart() {
    let table = zeros(&[1, 4, 3, 5], f32::elem_type_native());
    let biased = attend_causal()
        .with_distance_bias(table)
        .expect("a table over the scores' heads and queries");

    assert_ne!(biased.key_at_depth(12), attend_causal().key_at_depth(12));
}

#[test]
fn a_distance_bias_of_other_heads_declines() {
    let table = zeros(&[1, 2, 3, 5], f32::elem_type_native());

    let declined = attend_causal().with_distance_bias(table).err();

    assert_eq!(declined, Some(ATTENTION_DISTANCE_BIAS_UNREAD));
}

#[test]
fn a_distance_bias_of_other_queries_declines() {
    let table = zeros(&[1, 4, 2, 5], f32::elem_type_native());

    let declined = attend_causal().with_distance_bias(table).err();

    assert_eq!(declined, Some(ATTENTION_DISTANCE_BIAS_UNREAD));
}

#[test]
fn a_distance_bias_of_no_distance_declines() {
    // A table of no column is a view of one cell, which no buffer holds empty.
    let table = zeros(&[1, 4, 3, 1], f32::elem_type_native())
        .viewed(Metadata::new([1, 4, 3, 0], [3, 1, 1, 1]));

    let declined = attend_causal().with_distance_bias(table).err();

    assert_eq!(declined, Some(ATTENTION_DISTANCE_BIAS_UNREAD));
}

/// Queries end to end are a row of the table each: a table of a batch's queries is another shape.
#[test]
fn a_distance_bias_of_a_batch_over_packed_queries_declines() {
    let ends = zeros(&[2], u32::elem_type_native());
    let tensors = attend_packed_queries(ends, causal()).expect("an attention");
    let table = zeros(&[2, 4, 1, 5], f32::elem_type_native());

    let declined = tensors.with_distance_bias(table).err();

    assert_eq!(declined, Some(ATTENTION_DISTANCE_BIAS_UNREAD));
}

#[test]
fn a_distance_bias_of_integers_declines() {
    let table = zeros(&[1, 4, 3, 5], u32::elem_type_native());

    let declined = attend_causal().with_distance_bias(table).err();

    assert_eq!(declined, Some(ATTENTION_DISTANCE_BIAS_UNREAD));
}

/// Several queries that no causal visibility places among the keys have no distance to them.
#[test]
fn a_distance_bias_over_queries_seeing_every_key_declines() {
    let tensors = attend(&QUERY, &VALUE, one_length()).expect("an attention");
    let table = zeros(&[1, 4, 3, 5], f32::elem_type_native());

    let declined = tensors.with_distance_bias(table).err();

    assert_eq!(declined, Some(ATTENTION_DISTANCE_BIAS_QUERIES_UNPLACED));
}

/// A listed key's position is its slot in the list, which no distance is counted from.
#[test]
fn a_distance_bias_over_listed_keys_declines() {
    let f32 = f32::elem_type_native();
    let kv = KvSource::new(AttentionCache::Float {
        key: zeros(&VALUE, f32),
        value: zeros(&VALUE, f32),
        scales: CacheScales::default(),
        blocks: Some(KeyBlocks {
            table: zeros(&[1, 1], u32::elem_type_native()),
            position_count: NonZeroUsize::MIN,
        }),
    });
    let tensors =
        attend_over(kv, AttentionVisibility::Attended).expect("listed keys, attended whole");
    let table = zeros(&[1, 4, 3, 5], f32);

    let declined = tensors.with_distance_bias(table).err();

    assert_eq!(declined, Some(ATTENTION_DISTANCE_BIAS_OVER_LISTED_KEYS));
}

/// Two sequences' two queries end to end, over their float keys and values.
fn attend_packed_queries(
    ends: PlainTensor,
    visibility: AttentionVisibility,
) -> Result<AttentionTensors, Decline> {
    let client: Client = cubecl::test_device().client();
    let f32 = f32::elem_type_native();
    let queries = AttentionQueries::Packed {
        query: zeros(&[2, 4, 8], f32),
        ends,
        longest: 1,
        lengths: one_length(),
    };
    let kv = KvSource::new(AttentionCache::float(
        zeros(&[2, 2, 4, 8], f32),
        zeros(&[2, 2, 4, 8], f32),
    ));
    let scoring = AttentionScoring::standard(visibility);
    attention_into(&client, queries, kv, scoring).map(|(tensors, _)| tensors)
}

#[test]
fn float_ends_of_packed_queries_decline() {
    let ends = zeros(&[2], f32::elem_type_native());

    let declined = attend_packed_queries(ends, AttentionVisibility::Attended).err();

    assert_eq!(declined, Some(ATTENTION_QUERIES_UNREAD));
}

#[test]
fn packed_queries_take_no_mask() {
    let ends = zeros(&[2], u32::elem_type_native());
    let tensors = attend_packed_queries(ends, AttentionVisibility::Attended).expect("an attention");

    let declined = tensors.with_mask(one_length()).err();

    assert_eq!(declined, Some(ATTENTION_MASK_UNREAD));
}

#[test]
fn packed_queries_write_no_logsumexp() {
    let ends = zeros(&[2], u32::elem_type_native());
    let tensors = attend_packed_queries(ends, AttentionVisibility::Attended).expect("an attention");

    let declined = tensors
        .with_logsumexp(zeros(&[2, 4, 2], f32::elem_type_native()))
        .err();

    assert_eq!(declined, Some(ATTENTION_LOGSUMEXP_UNWRITTEN));
}

/// A logsumexp is `[b, h, q]` in the sum's element.
#[test]
fn a_logsumexp_of_the_wrong_shape_declines() {
    let f32 = f32::elem_type_native();
    for logsumexp in [
        zeros(&[1, 4, 4], f32),
        zeros(&[1, 4, 3], u32::elem_type_native()),
    ] {
        let tensors = attend(&QUERY, &VALUE, one_length()).expect("an attention");

        let declined = tensors.with_logsumexp(logsumexp).err();

        assert_eq!(declined, Some(ATTENTION_LOGSUMEXP_UNWRITTEN));
    }
}

/// An output is `[b, q, h, dv]` at the query's element.
#[test]
fn an_output_of_the_wrong_shape_declines() {
    let client: Client = cubecl::test_device().client();
    let f32 = f32::elem_type_native();
    for out in [
        zeros(&[1, 4, 3, 8], f32),
        zeros(&[1, 3, 4, 8], u32::elem_type_native()),
    ] {
        let declined = AttentionTensors::new(
            &client,
            zeros(&QUERY, f32),
            zeros(&VALUE, f32),
            zeros(&VALUE, f32),
            one_length(),
            AttentionScoring::standard(AttentionVisibility::Attended),
            out,
        )
        .err();

        assert_eq!(declined, Some(ATTENTION_OUTPUT_UNWRITTEN));
    }
}

/// Lengths are one `u32` a sequence, or one for every sequence.
#[test]
fn a_lengths_tensor_not_one_per_sequence_declines() {
    let tensors = attend(&QUERY, &VALUE, one_length()).expect("an attention");

    let declined = tensors
        .with_lengths(zeros(&[2], u32::elem_type_native()))
        .err();

    assert_eq!(declined, Some(ATTENTION_LENGTHS_UNREAD));
}

/// A cache's scale is one `f32`.
#[test]
fn a_scale_per_key_head_declines() {
    let client: Client = cubecl::test_device().client();
    let f32 = f32::elem_type_native();
    let kv = KvSource::new(AttentionCache::Float {
        key: zeros(&[1, 2, 4, 8], f32),
        value: zeros(&VALUE, f32),
        scales: CacheScales {
            key: Some(zeros(&[2], f32)),
            value: None,
        },
        blocks: None,
    });
    let queries = AttentionQueries::Dense {
        query: zeros(&QUERY, f32),
        lengths: one_length(),
    };
    let scoring = AttentionScoring::standard(AttentionVisibility::Attended);

    let declined = attention_into(&client, queries, kv, scoring).err();

    assert_eq!(declined, Some(CACHE_SCALE_UNREAD));
}

/// A value of fewer coordinates than a key's leaves the output's last ones unread.
#[test]
fn packed_values_of_fewer_coordinates_decline() {
    let declined = attend_packed(PackedShapes {
        rows: 1,
        value_words: &[1, 2, 4, 0],
        value_norms: &[1, 2, 4, 1],
        pages: None,
    });

    assert_eq!(declined, Some(PACKED_CACHE_UNREAD));
}

/// A four-bit packed cache of one sequence's four keys of two heads, its value's words and norms
/// as `break_value` leaves them.
fn packed_cache(break_value: impl FnOnce(&mut PackedAttentionOperand)) -> PackedAttentionCache {
    let (f32, u32) = (f32::elem_type_native(), u32::elem_type_native());
    let operand = || PackedAttentionOperand {
        words: zeros(&[1, 2, 4, 1], u32),
        norms: zeros(&[1, 2, 4, 1], f32),
        codebook: zeros(&[16], f32),
    };
    let mut value = operand();
    break_value(&mut value);
    let bits = KvBitWidths {
        key_bits: 4,
        value_bits: 4,
    };
    PackedAttentionCache::new(operand(), value, bits, None)
}

/// The attention of one sequence's queries over `kv`, seeing its keys as `visibility` says.
fn attend_over(kv: KvSource, visibility: AttentionVisibility) -> Result<AttentionTensors, Decline> {
    let client: Client = cubecl::test_device().client();
    let queries = AttentionQueries::Dense {
        query: zeros(&QUERY, f32::elem_type_native()),
        lengths: one_length(),
    };
    let scoring = AttentionScoring::standard(visibility);
    attention_into(&client, queries, kv, scoring).map(|(tensors, _)| tensors)
}

fn declined_packed(cache: PackedAttentionCache) -> Option<Decline> {
    attend_over(
        KvSource::new(AttentionCache::Packed(cache)),
        AttentionVisibility::Attended,
    )
    .err()
}

fn float_kv() -> KvSource {
    let f32 = f32::elem_type_native();
    KvSource::new(AttentionCache::float(
        zeros(&VALUE, f32),
        zeros(&VALUE, f32),
    ))
}

#[test]
fn packed_words_not_u32_decline() {
    let cache = packed_cache(|value| value.words = zeros(&[1, 2, 4, 1], f32::elem_type_native()));

    assert_eq!(declined_packed(cache), Some(PACKED_CACHE_UNREAD));
}

#[test]
fn packed_fields_of_a_row_apart_decline() {
    let cache = packed_cache(|value| {
        let shape = [1, 2, 4, 1];
        value.words =
            zeros(&shape, u32::elem_type_native()).viewed(Metadata::new(shape, [8, 4, 1, 2]));
    });

    assert_eq!(declined_packed(cache), Some(PACKED_CACHE_UNREAD));
}

#[test]
fn packed_norms_not_f32_decline() {
    let cache = packed_cache(|value| value.norms = zeros(&[1, 2, 4, 1], u32::elem_type_native()));

    assert_eq!(declined_packed(cache), Some(PACKED_CACHE_UNREAD));
}

#[test]
fn a_codebook_short_of_its_indices_declines() {
    let cache = packed_cache(|value| value.codebook = zeros(&[15], f32::elem_type_native()));

    assert_eq!(declined_packed(cache), Some(PACKED_CACHE_UNREAD));
}

#[test]
fn a_packed_width_of_three_bits_declines() {
    let cache = PackedAttentionCache {
        bits: KvBitWidths {
            key_bits: 3,
            value_bits: 4,
        },
        ..packed_cache(|_| {})
    };

    assert_eq!(declined_packed(cache), Some(PACKED_WIDTH_UNREAD));
}

#[test]
fn packed_queries_of_another_head_dim_decline() {
    let client: Client = cubecl::test_device().client();
    let queries = AttentionQueries::Dense {
        query: zeros(&[1, 4, 3, 16], f32::elem_type_native()),
        lengths: one_length(),
    };
    let kv = KvSource::new(AttentionCache::Packed(packed_cache(|_| {})));
    let scoring = AttentionScoring::standard(AttentionVisibility::Attended);

    let declined = attention_into(&client, queries, kv, scoring).err();

    assert_eq!(declined, Some(ATTENTION_QUERIES_UNREAD));
}

#[test]
fn a_packed_caches_logsumexp_declines() {
    let kv = KvSource::new(AttentionCache::Packed(packed_cache(|_| {})));
    let tensors = attend_over(kv, AttentionVisibility::Attended).expect("an attention");

    let declined = tensors
        .with_logsumexp(zeros(&[1, 4, 3], f32::elem_type_native()))
        .err();

    assert_eq!(declined, Some(ATTENTION_LOGSUMEXP_UNWRITTEN));
}

/// A packed call is no call a caller races: neither its key nor its work is stated.
#[test]
fn a_packed_call_is_not_keyed() {
    let kv = KvSource::new(AttentionCache::Packed(packed_cache(|_| {})));
    let tensors = attend_over(kv, AttentionVisibility::Attended).expect("an attention");

    assert_eq!(tensors.key_at_depth(3).err(), Some(ATTENTION_PACKED_UNREAD));
    assert_eq!(
        tensors.one_query_work_at_depth(3).err(),
        Some(ATTENTION_PACKED_UNREAD)
    );
}

/// Queries of `2^32` elements, views of one: a head dim at stride zero counts each.
#[test]
fn queries_past_a_u32_decline() {
    let query = zeros(&[1], f32::elem_type_native())
        .viewed(Metadata::new([1, 4, 1 << 27, 8], [1, 1, 1, 1]));
    let client: Client = cubecl::test_device().client();
    let queries = AttentionQueries::Dense {
        query,
        lengths: one_length(),
    };
    let scoring = AttentionScoring::standard(AttentionVisibility::Attended);
    // An output of as many values, viewed over one: the queries decline before it is read.
    let out = zeros(&[1], f32::elem_type_native())
        .viewed(Metadata::new([1, 1 << 27, 4, 8], [0, 0, 0, 0]));

    let declined = AttentionTensors::attention(&client, queries, float_kv(), scoring, out).err();

    assert_eq!(declined, Some(ATTENTION_QUERIES_UNCOUNTED));
}

#[test]
fn a_float_page_table_declines() {
    let kv = float_kv().paged(zeros(&[1, 1], f32::elem_type_native()));

    assert_eq!(
        attend_over(kv, AttentionVisibility::Attended).err(),
        Some(PAGE_TABLE_UNREAD)
    );
}

#[test]
fn a_page_table_of_other_sequences_declines() {
    let kv = float_kv().paged(zeros(&[2, 1], u32::elem_type_native()));

    assert_eq!(
        attend_over(kv, AttentionVisibility::Attended).err(),
        Some(PAGE_TABLE_UNREAD)
    );
}

#[test]
fn a_block_table_of_other_sequences_declines() {
    let f32 = f32::elem_type_native();
    let kv = KvSource::new(AttentionCache::Float {
        key: zeros(&VALUE, f32),
        value: zeros(&VALUE, f32),
        scales: CacheScales::default(),
        blocks: Some(KeyBlocks {
            table: zeros(&[2, 1], u32::elem_type_native()),
            position_count: NonZeroUsize::MIN,
        }),
    });

    assert_eq!(
        attend_over(kv, AttentionVisibility::Attended).err(),
        Some(PAGE_TABLE_UNREAD)
    );
}

/// A key head's positions at stride zero have no block to step.
#[test]
fn listed_blocks_of_repeated_positions_decline() {
    let f32 = f32::elem_type_native();
    let repeated = || {
        let strides = [16, 8, 0, 1];
        zeros(&[1, 2, 1, 8], f32).viewed(Metadata::new(VALUE, strides))
    };
    let kv = KvSource::new(AttentionCache::Float {
        key: repeated(),
        value: repeated(),
        scales: CacheScales::default(),
        blocks: Some(KeyBlocks {
            table: zeros(&[1, 1], u32::elem_type_native()),
            position_count: NonZeroUsize::MIN,
        }),
    });

    assert_eq!(
        attend_over(kv, AttentionVisibility::Attended).err(),
        Some(KEY_BLOCKS_UNPLACED)
    );
}

/// A source listing blocks of keys is keyed as the pages of one block each the routines read,
/// not as the cache it lists them from.
#[test]
fn listed_blocks_are_keyed_as_the_pages_read() {
    let client: Client = cubecl::test_device().client();
    let f32 = f32::elem_type_native();
    let block = NonZeroUsize::new(4).expect("a block holds a position");
    let kv = KvSource::new(AttentionCache::Float {
        key: zeros(&[1, 2, 32, 8], f32),
        value: zeros(&[1, 2, 32, 8], f32),
        scales: CacheScales::default(),
        blocks: Some(KeyBlocks {
            table: PlainTensor::from_u32s(&client, &[1, 3], &[5, 0, 6]),
            position_count: block,
        }),
    });
    let queries = AttentionQueries::Dense {
        query: zeros(&[1, 4, 1, 8], f32),
        lengths: PlainTensor::from_u32s(&client, &[1], &[12]),
    };
    let scoring = AttentionScoring::standard(AttentionVisibility::Attended);
    let (tensors, _) = attention_into(&client, queries, kv, scoring)
        .expect("listed blocks within a page, attended whole");

    let key = tensors.key_at_depth(12).expect("a float cache is keyed");
    assert_eq!(key.page_size, Some(4));
}

#[test]
fn sinks_over_the_heads_and_queries_are_taken() {
    let sinks = zeros(&[1, 4, 3], f32::elem_type_native());

    assert!(attend_causal().with_sinks(sinks).is_ok());
}

/// A logit a head, one cell viewed over the batch and the queries at stride zero.
#[test]
fn sinks_a_head_at_stride_zero_are_taken() {
    let sinks =
        zeros(&[1, 4, 1], f32::elem_type_native()).viewed(Metadata::new([1, 4, 3], [0, 1, 0]));

    assert!(attend_causal().with_sinks(sinks).is_ok());
}

#[test]
fn sinks_of_other_heads_declines() {
    let sinks = zeros(&[1, 2, 3], f32::elem_type_native());

    let declined = attend_causal().with_sinks(sinks).err();

    assert_eq!(declined, Some(ATTENTION_SINKS_UNREAD));
}

#[test]
fn sinks_of_other_queries_declines() {
    let sinks = zeros(&[1, 4, 2], f32::elem_type_native());

    let declined = attend_causal().with_sinks(sinks).err();

    assert_eq!(declined, Some(ATTENTION_SINKS_UNREAD));
}

#[test]
fn sinks_of_another_element_than_the_sum_decline() {
    let sinks = zeros(&[1, 4, 3], half::f16::elem_type_native());

    let declined = attend_causal().with_sinks(sinks).err();

    assert_eq!(declined, Some(ATTENTION_SINKS_UNREAD));
}

/// Queries end to end hold one logit a query of every sequence, `[Σ q_b, h]`.
#[test]
fn sinks_over_packed_queries_are_taken_end_to_end() {
    let ends = zeros(&[2], u32::elem_type_native());
    let tensors = attend_packed_queries(ends, causal()).expect("an attention");

    let sinks = zeros(&[2, 4], f32::elem_type_native());

    assert!(tensors.with_sinks(sinks).is_ok());
}

/// A table of a batch's queries is another shape than one of the queries end to end.
#[test]
fn sinks_of_a_batch_over_packed_queries_decline() {
    let ends = zeros(&[2], u32::elem_type_native());
    let tensors = attend_packed_queries(ends, causal()).expect("an attention");

    let declined = tensors
        .with_sinks(zeros(&[2, 4, 1], f32::elem_type_native()))
        .err();

    assert_eq!(declined, Some(ATTENTION_SINKS_UNREAD));
}
