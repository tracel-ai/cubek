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
    let scoring = AttentionScoring::standard(AttentionVisibility::All);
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
    let scoring = AttentionScoring::standard(AttentionVisibility::All);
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
    let scoring = AttentionScoring::standard(AttentionVisibility::All);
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
    let tensors = attend(&QUERY, &VALUE, one_length())
        .expect("an attention")
        .with_keys_listed();
    let table = zeros(&[1, 4, 3, 5], f32::elem_type_native());

    let declined = tensors.with_distance_bias(table).err();

    assert_eq!(declined, Some(ATTENTION_DISTANCE_BIAS_OVER_LISTED_KEYS));
}

/// The counts of a lookahead over `shape`, all zero.
fn counts(shape: &[usize]) -> PlainTensor {
    zeros(shape, u32::elem_type_native())
}

#[test]
fn a_lookahead_over_the_queries_is_keyed_apart() {
    let looking = attend_causal()
        .with_lookahead(counts(&[1, 3]))
        .expect("a count a query");

    assert_ne!(looking.key_at_depth(12), attend_causal().key_at_depth(12));
}

#[test]
fn a_lookahead_for_one_query_is_not_bound() {
    let decode = || attend(&[1, 4, 1, 8], &VALUE, one_length()).expect("an attention");

    let looking = decode()
        .with_lookahead(counts(&[1, 1]))
        .expect("a count a query");

    assert_eq!(looking.key_at_depth(12), decode().key_at_depth(12));
}

#[test]
fn a_lookahead_of_floats_declines() {
    let floats = zeros(&[1, 3], f32::elem_type_native());

    let declined = attend_causal().with_lookahead(floats).err();

    assert_eq!(declined, Some(ATTENTION_LOOKAHEAD_UNREAD));
}

#[test]
fn a_lookahead_of_other_queries_declines() {
    let declined = attend_causal().with_lookahead(counts(&[1, 2])).err();

    assert_eq!(declined, Some(ATTENTION_LOOKAHEAD_UNREAD));
}

#[test]
fn a_lookahead_over_queries_seeing_every_key_declines() {
    let tensors = attend(&QUERY, &VALUE, one_length()).expect("an attention");
    let shape = [QUERY[0], QUERY[2]];

    let declined = tensors.with_lookahead(counts(&shape)).err();

    assert_eq!(declined, Some(ATTENTION_LOOKAHEAD_UNPLACED));
}

#[test]
fn a_lookahead_over_listed_keys_declines() {
    let declined = attend_causal()
        .with_keys_listed()
        .with_lookahead(counts(&[1, 3]))
        .err();

    assert_eq!(declined, Some(ATTENTION_LOOKAHEAD_OVER_LISTED_KEYS));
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

    let declined = attend_packed_queries(ends, AttentionVisibility::All).err();

    assert_eq!(declined, Some(ATTENTION_QUERIES_UNREAD));
}

#[test]
fn packed_queries_take_no_mask() {
    let ends = zeros(&[2], u32::elem_type_native());
    let tensors = attend_packed_queries(ends, AttentionVisibility::All).expect("an attention");

    let declined = tensors.with_mask(one_length()).err();

    assert_eq!(declined, Some(ATTENTION_MASK_UNREAD));
}

/// A logsumexp of queries end to end is `[Σ q_b, h]`: the dense `[b, h, q]` declines.
#[test]
fn packed_queries_write_a_logsumexp_of_rows_end_to_end() {
    let f32 = f32::elem_type_native();
    let ends = || zeros(&[2], u32::elem_type_native());
    let tensors = || attend_packed_queries(ends(), AttentionVisibility::All).expect("an attention");

    assert!(tensors().with_logsumexp(zeros(&[2, 4], f32)).is_ok());
    assert_eq!(
        tensors().with_logsumexp(zeros(&[2, 4, 2], f32)).err(),
        Some(ATTENTION_LOGSUMEXP_UNWRITTEN)
    );
    let aliased = zeros(&[2, 4], f32).viewed(Metadata::new([2, 4], [1, 1]));
    assert_eq!(
        tensors().with_logsumexp(aliased).err(),
        Some(ATTENTION_OUTPUT_OVERLAPS)
    );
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
            AttentionScoring::standard(AttentionVisibility::All),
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
    let scoring = AttentionScoring::standard(AttentionVisibility::All);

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
        AttentionVisibility::All,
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
    let scoring = AttentionScoring::standard(AttentionVisibility::All);

    let declined = attention_into(&client, queries, kv, scoring).err();

    assert_eq!(declined, Some(ATTENTION_QUERIES_UNREAD));
}

#[test]
fn a_packed_caches_logsumexp_declines() {
    let kv = KvSource::new(AttentionCache::Packed(packed_cache(|_| {})));
    let tensors = attend_over(kv, AttentionVisibility::All).expect("an attention");

    let declined = tensors
        .with_logsumexp(zeros(&[1, 4, 3], f32::elem_type_native()))
        .err();

    assert_eq!(declined, Some(ATTENTION_LOGSUMEXP_UNWRITTEN));
}

/// A packed call is no call a caller races: neither its key nor its work is stated.
#[test]
fn a_packed_call_is_not_keyed() {
    let kv = KvSource::new(AttentionCache::Packed(packed_cache(|_| {})));
    let tensors = attend_over(kv, AttentionVisibility::All).expect("an attention");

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
    let scoring = AttentionScoring::standard(AttentionVisibility::All);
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
        attend_over(kv, AttentionVisibility::All).err(),
        Some(PAGE_TABLE_UNREAD)
    );
}

#[test]
fn a_page_table_of_other_sequences_declines() {
    let kv = float_kv().paged(zeros(&[2, 1], u32::elem_type_native()));

    assert_eq!(
        attend_over(kv, AttentionVisibility::All).err(),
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
        attend_over(kv, AttentionVisibility::All).err(),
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
        attend_over(kv, AttentionVisibility::All).err(),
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
    let scoring = AttentionScoring::standard(AttentionVisibility::All);
    let (tensors, _) = attention_into(&client, queries, kv, scoring)
        .expect("listed blocks within a page, attended whole");

    let key = tensors.key_at_depth(12).expect("a float cache is keyed");
    assert_eq!(key.page_size, Some(4));
}

fn paged_float_attention(
    client: &Client,
    pool_pages: usize,
    batch: usize,
    pages_per_seq: usize,
    page_size: usize,
) -> AttentionTensors {
    let (f32, u32) = (f32::elem_type_native(), u32::elem_type_native());
    let queries = AttentionQueries::Dense {
        query: zeros(&[batch, 4, 1, 8], f32),
        lengths: PlainTensor::from_u32s(client, &[1], &[(pages_per_seq * page_size) as u32]),
    };
    let kv = KvSource::new(AttentionCache::float(
        zeros(&[pool_pages, 2, page_size, 8], f32),
        zeros(&[pool_pages, 2, page_size, 8], f32),
    ))
    .paged(zeros(&[batch, pages_per_seq], u32));
    let scoring = AttentionScoring::standard(AttentionVisibility::All);
    attention_into(client, queries, kv, scoring)
        .expect("paged float attention is admitted")
        .0
}

#[test]
fn page_pool_reports_geometry_for_paged_float_cache() {
    let client: Client = cubecl::test_device().client();
    let tensors = paged_float_attention(&client, 5, 2, 3, 4);

    assert_eq!(
        tensors.page_pool(),
        Some(AttentionPagePool {
            pool_page_count: 5,
            sequence_count: 2,
            sequence_page_count: 3,
            page_position_count: 4,
        })
    );
}

#[test]
fn page_pool_reports_geometry_for_paged_packed_cache() {
    let client: Client = cubecl::test_device().client();
    let (f32, u32) = (f32::elem_type_native(), u32::elem_type_native());
    let operand = || PackedAttentionOperand {
        words: zeros(&[5, 2, 4, 1], u32),
        norms: zeros(&[5, 2, 4, 1], f32),
        codebook: zeros(&[16], f32),
    };
    let cache = PackedAttentionCache::new(
        operand(),
        operand(),
        KvBitWidths {
            key_bits: 4,
            value_bits: 4,
        },
        None,
    );
    let kv = KvSource::new(AttentionCache::Packed(cache)).paged(zeros(&[2, 3], u32));
    let queries = AttentionQueries::Dense {
        query: zeros(&[2, 4, 1, 8], f32),
        lengths: one_length(),
    };
    let scoring = AttentionScoring::standard(AttentionVisibility::All);
    let (tensors, _) =
        attention_into(&client, queries, kv, scoring).expect("paged packed attention is admitted");

    assert_eq!(
        tensors.page_pool(),
        Some(AttentionPagePool {
            pool_page_count: 5,
            sequence_count: 2,
            sequence_page_count: 3,
            page_position_count: 4,
        })
    );
}

#[test]
fn page_pool_is_none_for_sequence_cache() {
    let tensors = attend(&QUERY, &VALUE, one_length()).expect("an attention");

    assert_eq!(tensors.page_pool(), None);
}

#[test]
fn page_pool_is_none_for_listed_keys() {
    let client: Client = cubecl::test_device().client();
    let tensors = paged_float_attention(&client, 5, 2, 3, 4).with_keys_listed();

    assert_eq!(tensors.page_pool(), None);
}

#[test]
fn with_pages_declines_sequence_cache() {
    let tensors = attend(&QUERY, &VALUE, one_length()).expect("an attention");
    let pages = zeros(&[1, 1], u32::elem_type_native());

    assert_eq!(
        tensors.with_pages(pages).err(),
        Some(ATTENTION_CACHE_UNPAGED)
    );
}

#[test]
fn with_pages_declines_listed_keys() {
    let client: Client = cubecl::test_device().client();
    let tensors = paged_float_attention(&client, 5, 2, 3, 4).with_keys_listed();
    let pages = zeros(&[2, 3], u32::elem_type_native());

    assert_eq!(
        tensors.with_pages(pages).err(),
        Some(ATTENTION_PAGES_OVER_LISTED_KEYS)
    );
}

#[test]
fn with_pages_declines_non_u32_table() {
    let client: Client = cubecl::test_device().client();
    let tensors = paged_float_attention(&client, 5, 2, 3, 4);
    let pages = zeros(&[2, 3], f32::elem_type_native());

    assert_eq!(
        tensors.with_pages(pages).err(),
        Some(ATTENTION_PAGES_UNREAD)
    );
}

#[test]
fn with_pages_declines_wrong_rank_or_shape() {
    let client: Client = cubecl::test_device().client();
    let u32 = u32::elem_type_native();
    for bad in [zeros(&[2], u32), zeros(&[3, 3], u32), zeros(&[2, 4], u32)] {
        let tensors = paged_float_attention(&client, 5, 2, 3, 4);
        assert_eq!(tensors.with_pages(bad).err(), Some(ATTENTION_PAGES_UNREAD));
    }
}

#[test]
fn with_pages_accepts_strided_page_table() {
    let client: Client = cubecl::test_device().client();
    let tensors = paged_float_attention(&client, 5, 2, 3, 4);
    let broadcast =
        PlainTensor::from_u32s(&client, &[1], &[1]).viewed(Metadata::new([2, 3], [0, 0]));

    assert!(tensors.with_pages(broadcast).is_ok());
}

#[test]
fn with_pages_replaces_page_table_on_paged_packed_cache() {
    let client: Client = cubecl::test_device().client();
    let (f32, u32) = (f32::elem_type_native(), u32::elem_type_native());
    let operand = || PackedAttentionOperand {
        words: zeros(&[5, 2, 4, 1], u32),
        norms: zeros(&[5, 2, 4, 1], f32),
        codebook: zeros(&[16], f32),
    };
    let cache = PackedAttentionCache::new(
        operand(),
        operand(),
        KvBitWidths {
            key_bits: 4,
            value_bits: 4,
        },
        None,
    );
    let kv = KvSource::new(AttentionCache::Packed(cache)).paged(zeros(&[2, 3], u32));
    let queries = AttentionQueries::Dense {
        query: zeros(&[2, 4, 1, 8], f32),
        lengths: one_length(),
    };
    let scoring = AttentionScoring::standard(AttentionVisibility::All);
    let (tensors, _) =
        attention_into(&client, queries, kv, scoring).expect("paged packed attention is admitted");
    let replacement = PlainTensor::from_u32s(&client, &[2, 3], &[1, 2, 3, 4, 0, 1]);

    let updated = tensors
        .with_pages(replacement)
        .expect("replacement page table is admitted");
    assert_eq!(
        updated.page_pool(),
        Some(AttentionPagePool {
            pool_page_count: 5,
            sequence_count: 2,
            sequence_page_count: 3,
            page_position_count: 4,
        })
    );
}

#[test]
fn with_pages_replaces_page_table_and_preserves_attachments() {
    use crate::{Attention, AttentionStrategy};
    use cubecl::std::tensor::TensorHandle;
    use cubecl::zspace::striding::row_major_contiguous_strides;

    let client: Client = cubecl::test_device().client();
    let f32_elem = f32::elem_type_native();
    let float_tensor = |shape: [usize; 4], values: &[f32]| {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let handle =
            TensorHandle::new_contiguous(shape, client.create_from_slice(&bytes), f32_elem);
        PlainTensor::from_handle(handle)
    };
    let query = float_tensor([1, 1, 1, 4], &[0.0; 4]);
    let key = float_tensor([2, 1, 2, 4], &[0.0; 16]);
    // Page 0 holds 1.0, page 1 holds 5.0; equal scores average the attended page's values.
    let mut value_data = vec![1.0f32; 8];
    value_data.extend([5.0f32; 8]);
    let value = float_tensor([2, 1, 2, 4], &value_data);
    let out = TensorHandle::new_contiguous(
        [1, 1, 1, 4],
        client.create_from_slice(&vec![0u8; 4 * size_of::<f32>()]),
        f32_elem,
    );
    let kv = KvSource::new(AttentionCache::Float {
        key,
        value,
        scales: CacheScales {
            key: Some(PlainTensor::from_handle(TensorHandle::new_contiguous(
                [1],
                client.create_from_slice(&1.0f32.to_ne_bytes()),
                f32_elem,
            ))),
            value: None,
        },
        blocks: None,
    })
    .paged(PlainTensor::from_u32s(&client, &[1, 1], &[0]));
    let queries = AttentionQueries::Dense {
        query,
        lengths: PlainTensor::from_u32s(&client, &[1], &[2]),
    };
    let scoring = AttentionScoring::standard(AttentionVisibility::All);
    let base = AttentionTensors::attention(
        &client,
        queries,
        kv,
        scoring,
        PlainTensor::from_handle(out.clone()),
    )
    .expect("paged attention is admitted")
    .with_logsumexp(PlainTensor::zeros(
        &client,
        &[1, 1, 1],
        row_major_contiguous_strides([1, 1, 1]),
        f32_elem,
    ))
    .expect("logsumexp is admitted")
    .with_mask(PlainTensor::zeros(
        &client,
        &[1, 1, 1, 2],
        row_major_contiguous_strides([1, 1, 1, 2]),
        u32::elem_type_native(),
    ))
    .expect("mask is admitted")
    .with_distance_bias(PlainTensor::zeros(
        &client,
        &[1, 1, 1, 2],
        row_major_contiguous_strides([1, 1, 1, 2]),
        f32_elem,
    ))
    .expect("distance bias is admitted");
    let workspace = AttentionWorkspace::allocate(
        &client,
        Attention::new(AttentionStrategy::Specific(AttentionKernel::Unit)).workspace_bytes(&base),
    );
    let base = base.with_workspace(workspace);
    let expected_problem = base.problem().clone();
    let expected_pool = base.page_pool();
    let expected_key = base.key_at_depth(2).expect("keyed");

    let updated = base
        .with_pages(PlainTensor::from_u32s(&client, &[1, 1], &[1]))
        .expect("replacement page table is admitted");
    assert_eq!(updated.problem(), &expected_problem);
    assert_eq!(updated.page_pool(), expected_pool);
    assert_eq!(updated.key_at_depth(2).expect("keyed"), expected_key);

    Attention::new(AttentionStrategy::Specific(AttentionKernel::Unit))
        .execute(&updated)
        .expect("unit routine executes over replacement page");
    let bytes = client.read_one(out.handle).expect("output reads back");
    let values: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_ne_bytes(*chunk))
        .collect();
    assert_eq!(values, [5.0; 4]);
}

/// An end-to-end attention of two sequences (total 3 queries, longest 2) over four keys of two
/// heads, of head dim eight.
fn packed_query_attention(client: &Client) -> AttentionTensors {
    let f32 = f32::elem_type_native();
    let queries = AttentionQueries::Packed {
        query: zeros(&[3, 4, 8], f32),
        ends: PlainTensor::from_u32s(client, &[2], &[1, 3]),
        longest: 2,
        lengths: PlainTensor::from_u32s(client, &[2], &[4, 4]),
    };
    let kv = KvSource::new(AttentionCache::float(
        zeros(&[2, 2, 4, 8], f32),
        zeros(&[2, 2, 4, 8], f32),
    ));
    let scoring = AttentionScoring::standard(AttentionVisibility::All);
    AttentionTensors::attention(client, queries, kv, scoring, zeros(&[3, 4, 8], f32))
        .expect("packed-query attention is admitted")
}

#[test]
fn with_query_ends_declines_dense_queries() {
    let tensors = attend(&QUERY, &VALUE, one_length()).expect("an attention");
    let ends = zeros(&[1], u32::elem_type_native());

    assert_eq!(
        tensors.with_query_ends(ends).err(),
        Some(ATTENTION_QUERIES_UNREAD)
    );
}

#[test]
fn with_query_ends_declines_non_u32_ends() {
    let client: Client = cubecl::test_device().client();
    let tensors = packed_query_attention(&client);
    let ends = zeros(&[2], f32::elem_type_native());

    assert_eq!(
        tensors.with_query_ends(ends).err(),
        Some(ATTENTION_QUERIES_UNREAD)
    );
}

#[test]
fn with_query_ends_declines_wrong_rank_or_shape() {
    let client: Client = cubecl::test_device().client();
    let u32 = u32::elem_type_native();
    for bad in [zeros(&[1], u32), zeros(&[3], u32), zeros(&[2, 1], u32)] {
        let tensors = packed_query_attention(&client);
        assert_eq!(
            tensors.with_query_ends(bad).err(),
            Some(ATTENTION_QUERIES_UNREAD)
        );
    }
}

#[test]
fn with_query_ends_replaces_ends_and_preserves_problem() {
    let client: Client = cubecl::test_device().client();
    let tensors = packed_query_attention(&client);
    let expected_problem = tensors.problem().clone();
    let replacement = PlainTensor::from_u32s(&client, &[2], &[2, 3]);

    let updated = tensors
        .with_query_ends(replacement)
        .expect("replacement query ends are admitted");
    assert_eq!(updated.problem(), &expected_problem);
}
