//! Whether the described R9700 accepts and refuses what the real card does. Nothing is launched.

#![cfg(all(feature = "test-hip", feature = "tiled"))]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Debug;

use cubecl::client::Client;
use cubecl::ir::{DeviceProperties, ElemType, FloatKind, TargetProperties};
use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
use cubek_attention::{
    AttentionCandidate, AttentionKey, AttentionKeyElements, AttentionRace, AttentionVisibility,
    QueryDimension, QueryLayout, QueryPlacement, ScoreScale,
};
use cubek_matmul::MatmulElements;
use cubek_matmul::kernels::{
    MatmulBatching, MatmulCandidate, MatmulKey, MatmulRace, OperandKey, OperandKind, OperandLayout,
    TileStrips,
};
use cubek_std::Hardware;
use cubek_std::devices::DescribedCard;
use cubek_std::layout::tile_order::{TileWords, nvfp4_row_scheme, nvfp4_scheme};
use cubek_std::matmul_dimensions::{K, N};

const F16: ElemType = ElemType::Float(FloatKind::F16);
const BF16: ElemType = ElemType::Float(FloatKind::BF16);
const F32: ElemType = ElemType::Float(FloatKind::F32);
const E4M3: ElemType = ElemType::Float(FloatKind::E4M3);

#[test]
fn the_described_r9700_admits_what_the_real_card_admits() {
    let client = cubecl::test_device().client();
    let identity = &client.properties().identity;
    if !identity.name.contains("R9700") || !identity.fingerprint.contains("gfx1201") {
        println!(
            "SKIPPED, nothing compared: the card is {:?} ({}), not an R9700",
            identity.name, identity.fingerprint
        );
        return;
    }
    let real = Hardware::from_client(&client);
    let described = DescribedCard::R9700.to_hardware();

    let properties = compare_properties(&client, &described);
    let matmul = compare_matmul(&real, &described);
    let attention = compare_attention(&real, &described);

    println!(
        "differences: {properties} properties, {matmul} matmul answers, {attention} attention answers"
    );
    assert_eq!((properties, matmul, attention), (0, 0, 0));
}

#[derive(Default)]
struct Differences(Vec<String>);

impl Differences {
    fn value<T: PartialEq + Debug>(&mut self, name: &str, real: T, described: T) {
        if real != described {
            self.0
                .push(format!("{name}: real {real:?}, described {described:?}"));
        }
    }

    fn entries<T: Debug>(
        &mut self,
        name: &str,
        real: impl IntoIterator<Item = T>,
        described: impl IntoIterator<Item = T>,
    ) {
        let real: BTreeSet<String> = real.into_iter().map(|it| format!("{it:?}")).collect();
        let described: BTreeSet<String> =
            described.into_iter().map(|it| format!("{it:?}")).collect();
        if real != described {
            self.0.push(format!(
                "{name}: only real {:?}, only described {:?}",
                real.difference(&described).collect::<Vec<_>>(),
                described.difference(&real).collect::<Vec<_>>(),
            ));
        }
    }
}

fn compare_properties(client: &Client, described: &Hardware) -> usize {
    let real: &DeviceProperties = client.properties();
    let real_target: &TargetProperties = client.target_properties();
    let card: &DeviceProperties = &described.properties;
    let card_target: &TargetProperties = &described.target;
    let mut found = Differences::default();

    macro_rules! values {
        ($real:expr, $card:expr, $($($field:ident).+),+ $(,)?) => {$(
            found.value(
                [$(stringify!($field)),+].join(".").as_str(),
                &$real.$($field).+,
                &$card.$($field).+,
            );
        )+};
    }
    macro_rules! sets {
        ($($($field:ident).+),+ $(,)?) => {$(
            found.entries(
                [$(stringify!($field)),+].join(".").as_str(),
                real.$($field).+.iter(),
                card.$($field).+.iter(),
            );
        )+};
    }

    values!(
        real,
        card,
        features.cube_cluster,
        features.memory_reinterpret,
        features.alignment,
        features.copy_async,
        features.device_memory_scope,
        features.unaligned_io,
        features.narrow_bindings,
        features.host_memory_import,
        features.file_memory_import,
        features.matmul.cube_mma_in_place,
        features.matmul.cmma_tensor_addressing,
        features.matmul.cmma_accumulator_cast,
        memory.max_page_size,
        memory.alignment,
        hardware.load_width,
        hardware.vector_register_count,
        hardware.max_unit_register_count,
        hardware.plane_size_min,
        hardware.plane_size_max,
        hardware.max_bindings,
        hardware.max_shared_memory_size,
        hardware.max_cube_count,
        hardware.max_units_per_cube,
        hardware.max_cube_dim,
        hardware.num_streaming_multiprocessors,
        hardware.num_cpu_cores,
        hardware.num_cpu_physical_cores,
        hardware.last_level_cache_size,
        hardware.num_tensor_cores,
        hardware.min_tensor_cores_dim,
        hardware.max_vector_size,
        hardware.cube_mma_reserved_shared_memory,
        timing_method,
        identity.fingerprint,
        io_width_override,
    );
    sets!(
        features.plane,
        features.tma,
        features.emulated_instructions,
        features.types.address,
        features.types.elem,
        features.types.complex,
        features.types.semantic,
        features.types.opaque,
        features.types.atomic,
        features.types.shared_atomic,
        features.types.emulated_conversion,
        features.types.emulated_arithmetic,
        features.matmul.cmma,
        features.matmul.cube_mma,
        features.matmul.mma,
        features.matmul.scaled_mma,
        features.matmul.quantized_mma,
        features.matmul.wgmma,
        features.matmul.ldmatrix,
        features.matmul.stmatrix,
        features.matmul.ldmatrix_forms,
        features.matmul.stmatrix_forms,
    );
    found.value(
        "memory.max_memory",
        real.memory.max_memory(),
        card.memory.max_memory(),
    );
    found.value(
        "memory.max_allocation_size",
        real.memory.max_allocation_size(),
        card.memory.max_allocation_size(),
    );
    values!(
        real_target,
        card_target,
        mma.register_size_bits,
        mma.const_plane_lane_count,
        mma.register_layout_a,
        mma.register_layout_b,
        mma.register_layout_acc,
        mma.register_copy_count_a,
        mma.register_copy_count_b,
        mma.register_copy_count_acc,
        mma.lanes,
        mma.fragment_positions,
        mma.strided_run_read,
    );

    println!(
        "left out, physical identity: identity.name real {:?}, described {:?}",
        real.identity.name, card.identity.name
    );
    println!(
        "left out, physical identity: identity.physical real {:?}, described {:?}",
        real.identity.physical, card.identity.physical
    );

    // Catches a field the lists above do not name.
    let mut masked = real.clone();
    masked.identity.name = card.identity.name.clone();
    masked.identity.physical = card.identity.physical.clone();
    if found.0.is_empty() && (masked != *card || real_target != card_target) {
        found.0.push(format!(
            "unnamed field: real {masked:?}, described {card:?}"
        ));
    }

    for difference in &found.0 {
        println!("property {difference}");
    }
    found.0.len()
}

/// Returns how many answers differ, a candidate listed on one side only among them.
fn compare_answers<Key: Debug, Candidate>(
    list: &str,
    keys: &[Key],
    real: &[Candidate],
    described: &[Candidate],
    name: impl Fn(&Candidate) -> String,
    admit: impl Fn(&Candidate, &Key) -> Result<(), String>,
) -> usize {
    let real_names: Vec<String> = real.iter().map(&name).collect();
    let described_names: Vec<String> = described.iter().map(&name).collect();
    let by_name: BTreeMap<&String, &Candidate> = described_names.iter().zip(described).collect();
    let mut differences = usize::from(real_names != described_names);
    if real_names != described_names {
        println!(
            "{list}: candidate lists differ, only real {:?}, only described {:?}, else in order",
            real_names
                .iter()
                .filter(|name| !described_names.contains(name))
                .collect::<BTreeSet<_>>(),
            described_names
                .iter()
                .filter(|name| !real_names.contains(name))
                .collect::<BTreeSet<_>>(),
        );
    }
    let twins: Vec<_> = real_names
        .iter()
        .zip(real)
        .filter_map(|(name, candidate)| Some((name, candidate, *by_name.get(name)?)))
        .collect();

    let (mut real_accepted, mut described_accepted, mut unserved) = (0, 0, 0);
    for key in keys {
        let answers: Vec<_> = twins
            .iter()
            .map(|&(name, candidate, twin)| (name, admit(candidate, key), admit(twin, key)))
            .collect();
        let accepted = answers
            .iter()
            .filter(|(_, on_real, _)| on_real.is_ok())
            .count();
        real_accepted += accepted;
        unserved += usize::from(accepted == 0);
        described_accepted += answers
            .iter()
            .filter(|(.., on_described)| on_described.is_ok())
            .count();
        for (name, on_real, on_described) in answers
            .iter()
            .filter(|(_, on_real, on_described)| on_real != on_described)
        {
            differences += 1;
            println!("{list}: {key:?}\n  {name}\n  real {on_real:?}\n  described {on_described:?}");
        }
    }
    println!(
        "{list}: {} real and {} described candidates, {} keys ({unserved} no candidate serves), \
         {real_accepted} and {described_accepted} accepted, {differences} differences",
        real.len(),
        described.len(),
        keys.len(),
    );
    differences
}

/// Returns whether a race lists other candidates on the two cards, as one difference. Their
/// answers are compared once, over the whole list.
fn compare_race(race: &str, real: Vec<String>, described: Vec<String>) -> usize {
    let same = real == described;
    println!(
        "{race}: {} real and {} described candidates, same list: {same}",
        real.len(),
        described.len()
    );
    usize::from(!same)
}

fn compare_matmul(real: &Hardware, described: &Hardware) -> usize {
    let keys = matmul_keys();
    let compare = |list: &str, real: &[MatmulCandidate], described: &[MatmulCandidate]| {
        compare_answers(
            list,
            &keys,
            real,
            described,
            |candidate| format!("{:?} {:?}", candidate.settings(), candidate.group()),
            |candidate, key| {
                candidate
                    .admit(key)
                    .map(drop)
                    .map_err(|why| format!("{why:?}"))
            },
        )
    };
    let races = [
        MatmulRace::FewRows,
        MatmulRace::ManyRows,
        MatmulRace::BlockScaled,
        MatmulRace::FewRowsBlockScaled,
    ];
    let whole = compare(
        "matmul",
        &MatmulCandidate::list(real),
        &MatmulCandidate::list(described),
    );
    let raced: usize = races
        .into_iter()
        .map(|race| {
            let names = |hw: &Hardware| -> Vec<String> {
                (MatmulCandidate::list_for(hw, race).iter())
                    .map(|candidate| format!("{:?} {:?}", candidate.settings(), candidate.group()))
                    .collect()
            };
            compare_race(&format!("matmul {race:?}"), names(real), names(described))
        })
        .sum();
    whole + raced
}

fn compare_attention(real: &Hardware, described: &Hardware) -> usize {
    let keys = attention_keys();
    let compare = |list: &str, real: &[AttentionCandidate], described: &[AttentionCandidate]| {
        compare_answers(
            list,
            &keys,
            real,
            described,
            |candidate| format!("{:?}", candidate.settings()),
            |candidate, key| {
                candidate
                    .admit(key)
                    .map(drop)
                    .map_err(|why| format!("{why:?}"))
            },
        )
    };
    let whole = compare(
        "attention",
        &AttentionCandidate::list(real),
        &AttentionCandidate::list(described),
    );
    let raced: usize = [AttentionRace::OneQuery, AttentionRace::ManyQueries]
        .into_iter()
        .map(|race| {
            let names = |hw: &Hardware| -> Vec<String> {
                (AttentionCandidate::list_for(hw, race).iter())
                    .map(|candidate| format!("{:?}", candidate.settings()))
                    .collect()
            };
            compare_race(
                &format!("attention {race:?}"),
                names(real),
                names(described),
            )
        })
        .sum();
    whole + raced
}

/// `(m, n, k, batch)`: decode steps, few rows, prompts and a ragged chunk.
const MATMUL_SHAPES: [(usize, usize, usize, usize); 9] = [
    (1, 4096, 4096, 1),
    (1, 131072, 4096, 1),
    (1, 1024, 4096, 8),
    (8, 4096, 4096, 1),
    (32, 1024, 4096, 1),
    (256, 4096, 4096, 1),
    (2048, 16384, 4096, 1),
    (1024, 1024, 4096, 4),
    (37, 3000, 2880, 1),
];

fn matmul_keys() -> Vec<MatmulKey> {
    let along_k = OperandKey::float(Some(K), MatmulBatching::Shared);
    let along_n = OperandKey::float(Some(N), MatmulBatching::Shared);
    let packed = |scheme| OperandKey {
        kind: OperandKind::Quantized(scheme),
        ..along_k
    };
    let tiled = |operand: OperandKey, tile| OperandKey {
        layout: OperandLayout::Tiles(K, tile, TileWords::RowByRow, TileStrips::BackToBack),
        ..operand
    };
    let blocks_of_32 = |value| {
        QuantScheme::default()
            .with_value(value)
            .with_levels([BlockScale::per_block([32], ScaleDtype::UE8M0)])
            .with_store(QuantStore::PackedU32(0))
    };
    let mxfp4 = packed(blocks_of_32(QuantValue::E2M1));
    let mxfp4_rows = packed(QuantScheme::mxfp4_row_factored());
    let mxfp8 = packed(blocks_of_32(QuantValue::E4M3));
    let nvfp4 = packed(nvfp4_scheme());
    let nvfp4_rows = packed(nvfp4_row_scheme());

    let uniform = MatmulElements::uniform;
    let mut products = Vec::new();
    for elem in [BF16, F16, F32] {
        products.push((uniform(elem), along_k, along_n));
        products.push((uniform(elem), along_k, along_k));
    }
    for rhs in [along_n, along_k] {
        products.push((MatmulElements::new(BF16, E4M3, BF16), along_k, rhs));
    }
    for weight in [nvfp4, nvfp4_rows, mxfp4, mxfp4_rows, mxfp8] {
        products.push((uniform(BF16), along_k, weight));
    }
    for weight in [nvfp4_rows, mxfp4, mxfp8] {
        products.push((uniform(BF16), along_k, tiled(weight, (128, 8))));
    }
    for (activation, weight) in [
        (nvfp4_rows, nvfp4),
        (nvfp4_rows, nvfp4_rows),
        (mxfp4, mxfp4),
        (mxfp8, mxfp8),
        (mxfp8, mxfp4_rows),
    ] {
        products.push((uniform(BF16), activation, weight));
    }
    products.push((
        uniform(BF16),
        tiled(mxfp8, (16, 128)),
        tiled(mxfp8, (128, 8)),
    ));
    let batched = |operand: OperandKey| OperandKey {
        batching: MatmulBatching::Batched,
        ..operand
    };
    products.push((uniform(BF16), batched(along_k), batched(along_n)));

    let mut keys = Vec::new();
    for (elements, lhs, rhs) in products {
        for (m, n, k, batch) in MATMUL_SHAPES {
            for has_workspace in [false, true] {
                let mut key = MatmulKey::dense(elements.out, m, n, k, batch, lhs, rhs);
                key.elements = elements;
                key.has_workspace = has_workspace;
                keys.push(key);
            }
        }
    }
    keys
}

fn attention_keys() -> Vec<AttentionKey> {
    let elements = |query, key, value| AttentionKeyElements { query, key, value };
    let caches = [
        AttentionKeyElements::one(BF16),
        AttentionKeyElements::one(F16),
        AttentionKeyElements::one(F32),
        elements(BF16, E4M3, E4M3),
        elements(BF16, E4M3, BF16),
        elements(BF16, BF16, E4M3),
    ];
    // `(heads, kv heads, head dim)`.
    let heads = [(32, 32, 128), (32, 8, 128), (48, 4, 64)];

    let mut keys = Vec::new();
    for (head_count, kv_head_count, head_dim_count) in heads {
        for query_count in [1, 16, 512] {
            let visibility = AttentionVisibility::new(query_count > 1, None, QueryPlacement::Last);
            let dense = QueryLayout::Dense {
                dimension: QueryDimension::new(query_count, visibility),
            };
            let end_to_end = QueryLayout::EndToEnd { total_count: 2048 };
            for (query_layout, batch_count) in [(dense, 1), (dense, 8), (end_to_end, 8)] {
                for key_count in [512, 4096, 131072] {
                    for elements in caches {
                        for page_size in [None, Some(16), Some(128)] {
                            for has_workspace in [false, true] {
                                keys.push(AttentionKey {
                                    elements,
                                    head_count,
                                    kv_head_count,
                                    head_dim_count,
                                    value_dim_count: head_dim_count,
                                    query_count,
                                    key_count,
                                    batch_count,
                                    visibility,
                                    scale: ScoreScale::Standard,
                                    page_size,
                                    masked: false,
                                    biased: false,
                                    query_layout,
                                    has_workspace,
                                });
                            }
                        }
                    }
                }
            }
        }
    }
    keys
}
