//! Whether each described card states what the real one does, and whether the matmul routines
//! answer the same on both. Nothing is launched: admission reads a device's description alone.
//!
//! Each test names one card and fails on any other, so it is run by its own name.

use super::composition::render;
use cubecl::ir::{DeviceProperties, TargetProperties};
use cubek_std::Hardware;
use cubek_std::devices::DescribedCard;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Debug;

#[cfg(feature = "test-hip")]
#[test]
fn the_described_rx_7600_states_what_the_real_card_states() {
    check(DescribedCard::Rx7600, |name, fingerprint| {
        name.ends_with("RX 7600") && fingerprint.contains("gfx1102")
    });
}

#[cfg(feature = "test-hip")]
#[test]
fn the_described_r9700_states_what_the_real_card_states() {
    check(DescribedCard::R9700, |name, fingerprint| {
        name.contains("R9700") && fingerprint.contains("gfx1201")
    });
}

/// Its architecture alone names it: the driver may call an integrated GPU by no model.
#[cfg(feature = "test-hip")]
#[test]
fn the_described_strix_halo_states_what_the_real_card_states() {
    check(DescribedCard::StrixHalo, |_, fingerprint| {
        fingerprint.contains("gfx1151")
    });
}

#[cfg(feature = "test-cuda")]
#[test]
fn the_described_rtx_pro_6000_states_what_the_real_card_states() {
    check(DescribedCard::RtxPro6000, |name, _| {
        name.contains("RTX PRO 6000 Blackwell")
    });
}

#[cfg(feature = "test-cuda")]
#[test]
fn the_described_rtx_3070_laptop_states_what_the_real_card_states() {
    check(DescribedCard::Rtx3070Laptop, |name, _| {
        name.contains("RTX 3070 Laptop")
    });
}

#[cfg(feature = "test-metal")]
#[test]
fn the_described_m2_pro_states_what_the_real_card_states() {
    check(DescribedCard::M2Pro, |name, _| name.ends_with("M2 Pro"));
}

/// Fails with every difference between `card` and the test device, which `is_the_card` must
/// recognize by its name and fingerprint.
fn check(card: DescribedCard, is_the_card: fn(&str, &str) -> bool) {
    let client = cubecl::test_device().client();
    let identity = &client.properties().identity;
    assert!(
        is_the_card(&identity.name, &identity.fingerprint),
        "nothing compared: this test names {}, and the card is {:?} ({})",
        card.name(),
        identity.name,
        identity.fingerprint
    );
    let described = card.to_hardware();

    // The marketing name and the bus address are this machine's.
    let mut properties = client.properties().clone();
    properties.identity.name = described.properties.identity.name.clone();
    properties.identity.physical = described.properties.identity.physical.clone();
    let target = client.target_properties();

    let mut differences = property_differences(&properties, &described.properties);
    differences.extend(target_differences(&target, &described.target));
    differences.extend(admission_differences(
        card,
        &Hardware::from_client(&client),
        &described,
    ));

    assert!(
        differences.is_empty(),
        "{} is not as described, in {} places:\n{}",
        card.name(),
        differences.len(),
        differences.join("\n")
    );
}

/// The entries each side holds alone, under `name`; nothing where both hold the same.
fn set_difference<A: Debug, B: Debug>(
    name: &str,
    real: impl IntoIterator<Item = A>,
    described: impl IntoIterator<Item = B>,
) -> Option<String> {
    let real: BTreeSet<String> = real.into_iter().map(|x| format!("{x:?}")).collect();
    let described: BTreeSet<String> = described.into_iter().map(|x| format!("{x:?}")).collect();
    let alone = |of: &BTreeSet<String>, beside: &BTreeSet<String>| {
        of.difference(beside)
            .cloned()
            .collect::<Vec<_>>()
            .join(", ")
    };
    (real != described).then(|| {
        format!(
            "{name}: the card alone has [{}]; the description alone has [{}]",
            alone(&real, &described),
            alone(&described, &real)
        )
    })
}

fn value_difference<T: PartialEq + Debug>(name: &str, real: &T, described: &T) -> Option<String> {
    (real != described).then(|| format!("{name}: card {real:?}, described {described:?}"))
}

/// Each named field of the two, a collection by the entries one side holds alone.
macro_rules! differences {
    ($real:expr, $described:expr,
     values: [$($($value:ident).+),* $(,)?],
     sets: [$($($set:ident).+),* $(,)?]) => {
        [
            $(value_difference(
                stringify!($($value).+),
                &$real.$($value).+,
                &$described.$($value).+,
            ),)*
            $(set_difference(
                stringify!($($set).+),
                $real.$($set).+.iter(),
                $described.$($set).+.iter(),
            ),)*
        ]
        .into_iter()
        .flatten()
        .collect::<Vec<String>>()
    };
}

fn property_differences(real: &DeviceProperties, described: &DeviceProperties) -> Vec<String> {
    let mut found = differences!(real, described,
    values: [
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
        memory,
        timing_method,
        identity.fingerprint,
        io_width_override,
    ],
    sets: [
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
    ]);
    if found.is_empty() && real != described {
        found.push("properties: they differ in a field this comparison does not name".into());
    }
    found
}

fn target_differences(real: &TargetProperties, described: &TargetProperties) -> Vec<String> {
    let mut found = differences!(real, described,
        values: [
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
        ],
        sets: []);
    if found.is_empty() && real != described {
        found.push("target: they differ in a field this comparison does not name".into());
    }
    found
}

/// The products of [`render`] the matmul routines answer differently on the two, each with both
/// answers.
fn admission_differences(
    card: DescribedCard,
    real: &Hardware,
    described: &Hardware,
) -> Vec<String> {
    let [real, described] = [real, described].map(|hw| {
        let mut out = String::new();
        render(card.name(), hw, &mut out);
        out
    });
    let by_product = |written: &str| -> BTreeMap<String, String> {
        written
            .split("\n\n")
            .filter_map(|block| {
                let (heading, _) = block.split_once('\n')?;
                let product = heading
                    .rsplit_once(" (")
                    .map_or(heading, |(product, _)| product);
                Some((product.to_string(), block.to_string()))
            })
            .collect()
    };
    let [real, described] = [by_product(&real), by_product(&described)];
    let products: BTreeSet<&String> = real.keys().chain(described.keys()).collect();
    products
        .into_iter()
        .filter(|&product| real.get(product) != described.get(product))
        .map(|product| {
            let answer = |of: &BTreeMap<String, String>| {
                of.get(product).map_or("absent", String::as_str).to_string()
            };
            format!(
                "admission of {product}\ncard:\n{}\ndescribed:\n{}",
                answer(&real),
                answer(&described)
            )
        })
        .collect()
}
