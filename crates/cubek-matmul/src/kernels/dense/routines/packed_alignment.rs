//! The alignment of `k` and of `n` each routine needs to serve a packed product, against the
//! ceilings up to which the tune key keeps a packed product's alignment: two products the key
//! gives one key share every power of two up to the ceilings, so every routine serves both or
//! neither only while what it needs lies within them.

use super::composition::{Format, Preparer, ROWS, every_routine, machines, pairings, product};
use crate::kernels::{MatmulKey, MatmulRoutineProblem};
use cubecl::tile::Dimension;
use cubek_microkernel::matmul::MatmulOperands;
use cubek_std::matmul_dimensions::{K, N};
use cubek_std::{Hardware, devices};

/// The highest power of two a swept extent is aligned to.
const SWEPT_POWER_CEILING: usize = 16;

/// The extent of the dimension a sweep holds: a multiple of every power of two it reaches.
const ALIGNED_EXTENT: usize = 1 << SWEPT_POWER_CEILING;

/// The odd factor of every swept extent, so that `ODD_EXTENT << power` is aligned to exactly
/// `2^power`.
const ODD_EXTENT: usize = 3;

/// A product swept along one dimension: the dimension's name, the key's ceiling for it, and the
/// product at `ODD_EXTENT << power` for every power up to `SWEPT_POWER_CEILING`, where that
/// product holds whole scale blocks.
type Sweep = (&'static str, usize, Vec<Option<MatmulRoutineProblem>>);

/// Every listed setting that serves a packed product at some swept `k` serves one aligned to a
/// power of two the key keeps, and likewise along `n`, on every device.
#[test]
fn every_setting_serves_packed_products_at_an_alignment_the_key_keeps() {
    // Each device sweeps on a thread of its own: one after another, they take about a minute.
    let sweeps: Vec<(usize, usize, Vec<String>)> = std::thread::scope(|scope| {
        let sweeping: Vec<_> = swept_devices()
            .into_iter()
            .map(|(device, hw)| scope.spawn(move || sweep_device(device, &hw)))
            .collect();
        sweeping
            .into_iter()
            .map(|sweep| {
                sweep
                    .join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
            })
            .collect()
    });
    let exercised_count: usize = sweeps.iter().map(|(exercised, ..)| exercised).sum();
    let skipped_count: usize = sweeps.iter().map(|(_, skipped, _)| skipped).sum();
    let past_ceiling: Vec<&str> = sweeps
        .iter()
        .flat_map(|(.., past)| past)
        .map(String::as_str)
        .collect();
    assert!(
        exercised_count > 0,
        "no setting served a swept packed product at the key's ceilings or past them; \
         {skipped_count} (setting, dimension) pairs served neither"
    );
    assert!(
        past_ceiling.is_empty(),
        "{} settings serve a packed product only aligned past the key's ceilings (k {}, n {}):\n{}",
        past_ceiling.len(),
        MatmulKey::MAX_PACKED_K_ALIGN_COUNT,
        MatmulKey::MAX_PACKED_N_ALIGN_COUNT,
        past_ceiling.join("\n")
    );
}

/// Every listed setting on `hw`, `device`, against every packed product swept along `k` and along
/// `n`: how many (setting, dimension) pairs serve the product aligned to the key's ceiling or one
/// past it, how many serve neither, and a line for each pair that serves only past the ceiling.
fn sweep_device(device: &str, hw: &Hardware) -> (usize, usize, Vec<String>) {
    let routines = every_routine(hw, true);
    let mut within_count = 0;
    let mut skipped_count = 0;
    let mut past_ceiling = Vec::new();
    for rows in ROWS {
        for (activation, weight) in pairings() {
            let Some(sweeps) = sweeps(hw, rows, activation, weight) else {
                continue;
            };
            for (routine, settings) in &routines {
                for (setting, prepare) in settings {
                    for (dimension, ceiling, sweep) in &sweeps {
                        match served_alignment(sweep, prepare, *ceiling) {
                            None => skipped_count += 1,
                            Some(None) => within_count += 1,
                            Some(Some(power)) => past_ceiling.push(format!(
                                "{device} · {rows} rows · {} × {}: {routine} {setting} first \
                                 serves {dimension} = {ODD_EXTENT} × 2^{power}",
                                activation.name(),
                                weight.name()
                            )),
                        }
                    }
                }
            }
        }
    }
    (
        within_count + past_ceiling.len(),
        skipped_count,
        past_ceiling,
    )
}

/// Every device fixture as it stands, Blackwell offering the block-scaled and the NVFP4
/// instructions, and every device of the composition record, offering the matrix instructions
/// its vendor's backend registers.
fn swept_devices() -> Vec<(&'static str, Hardware)> {
    let fixtures = [
        ("strix_halo()", devices::strix_halo()),
        ("wgpu_no_subgroups()", devices::wgpu_no_subgroups()),
        ("rdna_range()", devices::rdna_range()),
        ("cdna_wave64()", devices::cdna_wave64()),
        ("m2_pro()", devices::m2_pro()),
        ("h100()", devices::h100()),
        ("rtx_pro_6000()", devices::rtx_pro_6000()),
        ("cpu_12()", devices::cpu_12()),
        (
            "offering_block_scaled(rtx_pro_6000())",
            devices::offering_block_scaled(devices::rtx_pro_6000()),
        ),
        (
            "offering_nvfp4(rtx_pro_6000())",
            devices::offering_nvfp4(devices::rtx_pro_6000()),
        ),
    ];
    fixtures.into_iter().chain(machines()).collect()
}

/// `rows` rows of `activation` against `weight` on `hw`, swept along `k` and along `n`, the other
/// dimension at `ALIGNED_EXTENT`. `None` for a product with no packed input, which the ceilings do
/// not cover.
fn sweeps(hw: &Hardware, rows: usize, activation: Format, weight: Format) -> Option<[Sweep; 2]> {
    let (aligned, _) = product(hw, rows, activation, weight, ALIGNED_EXTENT, ALIGNED_EXTENT);
    if aligned.packings() == MatmulOperands::all(None) {
        return None;
    }
    let sweep = |extents: fn(usize) -> (usize, usize)| -> Vec<Option<MatmulRoutineProblem>> {
        (0..=SWEPT_POWER_CEILING)
            .map(|power| {
                let (k, n) = extents(ODD_EXTENT << power);
                let (problem, _) = product(hw, rows, activation, weight, k, n);
                holds_whole_blocks(&problem, [(K, k), (N, n)]).then_some(problem)
            })
            .collect()
    };
    Some([
        (
            "k",
            MatmulKey::MAX_PACKED_K_ALIGN_COUNT,
            sweep(|k| (k, ALIGNED_EXTENT)),
        ),
        (
            "n",
            MatmulKey::MAX_PACKED_N_ALIGN_COUNT,
            sweep(|n| (ALIGNED_EXTENT, n)),
        ),
    ])
}

/// Whether each of `extents` is a whole number of the blocks every packed input of `problem` is
/// scaled in along it, as a packed tensor's extents are and as the routines assume.
fn holds_whole_blocks(problem: &MatmulRoutineProblem, extents: [(Dimension, usize); 2]) -> bool {
    let packings = problem.packings();
    [packings.lhs, packings.rhs]
        .into_iter()
        .flatten()
        .all(|packing| {
            extents.iter().all(|&(dimension, extent)| {
                packing
                    .operand
                    .scale(dimension)
                    .is_none_or(|block| extent.is_multiple_of(block))
            })
        })
}

/// What `prepare` makes of `sweep`: `Some(None)` where it serves a product aligned to at most
/// `ceiling`, `Some(Some(power))` where it serves one only past it, the first aligned to
/// `2^power`, and `None` where it serves neither the product aligned to `ceiling` nor one aligned
/// past it, so that no ceiling decides what it serves.
fn served_alignment(
    sweep: &[Option<MatmulRoutineProblem>],
    prepare: &Preparer<'_>,
    ceiling: usize,
) -> Option<Option<usize>> {
    let serves = |power: &usize| {
        sweep
            .get(*power)
            .and_then(Option::as_ref)
            .is_some_and(|problem| prepare(problem).is_ok())
    };
    let highest_within = ceiling.ilog2() as usize;
    if serves(&highest_within) {
        return Some(None);
    }
    let first_past = (highest_within + 1..sweep.len()).find(serves)?;
    // The products below the ceiling decide only a setting that serves one past it.
    let within = (0..highest_within).any(|power| serves(&power));
    Some((!within).then_some(first_past))
}
