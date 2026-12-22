//! A weight whose columns hold two matrices end to end, laid in tile order in pairs as a gated
//! product's gate and up are stored, read by the plain product: every reader reads the weight's
//! own columns.

use cubek_matmul::kernels::{
    CubeShuffleMatmulRoutine, CubeStagedMatmulRoutine, CubeStagedMatmulRoutineSettings,
    CubeStagedTmaStoredMatmulRoutine, PlaneShuffleMatmulRoutine,
};
use cubek_std::layout::ColumnRoles;

use crate::matmul::skip_unless_matrix_instruction;
use crate::tiled::packed::{PackedFormat, PackedProduct, Stored, answered};

/// The weight's depth: eight tiles of the block-scaled step, its strips staggered.
const K_EXTENT: usize = 1024;

/// The weight's columns: two roles of 192, twenty-four strips of eight each.
const N_EXTENT: usize = 384;

/// The rows the block-scaled candidates are held to: a decode step's, a ragged prompt's, a
/// prompt's.
const BLOCK_SCALED_ROWS: [usize; 3] = [1, 33, 128];

/// The rows the few-rows candidates are held to.
const FEW_ROWS: [usize; 2] = [1, 8];

/// The misreads a failure shows, and the characters of each.
const SHOWN_MISREADS: usize = 6;
const SHOWN_CHARS: usize = 2000;

/// Every candidate of the block-scaled list (the staged routine's block-scaled settings and its
/// default, the TMA engine's store's block-scaled settings) and of the few-rows block-scaled list
/// (those, and the shuffles' and the staged routine's packed settings at a decode's rows), on one
/// NVFP4 weight laid alone and laid in pairs, writes the host's product of the weight's own
/// `[k, n]`: a reader that took a stored strip for a logical one would read the other role's
/// columns. A candidate may refuse the paired weight, never misread it.
#[test]
fn the_plain_product_reads_a_paired_weight_as_its_logical_columns() {
    if skip_unless_matrix_instruction() {
        return;
    }
    let activation = Stored::Packed {
        format: PackedFormat::Nvfp4,
        seed: 1,
    };
    let products = |roles, rows: &[usize]| -> Vec<PackedProduct> {
        let weight = Stored::PackedInTiles {
            format: PackedFormat::Nvfp4,
            seed: 2,
            roles,
        };
        rows.iter()
            .map(|&m| {
                PackedProduct::of(activation, weight)
                    .m(m)
                    .n(N_EXTENT)
                    .k(K_EXTENT)
            })
            .collect()
    };
    let mut wrong = Vec::new();
    let mut unread = Vec::new();
    for roles in [ColumnRoles::Single, ColumnRoles::Pairs] {
        let block_scaled = products(roles, &BLOCK_SCALED_ROWS);
        let few_rows = products(roles, &FEW_ROWS);
        let lists = [
            (
                "cube-staged block-scaled",
                answered(
                    CubeStagedMatmulRoutine,
                    |hw| {
                        [
                            CubeStagedMatmulRoutine::block_scaled_settings(hw),
                            vec![CubeStagedMatmulRoutineSettings::DEFAULT],
                        ]
                        .concat()
                    },
                    &block_scaled,
                ),
            ),
            (
                "cube-staged-tma-stored block-scaled",
                answered(
                    CubeStagedTmaStoredMatmulRoutine,
                    CubeStagedTmaStoredMatmulRoutine::block_scaled_settings,
                    &block_scaled,
                ),
            ),
            (
                "plane-shuffle packed",
                answered(
                    PlaneShuffleMatmulRoutine,
                    PlaneShuffleMatmulRoutine::packed_settings,
                    &few_rows,
                ),
            ),
            (
                "cube-shuffle packed",
                answered(
                    CubeShuffleMatmulRoutine,
                    CubeShuffleMatmulRoutine::packed_settings,
                    &few_rows,
                ),
            ),
            (
                "cube-staged one step",
                answered(
                    CubeStagedMatmulRoutine,
                    |_| CubeStagedMatmulRoutine::packed_one_step_settings(),
                    &few_rows,
                ),
            ),
        ];
        let mut matched = 0;
        for (list, answers) in lists {
            println!(
                "{roles:?}, {list}: {} matched, {} wrong, {} refused: {:?}",
                answers.matched,
                answers.wrong.len(),
                answers.refused,
                answers.reasons
            );
            matched += answers.matched;
            wrong.extend(answers.wrong);
            wrong.extend(answers.panicked);
        }
        unread.extend((matched == 0).then_some(roles));
    }
    let shown: Vec<String> = wrong
        .iter()
        .take(SHOWN_MISREADS)
        .map(|case| case.chars().take(SHOWN_CHARS).collect())
        .collect();
    assert!(
        wrong.is_empty(),
        "{} misread, the first:\n{}",
        wrong.len(),
        shown.join("\n")
    );
    assert!(
        unread.is_empty(),
        "no candidate read the weight laid {unread:?}"
    );
}
