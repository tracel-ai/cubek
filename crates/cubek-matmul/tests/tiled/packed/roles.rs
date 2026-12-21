//! A weight whose columns hold two matrices end to end, laid in tile order in pairs as a gated
//! product's gate and up are stored, read by the plain product: every reader reads the weight's
//! own columns.

use std::collections::BTreeSet;
use std::panic::{AssertUnwindSafe, catch_unwind};

use cubek_matmul::kernels::{
    CubeShuffleMatmulRoutine, CubeStagedMatmulRoutine, CubeStagedMatmulRoutineSettings,
    CubeStagedTmaStoredMatmulRoutine, MatmulRoutine, PlaneShuffleMatmulRoutine,
};
use cubek_microkernel::matmul::MatmulMicrokernel;
use cubek_std::Hardware;
use cubek_std::layout::ColumnRoles;
use cubek_test_utils::{ScopeChecker, TestOutcome, ValidationResult};

use crate::matmul::{Declines, skip_unless_matrix_instruction};
use crate::tiled::ByRoutine;
use crate::tiled::packed::{PackedFormat, PackedProduct, Stored};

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

/// How a list of candidates answered: those that launched and matched the host's product, those
/// that answered otherwise or panicked, and how many were refused, and why.
#[derive(Default)]
pub(crate) struct Answers {
    pub(crate) matched: usize,
    pub(crate) wrong: Vec<String>,
    pub(crate) refused: usize,
    pub(crate) reasons: BTreeSet<String>,
}

/// `routine` at each of `settings` on each of `products`, each checked against the host's product.
pub(crate) fn answered<R, M, SM>(
    routine: R,
    settings: impl FnOnce(&Hardware) -> Vec<R::Settings>,
    products: &[PackedProduct],
) -> Answers
where
    R: MatmulRoutine<M, SM>,
    M: MatmulMicrokernel,
    R::Settings: Clone,
{
    let checker = ByRoutine::new(routine, Declines::AsItStates);
    let client = cubecl::test_device().client();
    let cases = checker.at(settings(checker.hw()), products);
    let mut answers = Answers::default();
    for case in &cases {
        match catch_unwind(AssertUnwindSafe(|| checker.attempt(&client, case))) {
            Ok(Ok(TestOutcome::Validated(ValidationResult::Pass))) => answers.matched += 1,
            Ok(Ok(outcome)) => answers.wrong.push(format!("{case:?}: {outcome:?}")),
            Ok(Err(why)) if why.is_broken() => {
                answers.wrong.push(format!("{case:?} broken: {why:?}"));
            }
            Ok(Err(why)) => {
                answers.refused += 1;
                answers.reasons.insert(why.to_string());
            }
            Err(panic) => answers.wrong.push(format!(
                "{case:?} panicked: {}",
                panic
                    .downcast_ref::<String>()
                    .map(String::as_str)
                    .or(panic.downcast_ref::<&str>().copied())
                    .unwrap_or("a panic of another payload")
            )),
        }
    }
    answers
}

/// Every candidate of the block-scaled list (the staged routine's block-scaled settings and its
/// default, the TMA engine's store's block-scaled settings) and of the few-rows block-scaled list
/// (those, and the shuffles' and the staged routine's packed settings at a decode's rows), on one
/// NVFP4 weight laid alone and laid in pairs, writes the host's product of the weight's own
/// `[k, n]`: a reader that took a stored strip for a logical one would read the other role's
/// columns. A candidate may refuse the paired weight, never misread it.
#[test]
fn the_plain_product_reads_a_single_weight_as_its_logical_columns() {
    plain_product_reads_logical_columns(&[ColumnRoles::Single]);
}

#[test]
fn the_plain_product_reads_a_paired_weight_as_its_logical_columns() {
    plain_product_reads_logical_columns(&[ColumnRoles::Pairs]);
}

fn plain_product_reads_logical_columns(laid: &[ColumnRoles]) {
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
    for &roles in laid {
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
