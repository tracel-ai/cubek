//! The plane split-keys merge alone: one plane a query merges the query's slots.

use crate::launch::split_keys_merge::{
    PlaneMergeLaunch, PlaneMergeRows, PlaneMergeRowsLaunch, PlaneMergeRowsPartialLaunch,
};
use core::num::NonZeroUsize;
use cubecl::ir::ElemType;
use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubecl::zspace::shape;
use cubek_microkernel::split_keys_merge::plane::PlaneSplitKeysMergeMicrokernel;
use cubek_std::Hardware;
use cubek_test_utils::{HostData, HostDataType, ScopeChecker, TestInput, Written};

use crate::split_keys_merge::{F16, F32, HostSlots};

/// The plane merge on the test device.
struct PlaneMerge {
    hw: Hardware,
}

/// `queries` queries of `splits` slots `val_dim` wide, merged into an output of `out`, each taking
/// in a logit with no value where `sinks`.
#[derive(Debug, Clone, Copy)]
struct PlaneMergeCase {
    out: ElemType,
    queries: usize,
    splits: usize,
    val_dim: usize,
    sinks: bool,
}

impl ScopeChecker for PlaneMerge {
    type Case = PlaneMergeCase;

    fn launch(&self, client: &Client, case: &Self::Case) -> Result<Vec<Written>, Decline> {
        let PlaneMergeCase {
            out: out_element,
            queries,
            splits,
            val_dim,
            sinks,
        } = *case;
        let launch = PlaneMergeLaunch {
            merge: PlaneSplitKeysMergeMicrokernel::new(
                self.hw.dispatch_plane_size() as usize,
                val_dim,
                NonZeroUsize::new(splits).expect("a query has a slot"),
                NonZeroUsize::MIN,
            ),
            queries,
        };
        let slots = HostSlots::new(queries, splits, val_dim);
        let tensor = |values: Vec<f32>, shape, element| {
            TestInput::builder(client.clone(), shape)
                .dtype(element)
                .custom(values)
                .generate_without_host_data()
        };
        let out = tensor(
            vec![-7.0; queries * val_dim],
            shape![1, 1, 1, queries, val_dim],
            out_element,
        );
        let logsumexp = tensor(vec![-7.0; queries], shape![1, 1, 1, queries], F32);
        let slot_out = tensor(slots.out, shape![1, 1, 1, queries, splits, val_dim], F32);
        let slot_max = tensor(slots.max, shape![1, 1, 1, queries, splits], F32);
        let slot_sum = tensor(slots.sum, shape![1, 1, 1, queries, splits], F32);
        let sinks = sinks.then(|| {
            let logits = (0..queries).map(HostSlots::sink).collect();
            tensor(logits, shape![1, 1, 1, queries], F32)
                .binding()
                .into_tensor_arg()
        });
        launch.launch(
            client,
            out.clone().binding().into_tensor_arg(),
            logsumexp.clone().binding().into_tensor_arg(),
            sinks,
            slot_out.binding().into_tensor_arg(),
            slot_max.binding().into_tensor_arg(),
            slot_sum.binding().into_tensor_arg(),
            [F32, out_element],
        );
        Ok(vec![
            Written {
                name: "out",
                tensor: out,
                host: HostDataType::F32,
            },
            Written {
                name: "logsumexp",
                tensor: logsumexp,
                host: HostDataType::F32,
            },
        ])
    }

    fn reference(&self, case: &Self::Case) -> Vec<HostData> {
        HostSlots::new(case.queries, case.splits, case.val_dim)
            .merged(case.sinks)
            .into()
    }

    /// The device's `exp` and `ln`; an `f16` output rounds what it writes.
    fn tolerance(&self, case: &Self::Case) -> f32 {
        match case.out {
            F32 => 1e-5,
            _ => 2e-3,
        }
    }
}

/// Every query count, split count and row width the plane merges, written in `f16` and `f32`:
/// fewer slots than the plane's units and more, a row narrower than the plane and wider, and
/// queries whose slots saw nothing.
fn merge_cases(sinks: bool) -> Vec<PlaneMergeCase> {
    [F16, F32]
        .into_iter()
        .flat_map(|out| {
            [(3, 4, 8), (2, 48, 128)].map(|(queries, splits, val_dim)| PlaneMergeCase {
                out,
                queries,
                splits,
                val_dim,
                sinks,
            })
        })
        .collect()
}

/// A plane merges every query's slots as the host does.
#[test]
fn a_plane_merges_every_query_like_the_host() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    PlaneMerge { hw }.check(merge_cases(false));
}

/// A plane takes in a logit with no value a query: a query whose slots saw nothing writes zeros
/// and its logit.
#[test]
fn a_plane_merging_takes_in_sinks_like_the_host() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    PlaneMerge { hw }.check(merge_cases(true));
}

/// One plane's row merges on the test device.
struct PlaneMergeRowsChecker {
    hw: Hardware,
}

/// A plane's row merge, the rows written or left undivided.
#[derive(Debug, Clone, Copy)]
enum RowMerge {
    Written(PlaneMergeRows),
    Partial,
}

/// `queries` rows of `splits` slots `val_dim` wide, merged by `merge`, written in `out`, each
/// written row taking in a logit with no value where `sinks`.
#[derive(Debug, Clone, Copy)]
struct PlaneMergeRowsCase {
    merge: RowMerge,
    out: ElemType,
    queries: usize,
    splits: usize,
    val_dim: usize,
    sinks: bool,
}

impl ScopeChecker for PlaneMergeRowsChecker {
    type Case = PlaneMergeRowsCase;

    fn launch(&self, client: &Client, case: &Self::Case) -> Result<Vec<Written>, Decline> {
        let PlaneMergeRowsCase {
            merge: row_merge,
            out: out_element,
            queries,
            splits,
            val_dim,
            sinks,
        } = *case;
        let merge = PlaneSplitKeysMergeMicrokernel::new(
            self.hw.dispatch_plane_size() as usize,
            val_dim,
            NonZeroUsize::new(splits).expect("a query has a slot"),
            NonZeroUsize::new(queries).expect("a plane holds a query"),
        );
        let slots = HostSlots::new(queries, splits, val_dim);
        let tensor = |values: Vec<f32>, shape, element| {
            TestInput::builder(client.clone(), shape)
                .dtype(element)
                .custom(values)
                .generate_without_host_data()
        };
        let slot_out = tensor(slots.out, shape![1, 1, 1, queries, splits, val_dim], F32);
        let slot_max = tensor(slots.max, shape![1, 1, 1, queries, splits], F32);
        let slot_sum = tensor(slots.sum, shape![1, 1, 1, queries, splits], F32);
        let written = |name, tensor| Written {
            name,
            tensor,
            host: HostDataType::F32,
        };
        match row_merge {
            RowMerge::Written(rows) => {
                let out = tensor(
                    vec![-7.0; queries * val_dim],
                    shape![1, 1, 1, queries, val_dim],
                    out_element,
                );
                let logsumexp = tensor(vec![-7.0; queries], shape![1, 1, 1, queries], F32);
                let sinks = sinks.then(|| {
                    let logits = (0..queries).map(HostSlots::sink).collect();
                    tensor(logits, shape![1, 1, 1, queries], F32).binding()
                });
                PlaneMergeRowsLaunch { merge, rows }.launch(
                    client,
                    out.clone().binding(),
                    logsumexp.clone().binding(),
                    sinks,
                    slot_out.binding().into_tensor_arg(),
                    slot_max.binding().into_tensor_arg(),
                    slot_sum.binding().into_tensor_arg(),
                    [F32, out_element],
                )?;
                Ok(vec![written("out", out), written("logsumexp", logsumexp)])
            }
            RowMerge::Partial => {
                let out = tensor(
                    vec![-7.0; queries * val_dim],
                    shape![1, 1, 1, queries, val_dim],
                    F32,
                );
                let max = tensor(vec![-7.0; queries], shape![1, 1, 1, queries], F32);
                let sum = tensor(vec![-7.0; queries], shape![1, 1, 1, queries], F32);
                PlaneMergeRowsPartialLaunch { merge }.launch(
                    client,
                    out.clone().binding().into_tensor_arg(),
                    max.clone().binding().into_tensor_arg(),
                    sum.clone().binding().into_tensor_arg(),
                    slot_out.binding().into_tensor_arg(),
                    slot_max.binding().into_tensor_arg(),
                    slot_sum.binding().into_tensor_arg(),
                    F32,
                );
                Ok(vec![
                    written("out", out),
                    written("max", max),
                    written("sum", sum),
                ])
            }
        }
    }

    fn reference(&self, case: &Self::Case) -> Vec<HostData> {
        let slots = HostSlots::new(case.queries, case.splits, case.val_dim);
        match case.merge {
            RowMerge::Written(_) => slots.merged(case.sinks).into(),
            RowMerge::Partial => slots.merged_partial().into(),
        }
    }

    /// The device's `exp` and `ln`; an `f16` output rounds what it writes, and undivided rows
    /// carry the device's `exp` at the scale of a sum of slots.
    fn tolerance(&self, case: &Self::Case) -> f32 {
        match (case.merge, case.out) {
            (RowMerge::Partial, _) => 1e-4,
            (RowMerge::Written(_), F32) => 1e-5,
            (RowMerge::Written(_), _) => 2e-3,
        }
    }
}

/// A plane's row merges match the host: its rows a split's share at a time, every row from every
/// slot, and its rows left undivided; fewer slots than rows and more, a row narrower than the
/// plane and wider, and rows whose slots saw nothing.
#[test]
fn plane_split_keys_merge_rows_matches_host() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let shapes = [(3, 4, 8), (5, 2, 128)];
    let written = [PlaneMergeRows::Rows, PlaneMergeRows::SlotRows]
        .into_iter()
        .flat_map(|rows| [F16, F32].map(move |out| (RowMerge::Written(rows), out)));
    let cases: Vec<_> = written
        .chain([(RowMerge::Partial, F32)])
        .flat_map(|(merge, out)| {
            shapes.map(|(queries, splits, val_dim)| PlaneMergeRowsCase {
                merge,
                out,
                queries,
                splits,
                val_dim,
                sinks: false,
            })
        })
        .collect();
    PlaneMergeRowsChecker { hw }.check(cases);
}

/// A plane's row merges that write their rows take in a logit with no value a row, rows whose
/// slots saw nothing included.
#[test]
fn plane_split_keys_merge_rows_takes_in_sinks() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let shapes = [(3, 4, 8), (5, 2, 128)];
    let cases: Vec<_> = [PlaneMergeRows::Rows, PlaneMergeRows::SlotRows]
        .into_iter()
        .flat_map(|rows| [F16, F32].map(move |out| (RowMerge::Written(rows), out)))
        .flat_map(|(merge, out)| {
            shapes.map(|(queries, splits, val_dim)| PlaneMergeRowsCase {
                merge,
                out,
                queries,
                splits,
                val_dim,
                sinks: true,
            })
        })
        .collect();
    PlaneMergeRowsChecker { hw }.check(cases);
}
