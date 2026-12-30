//! The plane split-keys merge alone: one plane a query merges the query's slots.

use crate::launch::online_softmax_merge::{
    PlaneMergeLaunch, PlaneMergeRows, PlaneMergeRowsLaunch, PlaneMergeRowsPartialLaunch,
};
use core::num::NonZeroUsize;
use cubecl::ir::ElemType;
use cubecl::prelude::*;
use cubecl::tile::launch::Decline;
use cubecl::zspace::shape;
use cubek_microkernel::online_softmax_merge::plane::PlaneOnlineSoftmaxMergeMicrokernel;
use cubek_std::Hardware;
use cubek_test_utils::{HostData, HostDataType, ScopeChecker, TestInput, Written};

use crate::online_softmax_merge::{F16, F32, HostSlots};

/// The plane merge on the test device.
struct PlaneMerge {
    hw: Hardware,
}

/// `queries` queries of `splits` slots `val_dim` wide, merged into an output of `out`, reading
/// `slot_out` at `slot_width` scalars per vector and writing `out` at `out_width`.
#[derive(Debug, Clone, Copy)]
struct PlaneMergeCase {
    out: ElemType,
    queries: usize,
    splits: usize,
    val_dim: usize,
    slot_width: usize,
    out_width: usize,
}

impl ScopeChecker for PlaneMerge {
    type Case = PlaneMergeCase;

    fn launch(&self, client: &Client, case: &Self::Case) -> Result<Vec<Written>, Decline> {
        let PlaneMergeCase {
            out: out_element,
            queries,
            splits,
            val_dim,
            slot_width,
            out_width,
        } = *case;
        let launch = PlaneMergeLaunch {
            merge: PlaneOnlineSoftmaxMergeMicrokernel::new(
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
        launch.launch_with_widths(
            client,
            out.clone().binding().into_tensor_arg(),
            logsumexp.clone().binding().into_tensor_arg(),
            slot_out.binding().into_tensor_arg(),
            slot_max.binding().into_tensor_arg(),
            slot_sum.binding().into_tensor_arg(),
            [F32, out_element],
            slot_width,
            out_width,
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
            .merged()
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

/// A plane merges every query's slots as the host does, written in `f16` and `f32`: fewer slots
/// than the plane's units and more, a row narrower than the plane and wider, and queries whose
/// slots saw nothing.
#[test]
fn a_plane_merges_every_query_like_the_host() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    let widths = [(1, 1), (4, 4), (4, 2), (4, 1)];
    let cases: Vec<_> = [F16, F32]
        .into_iter()
        .flat_map(|out| {
            let max_slot = hw.vector_ceiling(F32);
            let max_out = hw.vector_ceiling(out);
            [(3, 4, 8), (2, 48, 128)]
                .into_iter()
                .flat_map(move |(queries, splits, val_dim)| {
                    widths
                        .into_iter()
                        .filter(move |&(slot_width, out_width)| {
                            slot_width <= max_slot
                                && out_width <= max_out
                                && val_dim % slot_width == 0
                        })
                        .map(move |(slot_width, out_width)| PlaneMergeCase {
                            out,
                            queries,
                            splits,
                            val_dim,
                            slot_width,
                            out_width,
                        })
                })
        })
        .collect();
    PlaneMerge { hw }.check(cases);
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

/// `queries` rows of `splits` slots `val_dim` wide, merged by `merge`, written in `out`.
#[derive(Debug, Clone, Copy)]
struct PlaneMergeRowsCase {
    merge: RowMerge,
    out: ElemType,
    queries: usize,
    splits: usize,
    val_dim: usize,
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
        } = *case;
        let merge = PlaneOnlineSoftmaxMergeMicrokernel::new(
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
                PlaneMergeRowsLaunch { merge, rows }.launch(
                    client,
                    out.clone().binding(),
                    logsumexp.clone().binding(),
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
            RowMerge::Written(_) => slots.merged().into(),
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
            })
        })
        .collect();
    PlaneMergeRowsChecker { hw }.check(cases);
}
