//! The hypercube split-keys merge alone: the cubes of a box of queries each count themselves in,
//! and the last to arrive merges the box's slots across its planes.

use crate::launch::split_keys_merge::{HypercubeMergeLaunch, HypercubeMergeTensors};
use core::num::NonZeroUsize;
use cubecl::ir::ElemType;
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubecl::zspace::{Shape, shape};
use cubek_microkernel::split_keys_merge::hypercube::HypercubeSplitKeysMergeMicrokernel;
use cubek_microkernel::split_keys_merge::plane::PlaneSplitKeysMergeMicrokernel;
use cubek_std::Hardware;
use cubek_test_utils::{HostData, HostDataType, HostDataVec, ScopeChecker, TestInput, Written};

use crate::split_keys_merge::{F16, F32, HostSlots, MergeSinks};

/// What an output holds before anything writes it: no merge here reaches it.
const POISON: f32 = -7.0;

/// The hypercube merge on the test device.
struct HypercubeMerge {
    hw: Hardware,
}

/// `queries` queries of `splits` slots `val_dim` wide, in boxes of `box_queries`, each box counted
/// in by `cubes` cubes of `planes` planes each, merged into an output of `out`, taking in
/// `sinks`.
#[derive(Debug, Clone, Copy)]
struct HypercubeMergeCase {
    out: ElemType,
    queries: usize,
    splits: usize,
    val_dim: usize,
    box_queries: usize,
    cubes: usize,
    planes: usize,
    sinks: MergeSinks,
}

impl ScopeChecker for HypercubeMerge {
    type Case = HypercubeMergeCase;

    fn launch(&self, client: &Client, case: &Self::Case) -> Result<Vec<Written>, Decline> {
        HypercubeSplitKeysMergeMicrokernel::runs_on(&self.hw)?;
        let HypercubeMergeCase {
            out: out_element,
            queries,
            splits,
            val_dim,
            box_queries,
            cubes,
            planes,
            sinks,
        } = *case;
        let count = |count: usize| NonZeroUsize::new(count).expect("a case counts at least one");
        let launch = HypercubeMergeLaunch {
            merge: HypercubeSplitKeysMergeMicrokernel::from_plane(
                PlaneSplitKeysMergeMicrokernel::new(
                    self.hw.dispatch_plane_size() as usize,
                    val_dim,
                    count(splits),
                    count(box_queries),
                ),
            ),
            cubes,
            queries,
            planes,
        };
        let slots = HostSlots::new(queries, splits, val_dim);
        let tensor = |values: Vec<f32>, shape, element| {
            TestInput::builder(client.clone(), shape)
                .dtype(element)
                .custom(values)
                .generate_without_host_data()
        };
        let slot_shape = shape![1, 1, 1, queries, splits];
        let row_shape = shape![1, 1, 1, queries, splits, val_dim];
        let outputs = || {
            (
                tensor(
                    vec![POISON; queries * val_dim],
                    shape![1, 1, 1, queries, val_dim],
                    out_element,
                ),
                tensor(vec![POISON; queries], shape![1, 1, 1, queries], F32),
            )
        };
        let arrivals = TensorHandle::zeros(client, [launch.boxes()], u32::elem_type_native());
        let elements = [F32, out_element];
        // Twice on the same counters, which a box's last cube must leave at zero, or the second
        // round merges early or never. In each, the slots start as NaN, and every box's cubes but
        // the last write into outputs of their own, which must keep their poison: only the last
        // has every share stored.
        let mut written = Vec::new();
        for _ in 0..2 {
            let (out, logsumexp) = outputs();
            let (early_out, early_logsumexp) = outputs();
            let mut tensors = HypercubeMergeTensors {
                out: early_out.clone(),
                logsumexp: early_logsumexp.clone(),
                sinks: sinks
                    .logits(queries)
                    .map(|logits| tensor(logits, shape![1, 1, 1, queries], F32)),
                source_out: tensor(slots.out.clone(), row_shape.clone(), F32),
                source_max: tensor(slots.max.clone(), slot_shape.clone(), F32),
                source_sum: tensor(slots.sum.clone(), slot_shape.clone(), F32),
                slot_out: tensor(vec![f32::NAN; slots.out.len()], row_shape.clone(), F32),
                slot_max: tensor(vec![f32::NAN; slots.max.len()], slot_shape.clone(), F32),
                slot_sum: tensor(vec![f32::NAN; slots.sum.len()], slot_shape.clone(), F32),
            };
            for cube in 0..cubes - 1 {
                launch.launch_cube(client, &tensors, &arrivals, cube, elements);
            }
            tensors.out = out.clone();
            tensors.logsumexp = logsumexp.clone();
            launch.launch_cube(client, &tensors, &arrivals, cubes - 1, elements);
            written = vec![early_out, early_logsumexp, out, logsumexp];
        }
        let [early_out, early_logsumexp, out, logsumexp] = <[TensorHandle; 4]>::try_from(written)
            .expect("two outputs a round, and their early twins");
        Ok([
            ("out before the last cube", early_out),
            ("logsumexp before the last cube", early_logsumexp),
            ("out", out),
            ("logsumexp", logsumexp),
        ]
        .map(|(name, tensor)| Written {
            name,
            tensor,
            host: HostDataType::F32,
        })
        .into_iter()
        .collect())
    }

    /// The early outputs untouched, then the merge.
    fn reference(&self, case: &Self::Case) -> Vec<HostData> {
        let HypercubeMergeCase {
            queries, val_dim, ..
        } = *case;
        let untouched = |shape: Shape| {
            let cells = shape.num_elements();
            HostData::row_major(HostDataVec::F32(vec![POISON; cells]), shape)
        };
        let [out, logsumexp] = HostSlots::new(queries, case.splits, val_dim).merged(case.sinks);
        vec![
            untouched(shape![1, 1, 1, queries, val_dim]),
            untouched(shape![1, 1, 1, queries]),
            out,
            logsumexp,
        ]
    }

    /// The device's `exp` and `ln`; an `f16` output rounds what it writes.
    fn tolerance(&self, case: &Self::Case) -> f32 {
        match case.out {
            F32 => 1e-5,
            _ => 2e-3,
        }
    }
}

/// The shapes the merge runs over, written in `f16` and `f32`: one query a box, and boxes of two
/// whose last holds one, among three cubes a box; and a box the one cube that counts in merges
/// alone.
fn merge_cases(sinks: MergeSinks) -> Vec<HypercubeMergeCase> {
    let shapes = [
        // A query a box, three cubes a box, single plane.
        HypercubeMergeCase {
            out: F32,
            queries: 3,
            splits: 3,
            val_dim: 8,
            box_queries: 1,
            cubes: 3,
            planes: 1,
            sinks: MergeSinks::Absent,
        },
        // Boxes of two queries, the last holding one, rows and splits wider than the plane, two
        // planes a cube (`planes == box_queries`).
        HypercubeMergeCase {
            out: F32,
            queries: 3,
            splits: 48,
            val_dim: 128,
            box_queries: 2,
            cubes: 48,
            planes: 2,
            sinks: MergeSinks::Absent,
        },
        // Multi-plane strided merge with more queries than planes (`planes < box_queries`) and a
        // partial tail box.
        HypercubeMergeCase {
            out: F32,
            queries: 7,
            splits: 4,
            val_dim: 128,
            box_queries: 5,
            cubes: 4,
            planes: 2,
            sinks: MergeSinks::Absent,
        },
        // Multi-plane merge with more planes than queries in a box (`planes > box_queries`) so
        // idle planes skip cleanly.
        HypercubeMergeCase {
            out: F32,
            queries: 3,
            splits: 2,
            val_dim: 64,
            box_queries: 2,
            cubes: 2,
            planes: 4,
            sinks: MergeSinks::Absent,
        },
        // A box one cube counts in and merges alone across multiple planes.
        HypercubeMergeCase {
            out: F32,
            queries: 4,
            splits: 1,
            val_dim: 8,
            box_queries: 4,
            cubes: 1,
            planes: 2,
            sinks: MergeSinks::Absent,
        },
    ];
    [F16, F32]
        .into_iter()
        .flat_map(|out| shapes.map(|case| HypercubeMergeCase { out, sinks, ..case }))
        .collect()
}

/// The last of a box's cubes merges every query of the box as the host does.
#[test]
fn the_last_cube_of_a_box_merges_it_like_the_host() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    HypercubeMerge { hw }.check(merge_cases(MergeSinks::Absent));
}

/// The last of a box's cubes takes in a logit with no value a query, once the box's slots are
/// whole.
#[test]
fn the_last_cube_of_a_box_takes_in_sinks_like_the_host() {
    let hw = Hardware::from_client(&cubecl::test_device().client());
    HypercubeMerge { hw }.check(merge_cases(MergeSinks::PerQuery));
}
