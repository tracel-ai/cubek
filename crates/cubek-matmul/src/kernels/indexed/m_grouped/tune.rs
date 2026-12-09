//! The grouped product's autotune, `out[r] = lhs[r] @ stacked[group(r)]`: the dense plane shuffle,
//! which holds a chunk of a group's rows against one read of its slab, raced against the dense
//! cube staged routine, which stages them, each launched on the groups padded to its own chunks
//! ([`MGroupedMatmulTensors`]). A packed stack is read packed. Any rows grouped by the slab they
//! read are one such product, not only an expert layer's.
//!
//! Its gradient for the stack is the K-grouped product,
//! [`k_grouped`](crate::kernels::indexed::k_grouped).

use crate::kernels::indexed::m_grouped::{
    GroupedRows, MGroupedFloors, MGroupedMatmulTensors, MGroupedRowSource, MGroupedRowSourceKind,
    MGroupedSettings, PaddedRows, RouteSort, upload,
};
use crate::kernels::indexed::stack::SlabDimension;
use crate::kernels::select::problem::OperandKind;
use crate::kernels::tensor::PlainTensor;
use crate::kernels::tune::key::OperandLayout;
use crate::kernels::tune::{ListedFor, Listing, Product, first_served};
use crate::kernels::{
    CubeStagedAsyncCopyMatmulRoutine, CubeStagedMatmulRoutine, CubeStagedMatmulRoutineSettings,
    MatmulRoutine, PlaneShuffleMatmulRoutine, PlaneShuffleMatmulRoutineSettings,
};
use cubecl::ir::ElemType;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubecl::tune::{LocalTuner, Tunable, local_tuner};
use cubecl::{self as cubecl, AutotuneKey, CubeTuneId};
use cubecl_common::device::Device;
use cubek_microkernel::matmul::MatmulMicrokernel;
use cubek_std::Hardware;
use cubek_std::autotune::{Autotune, GroupPriority};
use serde::{Deserialize, Serialize};

/// What makes two grouped products want the same launch: the stack's shape and layout, as
/// the routed key states them, and the rows, whose count over the groups' is the mean group's
/// size, which decides between holding a group's rows against one read of its slab and staging
/// them.
#[derive(Hash, Eq, PartialEq, Debug, Clone, Serialize, Deserialize, AutotuneKey)]
pub struct MGroupedMatmulKey {
    /// The lhs, the stack and the output all bind at this element.
    elem: ElemType,
    /// The contraction.
    k: usize,
    /// One slab's output columns.
    n: usize,
    /// Slabs in the stack, one per group.
    groups: usize,
    /// Grouped rows, anchored to the power of two above them.
    m: usize,
    /// Whether the stack is float or packed, and how: a packed stack is read packed, by other
    /// kernels than a float one.
    stack: OperandKind,
    /// Which dimension the stack lines along.
    lines: OperandLayout,
    /// Which dimension the slabs lie along.
    slabs: SlabDimension,
    /// Where the rows come from: a candidate is timed with the pass that pads them.
    source: MGroupedRowSourceKind,
}

/// The grouped product `tensors` states, through whichever setting measures fastest for it on
/// `device`, unpadded: `[rows, n]` at the rows' element. `routines` is the priority of the
/// routines' group; the floors sit under it.
///
/// # Errors
///
/// As [`launch_tuned_padded`].
pub fn launch_tuned(
    device: &impl Device,
    tensors: MGroupedMatmulTensors,
    routines: GroupPriority,
) -> Result<TensorHandle, Decline> {
    let rows = tensors.source().rows();
    if rows == 0 {
        let [_, n] = tensors.slab_shape();
        let elem = tensors.source().buffer().elem;
        return Ok(PlainTensor::empty(tensors.client(), [0, n].into(), elem).0);
    }
    launch_tuned_padded(device, tensors, routines).map(PaddedRows::unpad)
}

/// [`launch_tuned`], the output handed back padded to the winner's chunks, for a next step that
/// reads it padded.
///
/// # Errors
///
/// A product no floor serves, so no candidate of the autotune is known to: the caller names what
/// runs instead.
///
/// # Panics
///
/// On no row.
pub fn launch_tuned_padded(
    device: &impl Device,
    tensors: MGroupedMatmulTensors,
    routines: GroupPriority,
) -> Result<PaddedRows, Decline> {
    let client = tensors.client().clone();
    let hw = Hardware::from_client(&client);
    // A round must reach a floor that answers, and only a floor listed for the stack's kind can.
    let stack = Product::of([tensors.stack_kind()]);
    let floors = MGroupedFloors::LISTED;
    let plane_shuffle = Listing::admitted(&floors.plane_shuffle, stack)
        .map(|floor| tensors.served_by::<_, _, PlaneShuffleMatmulRoutine>(&hw, &floor.settings));
    let cube_staged = Listing::admitted(&floors.cube_staged, stack)
        .map(|floor| tensors.served_by::<_, _, CubeStagedMatmulRoutine>(&hw, &floor.settings));
    first_served(plane_shuffle.chain(cube_staged))?;

    // Named rather than `module_path!()`, so the cached winners stay this autotune's wherever the
    // code lives; a cached winner is an index into the candidate list.
    static TUNER: LocalTuner<MGroupedMatmulKey, CubeTuneId> = local_tuner!("m-grouped");

    let id = CubeTuneId::new(&client, device);
    let tunables = TUNER.init(&id, move || {
        let mut autotune =
            Autotune::measured_on(MGroupedMatmulTensors::key, "evenly-spread", evenly_spread);
        let microkernel = autotune.group("microkernel", routines);
        let autotune = MGroupedSettings::<PlaneShuffleMatmulRoutineSettings>::listed(&hw)
            .into_iter()
            .fold(autotune, |autotune, listing| {
                autotune.candidate(
                    &microkernel,
                    candidate(PlaneShuffleMatmulRoutine, listing.settings, listing.kind),
                )
            });
        let autotune = MGroupedSettings::<CubeStagedMatmulRoutineSettings>::listed(&hw)
            .into_iter()
            .fold(autotune, |autotune, listing| {
                autotune.candidate(
                    &microkernel,
                    candidate(CubeStagedMatmulRoutine, listing.settings, listing.kind),
                )
            });
        let autotune = MGroupedSettings::cube_staged_async_copy(&hw)
            .into_iter()
            .fold(autotune, |autotune, settings| {
                autotune.candidate(
                    &microkernel,
                    candidate(
                        CubeStagedAsyncCopyMatmulRoutine,
                        settings,
                        ListedFor::Either,
                    ),
                )
            });
        let autotune = floors
            .plane_shuffle
            .into_iter()
            .fold(autotune, |autotune, floor| {
                autotune.floor(candidate(
                    PlaneShuffleMatmulRoutine,
                    floor.settings,
                    floor.kind,
                ))
            });
        floors
            .cube_staged
            .into_iter()
            .fold(autotune, |autotune, floor| {
                autotune.floor(candidate(
                    CubeStagedMatmulRoutine,
                    floor.settings,
                    floor.kind,
                ))
            })
            .finish()
    });

    Ok(TUNER.execute(&id, &client, tunables, tensors))
}

/// `routine` at `settings`, launched on the grouped product of the stacks it is `listed` for,
/// under the setting's name.
fn candidate<Mk, SM, R>(
    routine: R,
    settings: MGroupedSettings<R::Settings>,
    listed: ListedFor,
) -> Tunable<MGroupedMatmulKey, MGroupedMatmulTensors, PaddedRows>
where
    Mk: MatmulMicrokernel,
    R: MatmulRoutine<Mk, SM> + Send + Sync + 'static,
    R::Settings: Send + Sync + 'static,
{
    Tunable::new(
        &settings.to_string(),
        move |tensors: MGroupedMatmulTensors| {
            listed
                .admits(Product::of([tensors.stack_kind()]))
                .map_err(|decline| format!("{settings} {decline:?}"))?;
            let hw = Hardware::from_client(tensors.client());
            tensors
                .launch(&hw, &routine, &settings)
                .map_err(|reason| format!("{settings} does not serve this problem: {reason:?}"))
        },
    )
}

/// The operands a candidate is measured on: the call's rows spread evenly over the key's groups.
///
/// The environment build discards the sort that makes the call's `ends` and route places, so
/// they hold whatever the buffers did, and a kernel reading them as a layout runs on garbage.
/// Uploaded rather than launched, so a process mode that discards launches keeps them.
fn evenly_spread(
    key: &MGroupedMatmulKey,
    tensors: &MGroupedMatmulTensors,
) -> MGroupedMatmulTensors {
    let client = tensors.client();
    let source = tensors.source();
    let rows = source.rows();
    // Deterministic multinomial spread across groups so autotune sees realistic Poisson
    // per-group counts (e.g. 0/1/2/3/4 rows/group when rows ~= groups) instead of flat 1 row
    // per group, which otherwise misleads chunk_rows selection.
    let mut counts = vec![0u32; key.groups];
    for r in 0..rows {
        let mut x = (r as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        counts[(x as usize) % key.groups] += 1;
    }
    let mut acc = 0u32;
    let spread: Vec<u32> = counts
        .into_iter()
        .map(|c| {
            acc += c;
            acc
        })
        .collect();
    let ends = PlainTensor::of_handle(upload(client, &spread));
    let source = match source {
        MGroupedRowSource::Sorted(rows) => MGroupedRowSource::Sorted(rows.clone()),
        MGroupedRowSource::Routed { tokens, sort } => {
            let places: Vec<u32> = (0..rows as u32).collect();
            MGroupedRowSource::Routed {
                tokens: tokens.clone(),
                sort: RouteSort {
                    route_at_place: PlainTensor::of_handle(upload(client, &places)),
                    slots: sort.slots,
                },
            }
        }
        MGroupedRowSource::Gated(both) => {
            let align = both.layout().align();
            let layout = GroupedRows::uploaded(client, &spread, rows, align);
            MGroupedRowSource::Gated(PaddedRows::new(both.rows().clone(), layout))
        }
        MGroupedRowSource::ClampedGated { both, limit } => {
            let align = both.layout().align();
            let layout = GroupedRows::uploaded(client, &spread, rows, align);
            MGroupedRowSource::ClampedGated {
                both: PaddedRows::new(both.rows().clone(), layout),
                limit: *limit,
            }
        }
    };
    tensors.with_rows(source, ends)
}

#[cfg(test)]
mod tests {
    use cubecl::client::Client;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::prelude::*;
    use cubecl::server::CopyDescriptor;
    use cubecl::std::tensor::TensorHandle;

    use super::evenly_spread;
    use crate::kernels::indexed::m_grouped::{
        GroupedRows, MGroupedMatmulTensors, MGroupedRowSource, PaddedRows, RouteSort, upload,
    };
    use crate::kernels::indexed::stack::SlabDimension;
    use crate::kernels::tensor::{PlainTensor, StoredTensor};

    /// `tensor`, `u32`, read back.
    fn read(client: &Client, tensor: &PlainTensor) -> Vec<u32> {
        let bytes = client.read_one_unchecked_tensor(CopyDescriptor::new(
            tensor.binding.handle.clone(),
            tensor.binding.shape.clone(),
            tensor.binding.strides.clone(),
            tensor.elem.size(),
        ));
        u32::from_bytes(&bytes).to_vec()
    }

    /// Ends and places far out of range, as a discarded sort leaves them, replaced for every
    /// source by ends spreading the rows evenly, places naming the rows' own tokens, and a
    /// gated source's layout built on those ends.
    #[test]
    fn evenly_spread_replaces_a_discarded_sorts_garbage() {
        let client = cubek_test_utils::client();
        let (tokens, slots, experts, k, n, align) = (5, 3, 4, 8, 4, 4);
        let rows = tokens * slots;
        let floats = |[height, width]: [usize; 2]| {
            PlainTensor::of_handle(TensorHandle::zeros(
                &client,
                [height, width],
                ElemType::Float(FloatKind::F32),
            ))
        };
        let garbage = |len: usize| PlainTensor::of_handle(upload(&client, &vec![0xF000_0000; len]));
        let garbage_layout = GroupedRows::uploaded(&client, &[0xF000_0000; 4], rows, align);
        let sources = [
            MGroupedRowSource::Sorted(floats([rows, k])),
            MGroupedRowSource::Routed {
                tokens: floats([tokens, k]),
                sort: RouteSort {
                    route_at_place: garbage(rows),
                    slots,
                },
            },
            MGroupedRowSource::Gated(PaddedRows::new(
                TensorHandle::zeros(
                    &client,
                    [garbage_layout.padded_rows(), 2 * k],
                    ElemType::Float(FloatKind::F32),
                ),
                garbage_layout,
            )),
        ];
        for source in sources {
            let tensors = MGroupedMatmulTensors::new(
                &client,
                source,
                StoredTensor::Plain(floats([k, experts * n])),
                garbage(experts),
                SlabDimension::Output,
            )
            .expect("float operands the routines read");
            let spread = evenly_spread(&tensors.key(), &tensors);
            let ends = read(&client, spread.ends());
            assert_eq!(ends.len(), experts);
            assert!(ends.windows(2).all(|w| w[0] <= w[1]));
            assert_eq!(ends.last().copied(), Some(rows as u32));
            match spread.source() {
                MGroupedRowSource::Sorted(_) => {}
                MGroupedRowSource::Routed { sort, .. } => {
                    assert!(
                        read(&client, &sort.route_at_place)
                            .iter()
                            .all(|&route| (route as usize) < rows)
                    );
                }
                MGroupedRowSource::Gated(both) | MGroupedRowSource::ClampedGated { both, .. } => {
                    let layout = both.layout();
                    let launched = GroupedRows::new(&client, spread.ends().clone(), rows, align);
                    let read_handle =
                        |handle: TensorHandle| read(&client, &PlainTensor::of_handle(handle));
                    assert_eq!(read_handle(layout.starts()), read_handle(launched.starts()));
                    assert_eq!(read_handle(layout.table()), read_handle(launched.table()));
                }
            }
        }
    }
}
