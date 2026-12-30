use crate::codebook::{CodebookStepReader, CodebookStepReaderExpand};
use crate::dual_contract::plane::PlaneShuffleDualContractMicrokernel;
use crate::dual_contract::walkers::{PlaneShuffleDualContract, walk_reading_ahead};
use crate::dual_contract::{Q, StepRange, VisibleSteps};
use cubecl::tile::{Region, Tile};
use cubecl::{self as cubecl, cube, prelude::*};

/// The body of [`PlaneShuffleDualContractMicrokernel::dual_contract`].
#[cube]
pub fn plane_shuffle_dual_contract_microkernel<
    EA: Float,
    E: Float,
    EO: Float,
    N: Size,
    K: CodebookStepReader<N>,
    L: CodebookStepReader<N>,
>(
    rows: &Region,
    out: &Tile,
    logsumexp: &ComptimeOption<Tile>,
    query: &Tile,
    key: &K,
    value: &L,
    visible: &VisibleSteps,
    steps: StepRange,
    scale: EA,
    #[comptime] value_dim: usize,
    #[comptime] microkernel: PlaneShuffleDualContractMicrokernel,
) {
    let walk = rows.walk().range(steps.first_step, steps.step_count);
    let mut plane = PlaneShuffleDualContract::<EA, N>::open::<E, K::Element>(
        &walk,
        query,
        scale,
        key.per_tensor_scale(),
        value_dim,
        microkernel,
    );
    let seen_by_all = visible.seen_by_all(&walk.region(0), comptime!(query.space().extent(Q)));
    walk_reading_ahead::<EA, N, K, L>(
        &mut plane,
        &walk,
        key,
        value,
        visible,
        &seen_by_all,
        microkernel.seq_kv(),
    );
    plane.store::<EO>(rows, out, logsumexp);
}
