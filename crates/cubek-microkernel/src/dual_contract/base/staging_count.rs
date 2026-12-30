use crate::dual_contract::{
    DualContractCacheKind, DualContractOperand, DualContractOperands, DualContractWorkItem, G, Q, S,
};
use cubecl::tile::Space;
use cubecl::tile::launch::{CopyEngine, MoveFill};
use cubecl::tile::stage::{FragmentLoads, Pipelining, RingShape};
use cubek_std::microkernel::{CubeStaging, GlobalStream};

/// How the cubes of a kernel of this kind walk the keys, as the component that places the
/// stage's reads states it: the unit routine for its units' steps, the plane routine for its
/// planes' own stages, the cube microkernel for its ring.
///
/// The value that component builds in its `estimate`; [`staging`](Self::staging) builds the
/// estimate's staging from it, written once for every one of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DualContractStagingCount {
    /// Keys one stage covers.
    pub seq_kv: usize,
    /// How a reader's ring holds its stages: the slots it takes and the stages in flight.
    pub ring: RingShape,
    /// The engine of the loads the units wait on.
    pub engine: CopyEngine,
    /// What the fill computes on what it reads before the stage holds it.
    pub fill: MoveFill,
    /// Elements of each operand a plane touches contiguously over the walk.
    pub runs: DualContractOperands<usize>,
    /// Times one cube reads each element of its box of each operand: once where it stages the box
    /// for all its units, once per plane or unit that reads its own; for the output, once.
    pub readers: DualContractOperands<u64>,
}

impl DualContractStagingCount {
    /// The ring of a reader that holds one stage at a time in one slot and loads it itself: what
    /// a unit or a plane reading its own keys holds.
    pub const UNPIPELINED: RingShape = RingShape {
        in_flight: 1,
        slot_count: 1,
        held: false,
    };

    /// What one cube walking the space `cube_space` this way moves and computes for `item`, the
    /// staging of its estimate: its rows' queries and outputs, and every key and value the buffers
    /// hold, each as many times over as it has readers. The attended keys are the device's, so a
    /// cube is counted against the capacity; a box the problem's edge cuts short is counted whole.
    pub fn staging(&self, item: &DualContractWorkItem, cube_space: &Space) -> CubeStaging {
        let rows = (cube_space.extent(Q) * cube_space.extent(G)) as u64;
        let keys = cube_space.extent(S) as u64;
        let (head, value) = (item.head_dim as u64, item.val_dim as u64);
        let stream = |operand: DualContractOperand, row_count: u64, row: usize| {
            GlobalStream::new(
                self.readers.get(operand) * row_count * item.stored_bytes(operand, row) as u64,
                item.stored_bytes(operand, self.runs.get(operand)),
            )
        };
        let lookups = match item.cache {
            DualContractCacheKind::Packed(_) => {
                keys * (self.readers.rhs0 * head + self.readers.rhs1 * value)
            }
            DualContractCacheKind::Sequences | DualContractCacheKind::Pages { .. } => 0,
        };
        CubeStaging {
            shared_reads: 0,
            shared_writes: 0,
            operations: (2 * rows * keys * (head + value) + OPERATIONS_PER_LOOKUP * lookups) as f64,
            reads: vec![
                stream(DualContractOperand::Lhs, rows, item.head_dim),
                stream(DualContractOperand::Rhs0, keys, item.head_dim),
                stream(DualContractOperand::Rhs1, keys, item.val_dim),
            ],
            writes: vec![stream(DualContractOperand::Out, rows, item.val_dim)],
            stages: keys.div_ceil(self.seq_kv.max(1) as u64),
            slot_count: self.ring.slot_count as u32,
            drain_atomics: 0,
            pipelining: Pipelining {
                in_flight_stage_count: core::num::NonZeroUsize::new(self.ring.in_flight)
                    .expect("a ring should hold a stage in flight"),
                fragments: FragmentLoads::Whole,
            },
            engine: self.engine,
            fill: self.fill,
        }
    }
}

/// What looking one packed code up takes of a unit, as [`CubeStaging::operations`] counts, two an
/// instruction: extracting it, addressing its entry, loading it, and converting it.
const OPERATIONS_PER_LOOKUP: u64 = 8;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dual_contract::{D, DV, DualContractReading, PackedCodes};
    use cubecl::ir::{ElemType, FloatKind};

    const KEYS_COUNT: usize = 1024;
    const COORDS_COUNT: usize = 128;

    /// What a cube of `readers` planes a key, each on one query, moves and computes over
    /// [`KEYS_COUNT`] keys of an `f16` cache stored as `cache`, its head dim `head_dim`.
    fn staging(cache: DualContractCacheKind, head_dim: usize, readers: u64) -> CubeStaging {
        let f16 = ElemType::Float(FloatKind::F16);
        let item = DualContractWorkItem {
            elements: DualContractOperands {
                lhs: f16,
                rhs0: f16,
                rhs1: f16,
                out: f16,
            },
            sum: ElemType::Float(FloatKind::F32),
            reading: DualContractReading::Rounded,
            cache,
            group: 1,
            head_dim,
            val_dim: COORDS_COUNT,
        };
        let count = DualContractStagingCount {
            seq_kv: 1,
            ring: DualContractStagingCount::UNPIPELINED,
            engine: CopyEngine::Units,
            fill: MoveFill::AsStored,
            runs: DualContractOperands {
                lhs: head_dim,
                rhs0: head_dim,
                rhs1: COORDS_COUNT,
                out: COORDS_COUNT,
            },
            readers: DualContractOperands {
                lhs: 1,
                rhs0: readers,
                rhs1: readers,
                out: 1,
            },
        };
        let space = Space::new(&[
            (Q, 1),
            (G, 1),
            (S, KEYS_COUNT),
            (D, head_dim),
            (DV, COORDS_COUNT),
        ]);
        count.staging(&item, &space)
    }

    fn packed(key_lookups: usize) -> CubeStaging {
        let codes = PackedCodes {
            key_bits: 4,
            value_bits: 8,
            key_lookups,
        };
        staging(
            DualContractCacheKind::Packed(codes),
            COORDS_COUNT * key_lookups,
            1,
        )
    }

    /// A packed cache moves its codes, not the elements they decode to, and a key's codes once
    /// however many codebooks they are read through.
    #[test]
    fn a_packed_cache_moves_its_codes() {
        for key_lookups in [1, 2] {
            let reads = packed(key_lookups).reads;
            assert_eq!(reads[1].bytes as usize, KEYS_COUNT * COORDS_COUNT / 2);
            assert_eq!(reads[2].bytes as usize, KEYS_COUNT * COORDS_COUNT);
        }
        let float = staging(DualContractCacheKind::Sequences, COORDS_COUNT, 1).reads;
        assert_eq!(float[1].bytes as usize, KEYS_COUNT * COORDS_COUNT * 2);
    }

    /// Every reader of a packed cache looks its codes up again, on top of the products a float
    /// cache takes.
    #[test]
    fn every_reader_looks_a_packed_cache_up() {
        let codes = PackedCodes {
            key_bits: 4,
            value_bits: 4,
            key_lookups: 1,
        };
        let float = staging(DualContractCacheKind::Sequences, COORDS_COUNT, 2).operations;
        let looked_up = staging(DualContractCacheKind::Packed(codes), COORDS_COUNT, 2).operations;
        let codes_count = 2 * KEYS_COUNT * COORDS_COUNT;
        assert_eq!(
            looked_up - float,
            (2 * codes_count) as f64 * OPERATIONS_PER_LOOKUP as f64
        );
    }
}
