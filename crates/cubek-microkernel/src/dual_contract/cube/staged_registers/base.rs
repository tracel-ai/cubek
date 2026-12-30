use super::microkernel::cube_staged_registers_dual_contract_microkernel;
use super::plan::{CubeStagedRegistersDualContractPlan, served};
use super::settings::CubeStagedRegistersDualContractMicrokernelSettings;
use crate::dual_contract::cube::CubePlaneLayout;
use crate::dual_contract::{
    B, CacheOrder, D, DV, DualContractCacheKind, DualContractMicrokernel, DualContractOperand,
    DualContractOperands, DualContractStagingCount, DualContractWorkItem, G, KV, Q, S, StepRange,
    VisibleSteps,
};
use cubecl::ir::ElemType;
use cubecl::tile::launch::Vectorization;
use cubecl::tile::stage::{RingRoom, RingShape};
use cubecl::tile::{Levels, Region, Space, StageStorage, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, CubeStaging, FillRegisters, KernelEstimate, Microkernel,
    OperandSource, RingLayout, StagedOperand, UnitWork,
};
use cubek_std::{Hardware, UNIT_REGISTERS};

/// A box of queries of some heads of the group a cube owns, its query staged once and its keys and
/// values a stage at a time, for units that contract them in their registers.
///
/// It asks for no matrix instruction and no plane operation, only barriers and shared memory. A
/// plane takes each stage into its rows of one head in three turns: its units score a block of its
/// rows and the stage's keys each; each then takes the softmax of one whole row; and each sums a
/// block of its rows of the output. The scores and the probabilities cross from one turn to the
/// next through a window of shared memory whose layout puts what the units reach at once on banks
/// of their own.
///
/// Its stages hold the query as it is stored, and a side of the cache stored narrower in the query's
/// element, decoded once a cube; its units widen what they read into the element they sum in, so
/// none computes in an element the device is slow at.
///
/// # Assumptions
///
/// - Every unit of the cube calls its task method together.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedRegistersDualContractMicrokernel {
    #[cube(comptime)]
    plan: CubeStagedRegistersDualContractPlan,
    /// The room its ring of keys and values is laid out in.
    #[cube(comptime)]
    room: RingRoom,
}

#[cube]
impl CubeStagedRegistersDualContractMicrokernel {
    /// One cube's box: `out = softmax(query · keyᵀ · scale) · value` over `steps` of its walk
    /// through the keys, each row over the keys `visible` shows its query and summed with their
    /// distance bias, and each row's logsumexp written where the caller asks for it. The cube meets
    /// on `sync_cube`.
    ///
    /// `cube` is the region the cube owns, its walk the stages of keys, each held as `storage`;
    /// `out`, `logsumexp`, `query`, `key` and `value` are windowed to it.
    ///
    /// # Assumptions
    ///
    /// - `steps.first_step + steps.step_count <= cube.walk().total()`, every step of `steps`
    ///   before its last lies wholly inside `key` and `value`'s `S` run, and `steps` holds every
    ///   key a query of `cube` sees.
    /// - `storage` is this microkernel's ([`stage_storage`](Self::stage_storage)).
    ///
    /// # Guarantees
    ///
    /// - Each row of `out` that sees a key holds its normalized output, and one that sees none
    ///   holds zeros; its row of `logsumexp`, where it is given, holds the log-sum-exp of its
    ///   scores, the least value where it sees no key.
    /// - Writes every row of `out`, and of `logsumexp` where it is given, and no other cell.
    #[allow(clippy::too_many_arguments)]
    pub fn dual_contract<EA: Float>(
        &self,
        cube: &Region,
        out: &Tile,
        logsumexp: &ComptimeOption<Tile>,
        query: &Tile,
        key: &Tile,
        value: &Tile,
        visible: &VisibleSteps,
        steps: StepRange,
        scale: EA,
        #[comptime] storage: StageStorage,
    ) {
        cube_staged_registers_dual_contract_microkernel::<EA>(
            cube,
            out,
            logsumexp,
            query,
            key,
            value,
            visible,
            steps,
            scale,
            comptime!(self.plan),
            comptime!(self.room),
            storage,
        )
    }
}

impl CubeStagedRegistersDualContractMicrokernel {
    /// The levels inside one stage of the cube's walk through `S`, which its routine's placement
    /// states.
    pub fn tiling(&self) -> Levels {
        self.plan.tiling()
    }

    /// Query positions of one head a cube's box holds.
    pub fn seq_q(&self) -> usize {
        self.plan.query_count()
    }

    /// Keys one stage of the ring holds.
    pub fn seq_kv(&self) -> usize {
        self.plan.stage_key_count
    }

    /// How it lays its planes over its box.
    pub fn layout(&self) -> CubePlaneLayout {
        self.plan.layout
    }

    /// The units one plane of its cubes is launched as wide as.
    pub fn plane_width(&self) -> usize {
        self.plan.unit_count
    }

    /// The storage a stage of keys and values over `stage` is held in.
    pub fn stage_storage(&self, stage: &Space) -> StageStorage {
        self.plan.storage(stage)
    }

    /// Bytes of shared memory one cube holds: its staged query, its windows and its ring.
    ///
    /// # Assumptions
    ///
    /// - `hw` and `item` are those it was resolved for.
    ///
    /// # Guarantees
    ///
    /// - Counts every byte its [`dual_contract`](Self::dual_contract) task declares in shared memory.
    pub fn shared_memory(&self, hw: &Hardware, item: &DualContractWorkItem) -> usize {
        self.held_across_walk(hw, item) + self.ring(hw, item).bytes()
    }
}

impl core::fmt::Display for CubeStagedRegistersDualContractMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        core::fmt::Display::fmt(&self.plan, f)
    }
}

impl Microkernel for CubeStagedRegistersDualContractMicrokernel {
    type WorkItem = DualContractWorkItem;
    type Settings = CubeStagedRegistersDualContractMicrokernelSettings;
    type Operand = DualContractOperand;
    type CubeSpace = Space;

    const DECLINE: &'static str = "a cube staging for its units' registers asks nothing of the \
         instructions, and contracts a head and a value dim of at least one";

    /// Its [`RACED`](CubeStagedRegistersDualContractMicrokernelSettings::RACED) cubes, the same on
    /// every device.
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        Self::Settings::RACED.to_vec()
    }

    /// The cube the settings size, then the same with half as many heads, down to one, each only
    /// where a cube of `hw` holds it; the cube of one head comes back even where none does, for the
    /// launch to name what the device lacks. Its ring is laid out in what its query and its windows
    /// leave of the shared memory.
    fn candidates(
        hw: &Hardware,
        item: &DualContractWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        CubeStagedRegistersDualContractPlan::new(hw, settings, item)
            .into_iter()
            .flat_map(CubeStagedRegistersDualContractPlan::halving_heads)
            .map(|plan| Self::placed_on(plan, hw, item))
            .filter(|cube| cube.plan.layout.heads == 1 || cube.fits(hw, item))
    }

    fn vectorize(&self, _: &Space, vectorization: &mut Vectorization<DualContractOperand>) {
        for requirement in self.plan.requirements() {
            vectorization.require(requirement);
        }
    }

    /// Its ring: its box of the query, and every key and value of the walk, read once and staged,
    /// what its units read back of them, and the windows its scores and probabilities cross; and
    /// its units' vector arithmetic.
    fn estimate(
        &self,
        item: &DualContractWorkItem,
        cube_space: &Space,
        planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        estimate.staging = Some(self.staging(item, cube_space));
        estimate.work = Some(UnitWork {
            instruction: ArithmeticInstruction::Vector,
            registers: self.registers(item, planes).min(UNIT_REGISTERS),
        });
    }
}

impl DualContractMicrokernel for CubeStagedRegistersDualContractMicrokernel {
    /// Each side as it is stored: the keys along the head dim, the values along theirs.
    fn cache_order(&self) -> CacheOrder {
        CacheOrder::AS_STORED
    }

    /// A side of the cache narrower than the query in the query's element.
    fn served(&self, item: &DualContractWorkItem) -> DualContractWorkItem {
        served(item)
    }
}

impl CubeStagedRegistersDualContractMicrokernel {
    /// Whether a cube of `hw` holds its units and its shared memory.
    fn fits(&self, hw: &Hardware, item: &DualContractWorkItem) -> bool {
        self.plan.layout.planes() * self.plan.unit_count
            <= hw.properties.hardware.max_units_per_cube as usize
            && self.shared_memory(hw, item) <= hw.shared_memory_budget()
    }

    /// `plan` on `hw`, its ring's room what the rest of its shared memory leaves.
    fn placed_on(
        plan: CubeStagedRegistersDualContractPlan,
        hw: &Hardware,
        item: &DualContractWorkItem,
    ) -> Self {
        let unplaced = Self {
            plan,
            room: RingRoom {
                stage_bytes: 0,
                budget_bytes: 0,
            },
        };
        let stage_bytes = unplaced
            .staged_cache(hw, item)
            .iter()
            .map(|side| side.bytes(hw, OperandSource::Direct, &unplaced.cache_storage()))
            .sum();
        let budget_bytes = hw
            .shared_memory_budget()
            .saturating_sub(unplaced.held_across_walk(hw, item));
        Self {
            plan,
            room: RingRoom {
                stage_bytes,
                budget_bytes,
            },
        }
    }

    /// The storage of a stage of keys and values, over its own box.
    fn cache_storage(&self) -> StageStorage {
        self.stage_storage(&Space::new(&[
            (B, 1),
            (KV, 1),
            (S, self.plan.stage_key_count),
            (D, self.plan.head_dim_count),
            (DV, self.plan.value_dim_count),
        ]))
    }

    /// Its stages of keys and values of `item`, each decoded by its fill where the plan says, moved
    /// by the engine the tile chooses for it on `hw`.
    fn staged_cache(&self, hw: &Hardware, item: &DualContractWorkItem) -> [StagedOperand; 2] {
        let [key, value] = served(item).stage(self.plan.stage_key_count, CacheOrder::AS_STORED);
        let side = |operand: StagedOperand, stored: ElemType, decodes: bool| {
            let operand = match decodes {
                true => StagedOperand {
                    element: self.plan.decoded,
                    ..operand.decoded_by_fill(stored.size_bits())
                },
                false => operand,
            };
            let operand = match item.cache {
                DualContractCacheKind::Pages { .. } => operand.without_register_fetch(),
                DualContractCacheKind::Sequences | DualContractCacheKind::Packed => operand,
            };
            operand.moved_on(hw)
        };
        [
            side(key, item.elements.rhs0, self.plan.decodes_keys),
            side(value, item.elements.rhs1, self.plan.decodes_values),
        ]
    }

    /// How the tile lays out its ring of keys and values of `item` on `hw`.
    fn ring(&self, hw: &Hardware, item: &DualContractWorkItem) -> RingLayout {
        let fill = StagedOperand::ring_fill(&self.staged_cache(hw, item));
        RingLayout::new(self.room, self.plan.pipelining, fill)
    }

    /// Bytes of shared memory one cube holds from its first stage to its last: its staged query, the
    /// window of its scores and the one of its rows' factors.
    fn held_across_walk(&self, hw: &Hardware, item: &DualContractWorkItem) -> usize {
        let bytes = |operand: StagedOperand| {
            let storage = self.plan.storage(&operand.space);
            operand.bytes(hw, OperandSource::Direct, &storage)
        };
        let (heads, queries) = (self.plan.layout.heads, self.plan.query_count());
        let scores = StagedOperand::new(item.sum, self.plan.score_space(), Q);
        let factors = StagedOperand::new(item.sum, Space::new(&[(G, heads), (Q, queries)]), Q);
        [item.staged_query(heads, queries), scores, factors]
            .map(bytes)
            .into_iter()
            .sum()
    }

    /// 32-bit registers one unit of `planes` keeps its work in, beside its share of a stage's fill.
    fn registers(&self, item: &DualContractWorkItem, planes: CubePlanes) -> u32 {
        let units = planes.count * planes.width;
        let fill = served(item)
            .stage(self.plan.stage_key_count, CacheOrder::AS_STORED)
            .into_iter()
            .map(|side| side.fill_registers(units))
            .fold(FillRegisters::default(), FillRegisters::beside);
        self.plan.registers_per_unit() + fill.in_ring(self.ring_shape()) as u32
    }

    /// Its ring at its largest: a slot for every stage in flight.
    fn ring_shape(&self) -> RingShape {
        let in_flight = self.plan.pipelining.stage_count();
        RingShape {
            in_flight,
            slot_count: in_flight,
            held: false,
        }
    }

    /// One cube's staging of `item` over `cube_space`: what its units write into shared memory and
    /// read back from it, beside what they read once from the buffers.
    fn staging(&self, item: &DualContractWorkItem, cube_space: &Space) -> CubeStaging {
        let plan = &self.plan;
        let served = served(item);
        let mut staging = self.staging_count(item).staging(item, cube_space);
        let stages = staging.stages;
        let units = plan.layout.planes() * plan.unit_count;
        let bytes = |values: usize, element: ElemType| (values * element.size()) as u64;

        let rows = plan.layout.planes() * plan.unit_count;
        let staged = bytes(
            plan.stage_key_count * plan.head_dim_count,
            served.elements.rhs0,
        ) + bytes(
            plan.stage_key_count * plan.value_dim_count,
            served.elements.rhs1,
        );
        let window = bytes(rows * plan.stage_key_count, item.sum);

        let scored = bytes(
            plan.units_along_keys * plan.head_dim_count,
            served.elements.lhs,
        ) + bytes(
            plan.unit_key_count() * plan.head_dim_count,
            served.elements.rhs0,
        );
        let summed = bytes(plan.units_along_values * plan.stage_key_count, item.sum)
            + bytes(
                plan.unit_value_count() * plan.stage_key_count,
                served.elements.rhs1,
            );

        staging.shared_writes =
            stages * (staged + 2 * window) + bytes(rows * plan.head_dim_count, served.elements.lhs);
        staging.shared_reads = stages * (units as u64 * (scored + summed) + window);
        staging
    }

    /// What one cube reads of each operand: its box of the query and every key and value of its
    /// walk, once for all its planes.
    fn staging_count(&self, item: &DualContractWorkItem) -> DualContractStagingCount {
        let engineless = served(item).stage(self.plan.stage_key_count, CacheOrder::AS_STORED);
        let fill = [
            (self.plan.decodes_keys, item.elements.rhs0),
            (self.plan.decodes_values, item.elements.rhs1),
        ];
        let staged: Vec<StagedOperand> = engineless
            .into_iter()
            .zip(fill)
            .map(|(side, (decodes, stored))| match decodes {
                true => side.decoded_by_fill(stored.size_bits()),
                false => side,
            })
            .collect();
        DualContractStagingCount {
            seq_kv: self.plan.stage_key_count,
            ring: self.ring_shape(),
            engine: StagedOperand::stage_engine(&staged),
            fill: StagedOperand::stage_fill(&staged),
            runs: DualContractOperands {
                lhs: item.head_dim,
                rhs0: item.head_dim,
                rhs1: item.val_dim,
                out: item.val_dim,
            },
            readers: DualContractOperands {
                lhs: 1,
                rhs0: 1,
                rhs1: 1,
                out: 1,
            },
        }
    }
}
