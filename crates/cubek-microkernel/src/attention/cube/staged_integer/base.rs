use super::microkernel::cube_staged_integer_attention_microkernel;
use super::plan::{CubeStagedIntegerAttentionPlan, served};
use super::rounding::VALUES_PER_SCALE;
use super::settings::CubeStagedIntegerAttentionMicrokernelSettings;
use crate::attention::cube::CubePlaneLayout;
use crate::attention::{
    AttentionMicrokernel, AttentionOperand, AttentionOperands, AttentionStagingCount,
    AttentionWorkItem, CacheOrder, StepRange, VisibleKeys,
};
use cubecl::tile::launch::{CopyEngine, Decline, MoveFill, Vectorization};
use cubecl::tile::{Levels, Region, Space, Tile};
use cubecl::{self as cubecl, CubeType, IntoRuntime, cube, prelude::*};
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, CubeStaging, KernelEstimate, Microkernel, UnitWork,
};
use cubek_std::{Hardware, UNIT_REGISTERS};

/// A box of queries of some heads of the group a cube owns, scored in 8-bit integers: every
/// [`VALUES_PER_SCALE`](Self::VALUES_PER_SCALE) values of a query and of a key are rounded under a
/// scale of their own, their largest magnitude over 127, and their dot is summed four pairs an
/// instruction. The values, the softmax and the output are not rounded.
///
/// The cube rounds each stage's keys once for all its planes. A row that holds a NaN or an infinity
/// scores NaN, and one of zeros scores zero.
///
/// It asks for no matrix instruction. The units of a plane share the keys of a row and meet on
/// `sync_plane`, so it asks for plane operations at one width.
///
/// # Assumptions
///
/// - Every unit of the cube calls its task method together.
#[derive(CubeType, IntoRuntime, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeStagedIntegerAttentionMicrokernel {
    #[cube(comptime)]
    plan: CubeStagedIntegerAttentionPlan,
}

#[cube]
impl CubeStagedIntegerAttentionMicrokernel {
    /// One cube's box: `out = softmax(query · keyᵀ · scale) · value` over `steps` of its walk
    /// through the keys, the dots taken of the rounded rows, each row over the keys `visible` shows
    /// its query and summed with their distance bias, and each row's logsumexp written where the
    /// caller asks for it. The cube meets on `sync_cube`.
    ///
    /// `cube` is the region the cube owns, its walk the stages of keys; `out`, `logsumexp`, `query`,
    /// `key` and `value` are windowed to it.
    ///
    /// # Assumptions
    ///
    /// - `steps.first_step + steps.step_count <= cube.walk().total()`, and `steps` holds every key a
    ///   query of `cube` sees.
    ///
    /// # Guarantees
    ///
    /// - Each row of `out` that sees a key holds its normalized output, and one that sees none
    ///   holds zeros; its row of `logsumexp`, where it is given, holds the log-sum-exp of its
    ///   scores, the least value where it sees no key.
    /// - Writes every row of `out`, and of `logsumexp` where it is given, and no other cell.
    #[allow(clippy::too_many_arguments)]
    pub fn attention<EA: Float>(
        &self,
        cube: &Region,
        out: &Tile,
        logsumexp: &ComptimeOption<Tile>,
        query: &Tile,
        key: &Tile,
        value: &Tile,
        visible: &VisibleKeys,
        steps: StepRange,
        scale: EA,
    ) {
        cube_staged_integer_attention_microkernel::<EA>(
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
        )
    }
}

impl CubeStagedIntegerAttentionMicrokernel {
    /// Values of a query, and of a key, it rounds under one scale: the head dims it takes are
    /// multiples of it.
    pub const VALUES_PER_SCALE: usize = VALUES_PER_SCALE;

    /// The levels inside one stage of the cube's walk through `S`, which its routine's placement
    /// states.
    pub fn tiling(&self) -> Levels {
        self.plan.tiling()
    }

    /// Query positions of one head a cube's box holds.
    pub fn seq_q(&self) -> usize {
        self.plan.query_count()
    }

    /// Keys one stage holds.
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

    /// Bytes of shared memory one cube holds.
    pub fn shared_memory(&self) -> usize {
        self.plan.shared_memory()
    }
}

impl core::fmt::Display for CubeStagedIntegerAttentionMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        core::fmt::Display::fmt(&self.plan, f)
    }
}

impl Microkernel for CubeStagedIntegerAttentionMicrokernel {
    type WorkItem = AttentionWorkItem;
    type Settings = CubeStagedIntegerAttentionMicrokernelSettings;
    type Operand = AttentionOperand;
    type CubeSpace = Space;

    const DECLINE: &'static str = "a cube scoring rounded keys shares its rows, its keys and its \
         values evenly between the units of a plane, each holding a row's codes in registers: no \
         plane of this device cuts the head dim and the value dim so";

    /// Its [`RACED`](CubeStagedIntegerAttentionMicrokernelSettings::RACED) cubes, the same on every
    /// device.
    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        Self::Settings::RACED.to_vec()
    }

    /// # Errors
    ///
    /// A head dim [`VALUES_PER_SCALE`](Self::VALUES_PER_SCALE) does not divide.
    fn admits(item: &AttentionWorkItem) -> Result<(), Decline> {
        match item.head_dim.is_multiple_of(VALUES_PER_SCALE) {
            true => Ok(()),
            false => Err(Decline::Unserved {
                why: "a cube scoring rounded keys rounds as many values of a row under each scale, \
                      which the head dim is no multiple of",
            }),
        }
    }

    /// The cube the settings size, then the same on half as many planes, down to one, each only where
    /// a cube of `hw` holds it; the cube of one plane comes back even where none does, for the launch
    /// to name what the device lacks.
    fn candidates(
        hw: &Hardware,
        item: &AttentionWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        CubeStagedIntegerAttentionPlan::halving_planes(hw, settings, item)
            .map(|plan| Self { plan })
            .filter(|cube| cube.plan.layout.planes() == 1 || cube.fits(hw))
    }

    fn vectorize(&self, _: &Space, vectorization: &mut Vectorization<AttentionOperand>) {
        for requirement in self.plan.requirements() {
            vectorization.require(requirement);
        }
    }

    /// Its box of the query, and every key and value of the walk read once a cube; the codes, the
    /// scales, the values and the probabilities its units write into shared memory and read back;
    /// and its two products, the scores in packed dots and the values in vector arithmetic.
    fn estimate(
        &self,
        item: &AttentionWorkItem,
        cube_space: &Space,
        _planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        estimate.staging = Some(self.staging(item, cube_space));
        estimate.work = Some(UnitWork {
            instruction: ArithmeticInstruction::PackedDotAndVector {
                packed_dot_count: item.head_dim as u32,
                vector_count: item.val_dim as u32,
            },
            registers: self.plan.registers_per_unit().min(UNIT_REGISTERS),
        });
    }
}

impl AttentionMicrokernel for CubeStagedIntegerAttentionMicrokernel {
    /// Each side as it is stored: the keys along the head dim, the values along theirs.
    fn cache_order(&self) -> CacheOrder {
        CacheOrder::AS_STORED
    }

    /// A side of the cache stored in 8 bits in the element its values are staged in.
    fn served(&self, item: &AttentionWorkItem) -> AttentionWorkItem {
        served(item)
    }
}

impl CubeStagedIntegerAttentionMicrokernel {
    /// Whether a cube of `hw` holds its units and its shared memory.
    fn fits(&self, hw: &Hardware) -> bool {
        self.plan.layout.planes() * self.plan.unit_count
            <= hw.properties.hardware.max_units_per_cube as usize
            && self.shared_memory() <= hw.shared_memory_budget()
    }

    /// One cube's staging of `item` over `cube_space`: what its units write into shared memory and
    /// read back from it, beside what they read once from the buffers.
    fn staging(&self, item: &AttentionWorkItem, cube_space: &Space) -> CubeStaging {
        let staging = self.staging_count(item).staging(item, cube_space);
        let units = self.plan.layout.planes() * self.plan.unit_count;
        CubeStaging {
            shared_writes: staging.stages * self.plan.stage_writes(),
            shared_reads: staging.stages * units as u64 * self.plan.unit_stage_reads(),
            ..staging
        }
    }

    /// What one cube reads of each operand: its box of the query and every key and value of its
    /// walk, once for all its planes, decoded or rounded by its units before they are staged.
    fn staging_count(&self, item: &AttentionWorkItem) -> AttentionStagingCount {
        AttentionStagingCount {
            seq_kv: self.plan.stage_key_count,
            ring: AttentionStagingCount::UNPIPELINED,
            engine: CopyEngine::Units,
            fill: match self.plan.decodes_keys {
                true => MoveFill::Decoded {
                    value_bits: item.elements.key.size_bits(),
                },
                false => MoveFill::Converted,
            },
            runs: AttentionOperands {
                query: item.head_dim,
                key: item.head_dim,
                value: item.val_dim,
                out: item.val_dim,
            },
            readers: AttentionOperands {
                query: 1,
                key: 1,
                value: 1,
                out: 1,
            },
        }
    }
}
