//! The device as a routine sees it: cubecl's properties, read as they are, and the questions a
//! routine asks of them.

use core::cmp::Reverse;
use std::sync::Arc;

use crate::routine::LaunchSettings;
use cubecl::tile::launch::{CopyEngine, Decline, MoveDestination, MoveSource};
use cubecl::tile::layout::Stagger;
use cubecl::{
    CubeCount, CubeDim,
    client::Client,
    cmma::MatrixIdent,
    features::{AtomicUsage, MmaConfig, Plane, ScaledMmaConfig},
    ir::{
        DeviceProperties, ElemType, FloatKind, TargetProperties, Type, UIntKind, VectorRegisters,
    },
    quant::scheme::{QuantScheme, QuantValue},
    tile::BlockScaledOperands,
};

/// The device, as the routines see it.
///
/// A value rather than a client, so a routine's geometry is unit-tested against a device that is
/// not in the room. Cloning one costs a count increment: the properties are the client's own.
#[derive(Clone, Debug)]
pub struct Hardware {
    /// What the runtime reports about the device. Every capability and limit a routine adapts to
    /// is read here, as cubecl states it.
    pub properties: Arc<DeviceProperties>,
    /// What the compiler targets on it: how its matrix instructions lay their registers. A
    /// decision the tile layer makes reads it beside the properties, as a kernel does compiling.
    pub target: Arc<TargetProperties>,
    /// Whether an `mma` accumulator holds its cells where the `A` operand of a contraction as
    /// deep as it is wide holds them, and a run of accumulators along a deeper contraction where
    /// its `A` holds them one after another, so a product contracted again reads them as that
    /// operand in the same registers (the tile DSL's `accumulators_as_a`).
    ///
    /// True on CUDA, on Metal, whose simdgroup matrix gives every lane two cells of one row in
    /// each operand, and on RDNA, which runs its instruction transposed: RDNA3 reads a row's
    /// cells across the halves of its wave. False on CDNA, whose accumulator runs down its
    /// columns. Read off [`target`](Self::target)
    /// ([`MmaProperties::accumulator_as_a`](cubecl::ir::MmaProperties::accumulator_as_a)).
    pub accumulator_as_a: bool,
}

/// Bytes one coalesced memory transaction moves on the GPUs cubek has met: 128 on CUDA, HIP,
/// Metal and Vulkan hardware alike, at wave32 and wave64. A property of the memory system, not of
/// the plane width that fetches through it.
pub const GPU_TRANSACTION_BYTES: usize = 128;

/// A CPU's transaction is its cache line: 64 bytes on every x86 and Apple core a CPU runtime
/// runs on.
pub const CPU_CACHE_LINE_BYTES: usize = 64;

/// How a device runs a launch's units, which decides what a cube's layout of units is judged by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnitDispatch {
    /// Each of `cores` runs one unit of every cube in turn, as a CPU runtime's threads do, so a
    /// launch lasts as long as its busiest unit. They are physical cores: the runtime gives a
    /// launch's first units one core each before it reaches a core's second hardware thread.
    Sweeping { cores: usize },
    /// The cubes are spread over the device's workers, each run by its own units, as on a GPU.
    Spread,
}

impl Hardware {
    /// The device `properties` describe, compiling for `target`.
    pub fn new(properties: Arc<DeviceProperties>, target: &TargetProperties) -> Self {
        let mma = &target.mma;
        Self {
            properties,
            accumulator_as_a: mma.accumulator_as_a().is_some(),
            target: Arc::new(target.clone()),
        }
    }

    /// The device `client` runs on, compiling for its target.
    pub fn from_client(client: &Client) -> Self {
        Self::new(client.properties_shared(), client.target_properties())
    }

    /// The exact plane width, for a kernel whose correctness depends on one.
    ///
    /// The only way a routine reaches a plane width, and fallible, because both shortcuts are
    /// wrong. `plane_size_max > 1` does not mean planes work: the wgpu runtime reports
    /// `8..=128` for an adapter with no subgroups at all, and a `plane_sum` there is undefined.
    /// And `plane_size_max` is not the width: wgpu reports a range on AMD RDNA (32 to 64) and
    /// Intel (8 to 32), and a cube sized to the max sums over a fraction of each row.
    ///
    /// # Errors
    ///
    /// [`Decline::PlanesUnavailable`] without plane operations, [`Decline::ImprecisePlaneDim`]
    /// where the runtime reports a range.
    pub fn plane_dim(&self) -> Result<u32, Decline> {
        let hardware = &self.properties.hardware;
        if !self.properties.features.plane.contains(Plane::Ops) {
            return Err(Decline::PlanesUnavailable);
        }
        if hardware.plane_size_min != hardware.plane_size_max {
            return Err(Decline::ImprecisePlaneDim {
                min: hardware.plane_size_min,
                max: hardware.plane_size_max,
            });
        }
        Ok(hardware.plane_size_max)
    }

    /// Units that cooperate as one plane: the device's width where it commits to one, and `1`
    /// where a plane is a single unit.
    ///
    /// The width a derivation asks for. [`plane_dim`](Self::plane_dim) is the width a kernel asks
    /// for when it issues plane instructions; a geometry that only divides a microkernel between
    /// cooperating units gets `1` on a runtime with none, the width the tile engine builds its
    /// cube from there. A single-unit plane is read off what makes it one, a committed width of
    /// one and no plane operations, as cubecl's CPU runtime reports.
    ///
    /// # Errors
    ///
    /// [`plane_dim`](Self::plane_dim)'s, for a fabricated width or a range.
    pub fn plane_size(&self) -> Result<u32, Decline> {
        match self.single_unit_planes() {
            true => Ok(1),
            false => self.plane_dim(),
        }
    }

    /// How the device runs a launch's units: single-unit planes on a device that counts CPU cores
    /// are swept by its physical cores, or by every core it counts where it states no physical
    /// ones.
    pub fn unit_dispatch(&self) -> UnitDispatch {
        let hardware = &self.properties.hardware;
        let cores = hardware.num_cpu_physical_cores.or(hardware.num_cpu_cores);
        match (self.single_unit_planes(), cores) {
            (true, Some(cores)) => UnitDispatch::Sweeping {
                cores: cores.max(1) as usize,
            },
            _ => UnitDispatch::Spread,
        }
    }

    /// The width the engine builds a cube from, whatever the device committed to: sound only
    /// where no dimension of the space rides `Unit` scope.
    ///
    /// cubek builds `cube_dim.x` from `plane_size_max` and asserts only that the dimensions riding
    /// `Unit` scope multiply to it. A cut that hands disjoint work to whole planes has no `Unit`
    /// dimension, so this is the width the launch is going to use rather than a guess about the
    /// device. Units that share an item and sum across each other need
    /// [`plane_size`](Self::plane_size) instead.
    pub fn dispatch_plane_size(&self) -> u32 {
        self.properties.hardware.plane_size_max.max(1)
    }

    /// The most planes of the width the device dispatches that one cube holds: a cube as full as
    /// the device allows. On a CPU runtime, where a plane is one unit, a unit on every core.
    pub fn full_cube_planes(&self) -> usize {
        (self.properties.hardware.max_units_per_cube / self.dispatch_plane_size()).max(1) as usize
    }

    /// A flat cube of `units`, clamped to what the device spawns: for the element-wise kernels
    /// that want a reasonable block, where the count is a throughput preference.
    pub fn cube_dim_1d(&self, units: u32) -> CubeDim {
        CubeDim::new_1d(
            units
                .min(self.properties.hardware.max_units_per_cube)
                .max(1),
        )
    }

    /// Shared memory a cube may claim: the reported maximum, less what the driver reserves for
    /// cube-scoped matrices. Every budget goes through here: reading the maximum directly
    /// over-subscribes on a runtime that reserves, as Vulkan does, and fails the launch.
    pub fn shared_memory_budget(&self) -> usize {
        let hardware = &self.properties.hardware;
        hardware
            .max_shared_memory_size
            .saturating_sub(hardware.cube_mma_reserved_shared_memory)
    }

    /// Independent workers to spread across: a CPU runtime's cores, or a GPU's compute units.
    /// `None` where nothing reports one, and a caller keeps its behaviour there rather than guess.
    pub fn workers(&self) -> Option<u32> {
        let hardware = &self.properties.hardware;
        hardware
            .num_cpu_cores
            .or(hardware.num_streaming_multiprocessors)
    }

    /// Units a launch wants in flight to keep this device busy, or `None` when the device does
    /// not say how wide it is.
    ///
    /// Units, not cubes: a worker hides memory latency behind other units' requests, so one cube
    /// per worker starves it however large the cube, and counting cubes would make the answer
    /// depend on a cube size decided after it. A CPU runtime's units are threads, one per core.
    ///
    /// The per-worker figure is a floor no runtime reports. Two measurements agree on it: a
    /// shared-memory gemv's best target was 8192 units, and the decode attention that measured
    /// fastest on an M2 Pro ran 256 single-plane cubes, also 8192 units, about 431 per worker.
    pub fn units_to_fill(&self) -> Option<u32> {
        const UNITS_PER_GPU_WORKER: u32 = 512;
        let hardware = &self.properties.hardware;
        match hardware.num_cpu_cores {
            Some(cores) => Some(cores.max(1)),
            None => Some(
                hardware
                    .num_streaming_multiprocessors?
                    .saturating_mul(UNITS_PER_GPU_WORKER)
                    .max(1),
            ),
        }
    }

    /// Cubes of `units_per_cube` units that fill this device, or `None` when it does not say how
    /// wide it is. A preference: the grid may exceed it.
    pub fn cubes_to_fill(&self, units_per_cube: u32) -> Option<u32> {
        Some((self.units_to_fill()? / units_per_cube.max(1)).max(1))
    }

    /// How far short of filling this device a launch's grid falls, in halvings: zero where the
    /// grid reaches [`cubes_to_fill`](Self::cubes_to_fill), and zero where the device does not say
    /// how wide it is or the grid is not static. A grid smaller than the device leaves workers
    /// idle whatever the cube does inside.
    pub fn halvings_short_of_filling(&self, settings: &LaunchSettings) -> u32 {
        let CubeCount::Static(x, y, z) = settings.cube_count else {
            return 0;
        };
        let cubes = x.saturating_mul(y).saturating_mul(z).max(1);
        let Some(wanted) = self.cubes_to_fill(settings.units_per_cube()) else {
            return 0;
        };
        (wanted / cubes).max(1).ilog2()
    }

    /// How many values of `elem` one load instruction holds: what a step counts its loads in.
    pub fn load_values(&self, elem: ElemType) -> usize {
        (self.properties.hardware.load_width as usize / elem.size_bits().max(1)).max(1)
    }

    /// How many values of `elem` one vector register holds: a load's, a register being as wide
    /// as a load, within the widest vector the device takes.
    pub fn register_values(&self, elem: ElemType) -> usize {
        self.load_values(elem)
            .min(self.properties.hardware.max_vector_size.max(1))
    }

    /// The vector registers a kernel may keep live, as `elem`s fill them: the runtime's count, or
    /// [`ASSUMED_VECTOR_REGISTERS`] where it states none.
    pub fn vector_registers(&self, elem: ElemType) -> VectorRegisters {
        let hardware = &self.properties.hardware;
        VectorRegisters::new(hardware, elem.size()).unwrap_or_else(|| {
            let mut assumed = hardware.clone();
            assumed.vector_register_count = Some(ASSUMED_VECTOR_REGISTERS);
            VectorRegisters::new(&assumed, elem.size()).expect("a register count is stated")
        })
    }

    /// The widest vector this device reads `elem` in: its IO width over the element's, capped by
    /// the most components a vector takes. The device's half of a ceiling: a launch reads at the
    /// microkernel's, narrowed until the operands admit it.
    pub fn vector_ceiling(&self, elem: ElemType) -> usize {
        (self.properties.io_width() as usize / elem.size_bits().max(1))
            .max(1)
            .min(self.properties.hardware.max_vector_size.max(1))
    }

    /// Bytes the memory system moves in one transaction, whatever share of them a read wants:
    /// [`GPU_TRANSACTION_BYTES`] on a GPU, [`CPU_CACHE_LINE_BYTES`] on a CPU runtime. No runtime
    /// reports one, so it is stated per kind of runtime.
    ///
    /// What it bounds is waste: a walk whose units read consecutive addresses is coalesced
    /// however many they are, and this decides whether the run they cover per step fills a
    /// transaction.
    pub fn transaction_bytes(&self) -> usize {
        match self.properties.hardware.num_cpu_cores {
            Some(_) => CPU_CACHE_LINE_BYTES,
            None => GPU_TRANSACTION_BYTES,
        }
    }

    /// The distance, in elements, between the starts of consecutive runs of `run` elements of
    /// `elem` laid one after another: a whole and odd number of transactions.
    ///
    /// Odd because a memory system that picks a channel from low power-of-two address bits sends
    /// runs a power of two bytes apart to one channel; an odd step reaches every slot of such an
    /// interleave. It costs at most one transaction of padding a run.
    /// An element that does not divide a transaction lies at no whole pitch: its runs stay back
    /// to back.
    pub fn staggered_pitch(&self, run: usize, elem: ElemType) -> usize {
        let transaction_bits = self.transaction_bytes() * u8::BITS as usize;
        Stagger::new(transaction_bits, elem.size_bits()).map_or(run, |stagger| stagger.pitch(run))
    }

    /// Planes per cube for a plane-parallel launch of `working_units` units: on a CPU runtime
    /// capped at the core count, on a GPU a power of two up to eight, and never a cube of no
    /// unit on a device whose unit budget is narrower than its plane.
    pub fn plane_count_per_cube(&self, working_units: usize, plane_dim: u32) -> u32 {
        const NUM_PLANE_MAX: u32 = 8;
        let hardware = &self.properties.hardware;
        let plane_count = match hardware.num_cpu_cores {
            Some(num_cores) => num_cores.min(working_units as u32),
            None => {
                let plane_count_max = (working_units / plane_dim as usize).max(1);
                2u32.pow(NUM_PLANE_MAX.ilog2().min(plane_count_max.ilog2()))
            }
        };
        let max_plane_per_cube = (hardware.max_units_per_cube / plane_dim).max(1);
        plane_count.min(max_plane_per_cube).max(1)
    }

    /// The tallest cube, in planes of `plane_size`, the device spawns once the plane width has
    /// taken `cube_dim.x`: the cap on `cube_dim.y`.
    ///
    /// A budget, not a preference. A bound that lowers what the caller asked for would also erase
    /// the differences between the values autotune measures, so what a taller cube is worth is
    /// measured and only what the device can spawn is stated here.
    pub fn strip_budget(&self, plane_size: usize) -> usize {
        let hardware = &self.properties.hardware;
        let cube = hardware.max_units_per_cube as usize / plane_size.max(1);
        cube.min(hardware.max_cube_dim.1 as usize).max(1)
    }

    /// Whether a cube's shared memory takes an atomic add on an `f32`: what a cube-scope
    /// microkernel sums its planes' partials through.
    pub fn shared_f32_atomic_add(&self) -> bool {
        self.properties
            .shared_atomic_type_usage(Type::atomic(ElemType::Float(FloatKind::F32)))
            .contains(AtomicUsage::Add)
    }

    /// Whether distinct cubes within one launch can exchange global storage writes through an
    /// atomic `u32` arrival counter: requires device-scope memory visibility and global `u32`
    /// atomic add and load/store operations.
    pub fn supports_cube_meeting(&self) -> bool {
        let counter = Type::atomic(ElemType::UInt(UIntKind::U32));
        self.properties.features.device_memory_scope
            && self
                .properties
                .atomic_type_usage(counter)
                .is_superset(AtomicUsage::Add | AtomicUsage::LoadStore)
    }

    /// Whether the device offers any matrix instruction, a cmma or a manual MMA: what a plane that
    /// holds fragments contracts through. The CPU runtime offers none.
    pub fn offers_matrix_instruction(&self) -> bool {
        let matmul = &self.properties.features.matmul;
        !matmul.cmma.is_empty() || !matmul.mma.is_empty()
    }

    /// Whether a stage may be filled by the TMA engine: the bulk tensor copy, and the barriers its
    /// copies land on, as the tile DSL asks ([`CopyEngine::runs_on`]).
    pub fn bulk_tensor_copy(&self) -> bool {
        CopyEngine::Tma.runs_on(&self.properties).is_ok()
    }

    /// Whether the device contracts 8-bit floats through its manual matrix instruction, whose units
    /// load the values they hold.
    pub fn contracts_fp8_in_registers(&self) -> bool {
        let fp8 = |element| {
            matches!(
                element,
                ElemType::Float(FloatKind::E4M3) | ElemType::Float(FloatKind::E5M2)
            )
        };
        let calls = &self.properties.features.matmul.mma;
        calls
            .iter()
            .any(|call| fp8(call.a_type) && fp8(call.b_type))
    }

    /// Whether a stage may be filled by the units' async copies: the copy engine, and the
    /// barriers its copies land on, as the tile DSL asks ([`CopyEngine::runs_on`]).
    pub fn unit_async_copy(&self) -> bool {
        CopyEngine::AsyncCopy.runs_on(&self.properties).is_ok()
    }

    /// The engine the tile's Lowering moves `source` into its stage with on this device: every
    /// engine decision a kernel selection makes, the tensor maps a launch binds included, is this
    /// one, so the two never disagree.
    pub fn stage_engine(&self, source: &MoveSource, destination: &MoveDestination) -> CopyEngine {
        CopyEngine::for_move(&self.properties, source, destination)
    }
}

impl Hardware {
    /// Whether a plane is a single unit: a committed width of one and no plane operations.
    fn single_unit_planes(&self) -> bool {
        let hardware = &self.properties.hardware;
        !self.properties.features.plane.contains(Plane::Ops)
            && hardware.plane_size_min == 1
            && hardware.plane_size_max == 1
    }
}

impl From<&Client> for Hardware {
    fn from(client: &Client) -> Self {
        Self::new(client.properties_shared(), client.target_properties())
    }
}

/// The ranking of a device's fragment contractions: an iterator over one of cubecl's
/// `MatmulFeatures` sets (`cmma`, `mma`), narrowed and ordered the way a routine picks from it.
pub trait Instructions: Iterator<Item = MmaConfig> + Clone {
    /// The shapes multiplying `lhs` by `rhs` into `acc`, the accumulate element: a half-precision
    /// output accumulates in `f32` and casts on drain, so asking with the stored type hides the
    /// `f16 × f16 → f32` shape a product wants.
    fn for_triple(self, lhs: ElemType, rhs: ElemType, acc: ElemType) -> impl Instructions {
        self.filter(move |c| c.a_type == lhs && c.b_type == rhs && c.cd_type == acc)
    }

    /// The shapes an attention contracts both its products on, for operands of `elem`:
    /// `elem × elem → f32`. The score is that triple because its operands are; the mix is that
    /// triple because the probabilities are cast to the operands' element before it, the softmax
    /// staying at `f32`.
    fn for_attention(self, elem: ElemType) -> impl Instructions {
        self.for_triple(elem, elem, ElemType::Float(FloatKind::F32))
    }

    /// The largest block offered, by area and then by depth: the reuse a block buys grows with
    /// the block. `None` where nothing is offered.
    fn largest(self) -> Option<MmaConfig> {
        self.max_by_key(|shape| (shape.m as usize * shape.n as usize, shape.k))
    }

    /// Every shape, the one that contracts the most per call first: by `m · n · k`, then the
    /// squarest, then by `m`, `n` and `k`. Among shapes contracting as much, a square one reads a
    /// rhs laid along `k` as well as one laid along `n`, where a wide one reads it in narrow
    /// strips: on an RTX 2060, `16×16×16` beats `8×32×16` on a col weight and ties it on a row
    /// one. Each next shape is the least one ranked after the last, so nothing is allocated.
    fn largest_first(self) -> impl Iterator<Item = MmaConfig> {
        let first = self.clone().min_by_key(size_rank);
        core::iter::successors(first, move |last| {
            self.clone()
                .filter(|shape| size_rank(shape) > size_rank(last))
                .min_by_key(size_rank)
        })
    }

    /// These shapes less every one offered beside a deeper one of the same tile and elements: the
    /// deeper contracts the tile in fewer calls. The shallower stays in the device's set for what
    /// reads its operand from accumulators of that tile too few to fill the deeper, as an
    /// attention's value from a score one fragment wide.
    fn deepest(self) -> impl Instructions {
        let offered = self.clone();
        self.filter(move |shape| {
            !offered.clone().any(|other| {
                other.k > shape.k
                    && MmaConfig {
                        k: shape.k,
                        ..other
                    } == *shape
            })
        })
    }
}

impl<I: Iterator<Item = MmaConfig> + Clone> Instructions for I {}

/// [`Instructions::largest_first`]'s order, the shape itself breaking a tie so every shape has
/// its own place.
#[allow(clippy::type_complexity)]
fn size_rank(shape: &MmaConfig) -> (Reverse<usize>, usize, u32, u32, u32, MmaConfig) {
    let (m, n, k) = (shape.m as usize, shape.n as usize, shape.k as usize);
    (
        Reverse(m * n * k),
        m.abs_diff(n),
        shape.m,
        shape.n,
        shape.k,
        *shape,
    )
}

/// The fragment contractions cubek's own transport over the matrix intrinsics (`mma`) runs on
/// `hw` over values that mean something alone: the runtime's `mma` set, without its unscaled `e2m1`
/// shapes, since an `e2m1` value means nothing without the scale of its block. The block-scaled
/// instructions, which read packed codes under their scales as they lie, are
/// [`block_scaled_mma`]'s.
pub fn manual_mma(hw: &Hardware) -> impl Instructions + '_ {
    let e2m1 = ElemType::Float(FloatKind::E2M1);
    hw.properties
        .features
        .matmul
        .mma
        .iter()
        .copied()
        .filter(move |config| config.a_type != e2m1 && config.b_type != e2m1)
}

/// A block-scaled instruction of the device, as cubek's own transport runs it on the stored words
/// as they lie: its shape over the codes each input stores, and the form its operands take.
///
/// The runtime states an `e2m1` operand as the `e2m1x2` pairs a register holds; the shape states
/// it as the `e2m1` codes a work item stores, so a step is sized in values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlockScaledMma {
    /// The `m × n × k` the instruction contracts, over the codes each input stores, summing in
    /// its `cd_type`.
    pub shape: MmaConfig,
    /// What the instruction takes: each input's codes as its registers hold them, the scales'
    /// type, and the values of `k` one scale covers.
    pub form: BlockScaledOperands,
}

impl BlockScaledMma {
    /// Bytes one register of the instruction holds, each byte one element: a code or an `e2m1x2`
    /// pair of them.
    const REGISTER_BYTES: usize = 4;

    /// The instruction `config` runs, where its operands are floats.
    pub fn of(config: &ScaledMmaConfig) -> Option<Self> {
        let form = BlockScaledOperands::of(config)?;
        Some(Self {
            shape: MmaConfig {
                a_type: ElemType::Float(stored_code(form.lhs)),
                b_type: ElemType::Float(stored_code(form.rhs)),
                cd_type: config.cd_type,
                m: config.m,
                n: config.n,
                k: config.k,
            },
            form,
        })
    }

    /// `self` with its `B` stored as packed `e2m1` and widened to `e4m3` bytes as each fragment
    /// loads, where the instruction's `B` is `e4m3`: an MXFP4 weight under an 8-bit activation.
    /// Its `shape` states the stored codes, a `k` of 32 over `e2m1`, which no device lists.
    pub fn widening_rhs(&self) -> Option<Self> {
        let stored = Some(QuantValue::E2M1);
        self.form.widens(MatrixIdent::B, stored).then_some(Self {
            shape: MmaConfig {
                b_type: ElemType::Float(FloatKind::E2M1),
                ..self.shape
            },
            form: self.form,
        })
    }

    /// Whether the `B` is stored as packed `e2m1` words and widened as it loads
    /// ([`widening_rhs`](Self::widening_rhs)).
    pub fn widens_rhs(&self) -> bool {
        let stored =
            (self.shape.b_type == ElemType::Float(FloatKind::E2M1)).then_some(QuantValue::E2M1);
        self.form.widens(MatrixIdent::B, stored)
    }

    /// Whether the instruction reads, as the `lhs` input or the other, codes stored as `values`
    /// under a scale every `block` of `k`. A code narrower than a byte held one a byte
    /// (`REGISTER_BYTES`) is no word a packed input stores.
    pub fn holds(&self, lhs: bool, values: ElemType, block: usize) -> bool {
        let (code, kind) = match lhs {
            true => (self.shape.a_type, self.form.lhs),
            false => (self.shape.b_type, self.form.rhs),
        };
        code == values
            && block == self.form.block_value_count
            && ElemType::Float(kind).size_bits() == 8
    }

    /// Whether the instruction reads, as the `lhs` input or the other, codes packed under
    /// `scheme` with a scale every `block` of `k`: the scheme's value its code, as many to a stored
    /// word as one of its registers holds, under block scales of its scale type. A per-tensor
    /// scale above the blocks is the product's to apply, so the scheme may carry one or not.
    pub fn takes(&self, lhs: bool, scheme: &QuantScheme, block: usize) -> bool {
        let kind = match lhs {
            true => self.form.lhs,
            false => self.form.rhs,
        };
        // A widened operand is stored two codes to each register byte.
        let widened = 1 + usize::from(!lhs && self.widens_rhs());
        let register_codes =
            Self::REGISTER_BYTES * BlockScaledOperands::values_per_element(kind) * widened;
        let block_scales = scheme
            .levels()
            .next()
            .map(|level| ElemType::from_scale_dtype(level.dtype));
        value_element(scheme.value).is_some_and(|values| self.holds(lhs, values, block))
            && !scheme.value.is_index()
            && scheme.num_quants() == register_codes
            && block_scales == Some(ElemType::Float(self.form.scales))
    }
}

/// The block-scaled instructions `hw` offers ([`BlockScaledMma`]).
pub fn block_scaled_mma(hw: &Hardware) -> impl Iterator<Item = BlockScaledMma> + Clone + '_ {
    hw.properties
        .features
        .matmul
        .scaled_mma
        .iter()
        .filter_map(BlockScaledMma::of)
}

/// The block-scaled instructions `hw` offers over inputs packed under `lhs` and `rhs`, each with
/// its scale block along `k`, summing in `f32`, the largest first ([`BlockScaledMma::takes`]).
pub fn block_scaled_for<'a>(
    hw: &'a Hardware,
    (lhs, lhs_block): (&'a QuantScheme, usize),
    (rhs, rhs_block): (&'a QuantScheme, usize),
) -> impl Iterator<Item = BlockScaledMma> + 'a {
    let mut offered: Vec<_> = block_scaled_mma(hw)
        .flat_map(|instruction| [Some(instruction), instruction.widening_rhs()])
        .flatten()
        .filter(move |instruction| {
            instruction.shape.cd_type == ElemType::Float(FloatKind::F32)
                && instruction.takes(true, lhs, lhs_block)
                && instruction.takes(false, rhs, rhs_block)
        })
        .collect();
    offered.sort_by_key(|instruction| size_rank(&instruction.shape));
    offered.into_iter()
}

/// NVFP4 as a block-scaled instruction takes it: `e2m1` pairs under an `e4m3` scale every
/// sixteen of `k`. A preset, for a caller that asks after the format by name.
pub const NVFP4_FORM: BlockScaledOperands = BlockScaledOperands {
    lhs: FloatKind::E2M1x2,
    rhs: FloatKind::E2M1x2,
    scales: FloatKind::E4M3,
    block_value_count: NVFP4_BLOCK,
};

/// Whether `hw` offers NVFP4's block-scaled instruction ([`NVFP4_FORM`]): a preset of
/// [`block_scaled_mma`], for a caller that asks after the format by name.
pub fn block_scaled_nvfp4(hw: &Hardware) -> bool {
    block_scaled_mma(hw).any(|instruction| instruction.form == NVFP4_FORM)
}

/// The code a register element of a block-scaled instruction holds, as a work item stores it:
/// `e2m1` for the `e2m1x2` pair.
fn stored_code(kind: FloatKind) -> FloatKind {
    match kind {
        FloatKind::E2M1x2 => FloatKind::E2M1,
        other => other,
    }
}

/// The element a value of `value` is, where one names it: the float codes. `None` for the integer
/// formats, whose values a scale makes numbers of.
pub fn value_element(value: QuantValue) -> Option<ElemType> {
    match value {
        QuantValue::E2M1 => Some(ElemType::Float(FloatKind::E2M1)),
        QuantValue::E4M3 => Some(ElemType::Float(FloatKind::E4M3)),
        QuantValue::E5M2 => Some(ElemType::Float(FloatKind::E5M2)),
        QuantValue::Q8F
        | QuantValue::Q8S
        | QuantValue::Q4F
        | QuantValue::Q4S
        | QuantValue::Q2F
        | QuantValue::Q2S
        | QuantValue::F32
        | QuantValue::F16
        | QuantValue::BF16
        | QuantValue::Index8
        | QuantValue::Index4
        | QuantValue::Index2 => None,
    }
}

/// Bytes a descriptor's start address and strides are whole multiples of, and the least a box's
/// inner row moves.
pub const TMA_ALIGNMENT_BYTES: usize = 16;

/// Bytes of a box's inner row the TMA engine copies at full speed: shorter rows land as many more,
/// smaller requests. A measurement rather than a derivation, the engine's speed being the
/// device's: on the RTX PRO 6000 a stage landed in 32-byte rows copies about 40% slower than the
/// same stage in 64-byte rows (the NVFP4 product with no contraction, Qwen3-4B's down projection
/// at 2048 rows, 126 against 89 µs). The step rule cuts a stage the engine fills to it
/// ([`Operand::tma_row`](crate::layout::stored::Operand::tma_row)).
pub const TMA_ROW_BYTES: usize = 64;

/// Vector registers assumed of a device that states no count: the sixteen every x86 CPU names,
/// the fewest a CPU runtime reports.
pub const ASSUMED_VECTOR_REGISTERS: u32 = 16;

/// 32-bit registers one unit addresses before a kernel spills to memory: NVIDIA's 255. The NVFP4
/// settings read it, which a device offers only with NVIDIA's block-scaled instruction, and a
/// unit's register block unrolls no more cells than it.
pub const UNIT_REGISTERS: u32 = 255;

/// Values of `k` one NVFP4 block scale covers: the format's ([`NVFP4_FORM`]), which no
/// instruction reads off it ([`BlockScaledMma`] takes the block from the device).
pub const NVFP4_BLOCK: usize = 16;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::devices;
    use cubecl::{
        features::Features,
        ir::{DeviceIdentity, HardwareProperties, MemoryDeviceProperties},
    };
    use cubecl_common::profile::TimingMethod;

    const PLANE_32: u32 = 32;
    const CORES_32: u32 = 32;
    const WITH_PLANE_OPS: bool = true;
    const NO_PLANE_OPS: bool = false;
    const NO_CPU_CORES: Option<u32> = None;

    /// A device reporting `plane_size_min..=plane_size_max` planes, with plane operations or
    /// without, on `num_cpu_cores` cores where it is a CPU runtime.
    fn device(
        plane_size_min: u32,
        plane_size_max: u32,
        plane_ops: bool,
        num_cpu_cores: Option<u32>,
    ) -> Hardware {
        let mut features = Features::default();
        if plane_ops {
            features.plane.insert(Plane::Ops);
        }
        let hardware = HardwareProperties {
            load_width: 128,
            vector_register_count: None,
            plane_size_min,
            plane_size_max,
            max_bindings: 8,
            max_shared_memory_size: 64 * 1024,
            max_cube_count: (u32::MAX, u32::MAX, u32::MAX),
            max_units_per_cube: 1024,
            max_cube_dim: (1024, 1024, 1024),
            num_streaming_multiprocessors: num_cpu_cores.is_none().then_some(19),
            num_cpu_cores,
            num_cpu_physical_cores: None,
            last_level_cache_size: None,
            num_tensor_cores: None,
            min_tensor_cores_dim: None,
            max_vector_size: 4,
            cube_mma_reserved_shared_memory: 0,
            max_unit_register_count: None,
        };
        let identity = DeviceIdentity {
            name: "fixture".into(),
            fingerprint: "fixture".into(),
            physical: None,
        };
        devices::hardware(DeviceProperties::new(
            features,
            MemoryDeviceProperties::new(u64::MAX, 4),
            hardware,
            TimingMethod::System,
            identity,
        ))
    }

    fn shape(m: u32, n: u32, k: u32) -> MmaConfig {
        let f16 = ElemType::Float(FloatKind::F16);
        MmaConfig {
            a_type: f16,
            b_type: f16,
            cd_type: ElemType::Float(FloatKind::F32),
            m,
            n,
            k,
        }
    }

    /// A device that states no register count has the assumed one, and a stated count is read as
    /// it is, in registers of the element's width.
    #[test]
    fn vector_registers_read_the_stated_count_or_assume_one() {
        let f32 = ElemType::Float(FloatKind::F32);
        let mut hw = devices::cpu_12();
        let assumed = hw.vector_registers(f32);
        assert_eq!(assumed.count(), ASSUMED_VECTOR_REGISTERS as usize);
        assert_eq!(assumed.registers_for(4), 1);
        assert_eq!(assumed.registers_for(8), 2);
        devices::topology(&mut hw).vector_register_count = Some(32);
        assert_eq!(hw.vector_registers(f32).count(), 32);
    }

    /// A vector register holds as many values as a load, within the widest vector.
    #[test]
    fn a_register_holds_a_load_within_the_widest_vector() {
        let hw = device(PLANE_32, PLANE_32, WITH_PLANE_OPS, NO_CPU_CORES);
        assert_eq!(hw.register_values(ElemType::Float(FloatKind::F64)), 2);
        assert_eq!(hw.register_values(ElemType::Float(FloatKind::F32)), 4);
        assert_eq!(hw.register_values(ElemType::Float(FloatKind::F16)), 4);
    }

    /// Runs start an odd number of transactions apart: a power-of-two pitch takes one
    /// transaction more, a pitch already odd keeps its length, a run shorter than a transaction
    /// takes a whole one, and a CPU's transaction is its cache line.
    #[test]
    fn a_staggered_pitch_is_an_odd_count_of_transactions() {
        let f16 = ElemType::Float(FloatKind::F16);
        let f32 = ElemType::Float(FloatKind::F32);
        let gpu = device(PLANE_32, PLANE_32, WITH_PLANE_OPS, NO_CPU_CORES);
        assert_eq!(gpu.staggered_pitch(4096, f16), 4096 + 64);
        assert_eq!(gpu.staggered_pitch(12288, f16), 12288 + 64);
        assert_eq!(gpu.staggered_pitch(4096, f32), 4096 + 32);
        assert_eq!(gpu.staggered_pitch(4160, f16), 4160);
        assert_eq!(gpu.staggered_pitch(100, f16), 192);
        assert_eq!(gpu.staggered_pitch(8, f16), 64);
        let cpu = device(1, 1, false, Some(12));
        assert_eq!(cpu.staggered_pitch(4096, f16), 4096 + 32);
        for run in [1, 63, 64, 65, 1000, 4096, 12288] {
            let pitch = gpu.staggered_pitch(run, f16);
            let transactions = pitch * 2 / gpu.transaction_bytes();
            assert!(pitch >= run && transactions % 2 == 1, "{run} -> {pitch}");
        }
    }

    /// A single-unit plane is read off its properties, a fabricated width or a range is refused,
    /// and an exact width is the width.
    #[test]
    fn only_a_committed_plane_width_is_a_width() {
        assert_eq!(
            device(PLANE_32, PLANE_32, WITH_PLANE_OPS, NO_CPU_CORES).plane_dim(),
            Ok(32)
        );
        assert_eq!(device(1, 1, false, Some(12)).plane_size(), Ok(1));
        assert_eq!(
            device(8, 128, false, None).plane_dim(),
            Err(Decline::PlanesUnavailable)
        );
        assert_eq!(
            device(32, 64, true, None).plane_dim(),
            Err(Decline::ImprecisePlaneDim { min: 32, max: 64 })
        );
    }

    /// A fabricated width wider than the unit budget still yields a cube that launches.
    #[test]
    fn plane_count_never_collapses_to_zero() {
        let mut narrow = device(8, 128, false, None);
        Arc::make_mut(&mut narrow.properties)
            .hardware
            .max_units_per_cube = 64;
        assert!(narrow.plane_count_per_cube(1024, 128) >= 1);
    }

    /// A device that does not say how wide it is is not sized for a guess, a CPU core runs one
    /// unit, and a wider cube fills the same device in fewer of itself.
    #[test]
    fn a_fill_counts_units_on_the_workers_reported() {
        let mut unknown = device(PLANE_32, PLANE_32, WITH_PLANE_OPS, NO_CPU_CORES);
        Arc::make_mut(&mut unknown.properties)
            .hardware
            .num_streaming_multiprocessors = None;
        assert_eq!(unknown.units_to_fill(), None);
        assert_eq!(unknown.cubes_to_fill(32), None);
        assert_eq!(device(1, 1, false, Some(12)).units_to_fill(), Some(12));
        let gpu = device(PLANE_32, PLANE_32, WITH_PLANE_OPS, NO_CPU_CORES);
        assert_eq!(
            gpu.cubes_to_fill(32).unwrap(),
            gpu.cubes_to_fill(256).unwrap() * 8
        );
    }

    /// Single-unit planes on a device counting CPU cores are swept by its physical cores, or by
    /// every core where it states no physical ones; planes with operations are spread, as on a GPU.
    #[test]
    fn single_unit_planes_are_swept_by_the_physical_cores() {
        let mut cpu = device(1, 1, NO_PLANE_OPS, Some(CORES_32));
        assert_eq!(cpu.unit_dispatch(), UnitDispatch::Sweeping { cores: 32 });
        Arc::make_mut(&mut cpu.properties)
            .hardware
            .num_cpu_physical_cores = Some(16);
        assert_eq!(cpu.unit_dispatch(), UnitDispatch::Sweeping { cores: 16 });
        assert_eq!(
            device(1, 1, true, Some(32)).unit_dispatch(),
            UnitDispatch::Spread
        );
        assert_eq!(
            device(PLANE_32, PLANE_32, WITH_PLANE_OPS, NO_CPU_CORES).unit_dispatch(),
            UnitDispatch::Spread
        );
    }

    /// A shallower shape of a tile drops out where a deeper one of the same tile and elements is
    /// offered, and stays where none is.
    #[test]
    fn only_the_deepest_shape_of_a_tile_is_a_candidate() {
        let bf16 = ElemType::Float(FloatKind::BF16);
        let shallow_bf16 = MmaConfig {
            a_type: bf16,
            b_type: bf16,
            ..shape(16, 8, 8)
        };
        let offered = [shape(16, 8, 16), shape(16, 8, 8), shallow_bf16];
        assert_eq!(
            offered.into_iter().deepest().collect::<Vec<_>>(),
            vec![shape(16, 8, 16), shallow_bf16]
        );
    }

    /// The shape that contracts the most per call comes first whatever order the set holds them
    /// in; among shapes contracting as much, the square one, then the one fewest rows high.
    #[test]
    fn the_largest_shape_is_offered_first() {
        let order = |offered: [MmaConfig; 3]| -> Vec<_> {
            offered
                .into_iter()
                .largest_first()
                .map(|shape| (shape.m, shape.n, shape.k))
                .collect()
        };
        assert_eq!(
            order([shape(16, 16, 16), shape(32, 32, 8), shape(16, 16, 32)]),
            [(16, 16, 32), (32, 32, 8), (16, 16, 16)]
        );
        assert_eq!(
            order([shape(8, 32, 16), shape(32, 8, 16), shape(16, 16, 16)]),
            [(16, 16, 16), (8, 32, 16), (32, 8, 16)]
        );
    }

    /// A block-scaled instruction is offered over the codes each input stores, NVFP4's `e2m1`
    /// pairs as `e2m1` values, and an unscaled `e2m1` shape is no offer at all.
    #[test]
    fn a_block_scaled_instruction_is_offered_over_its_values() {
        let e2m1 = ElemType::Float(FloatKind::E2M1);
        let unscaled = MmaConfig {
            a_type: e2m1,
            b_type: e2m1,
            cd_type: ElemType::Float(FloatKind::F32),
            m: 16,
            n: 8,
            k: 32,
        };
        let hw = devices::offering_mma(devices::h100(), [unscaled]);
        assert_eq!(manual_mma(&hw).count(), 0);
        assert_eq!(block_scaled_mma(&hw).count(), 0);
        let hw = devices::offering_nvfp4(hw);
        assert_eq!(manual_mma(&hw).count(), 0);
        let offered: Vec<_> = block_scaled_mma(&hw).collect();
        assert_eq!(offered.len(), 1);
        assert_eq!(offered[0].shape, MmaConfig { k: 64, ..unscaled });
        assert_eq!(offered[0].form.block_value_count, 16);
    }

    /// Each format reaches the instruction of its own codes, scales and block, and only it: NVFP4
    /// the `e4m3`-scaled `e2m1` one, MXFP4 the `ue8m0` one of thirty-two, MXFP8 the `e4m3` codes'
    /// of `k` 32, and a pair of them the mixed one, where the device offers it.
    #[test]
    fn each_format_reaches_the_instruction_of_its_form() {
        use cubecl::quant::scheme::{BlockScale, QuantStore, ScaleDtype};
        let hw = devices::offering_block_scaled(devices::h100());
        let scheme = |value, block: u8, scale| {
            QuantScheme::default()
                .with_value(value)
                .with_levels([BlockScale::per_block([block], scale)])
                .with_store(QuantStore::PackedU32(0))
        };
        let nvfp4 = QuantScheme::new(QuantValue::E2M1, QuantStore::PackedU32(0)).with_levels([
            BlockScale::per_block([16], ScaleDtype::UE4M3),
            BlockScale::per_tensor(ScaleDtype::F32),
        ]);
        let mxfp4 = scheme(QuantValue::E2M1, 32, ScaleDtype::UE8M0);
        let mxfp8 = scheme(QuantValue::E4M3, 32, ScaleDtype::UE8M0);
        let q4 = scheme(QuantValue::Q4S, 32, ScaleDtype::UE8M0);
        let form = |lhs: (&QuantScheme, usize), rhs: (&QuantScheme, usize)| {
            block_scaled_for(&hw, lhs, rhs)
                .map(|instruction| (instruction.form, instruction.shape.k))
                .next()
        };
        let fp4 = FloatKind::E2M1x2;
        assert_eq!(
            form((&nvfp4, 16), (&nvfp4, 16)),
            Some((
                BlockScaledOperands {
                    lhs: fp4,
                    rhs: fp4,
                    scales: FloatKind::E4M3,
                    block_value_count: 16,
                },
                64
            ))
        );
        assert_eq!(
            form((&mxfp4, 32), (&mxfp4, 32)).map(|(f, k)| (f.scales, f.block_value_count, k)),
            Some((FloatKind::UE8M0, 32, 64))
        );
        assert_eq!(
            form((&mxfp8, 32), (&mxfp8, 32)),
            Some((
                BlockScaledOperands {
                    lhs: FloatKind::E4M3,
                    rhs: FloatKind::E4M3,
                    scales: FloatKind::UE8M0,
                    block_value_count: 32,
                },
                32
            ))
        );
        assert_eq!(
            form((&nvfp4, 16), (&mxfp4, 32)),
            None,
            "one block for both inputs"
        );
        assert_eq!(
            form((&nvfp4, 32), (&nvfp4, 32)),
            None,
            "the block is the scheme's"
        );
        assert_eq!(
            form((&q4, 32), (&q4, 32)),
            None,
            "an integer value names no code"
        );
        assert_eq!(
            form((&mxfp8, 32), (&mxfp4, 32)),
            Some((
                BlockScaledOperands {
                    lhs: FloatKind::E4M3,
                    rhs: FloatKind::E4M3,
                    scales: FloatKind::UE8M0,
                    block_value_count: 32,
                },
                32
            )),
            "packed e2m1 weights widen to the e4m3 bytes of the 8-bit instruction"
        );
        assert_eq!(
            form((&mxfp4, 32), (&mxfp8, 32)),
            None,
            "only the right input widens"
        );
        let mxfp8_e5m2 = scheme(QuantValue::E5M2, 32, ScaleDtype::UE8M0);
        assert_eq!(
            form((&mxfp8_e5m2, 32), (&mxfp4, 32)),
            None,
            "only e4m3 rows widen the weights"
        );
        let widened = block_scaled_for(&hw, (&mxfp8, 32), (&mxfp4, 32))
            .next()
            .expect("e4m3 rows against packed e2m1 weights");
        assert!(widened.widens_rhs());
        assert_eq!(widened.shape.b_type, ElemType::Float(FloatKind::E2M1));
        assert!(
            block_scaled_mma(&hw).all(|instruction| !instruction.widens_rhs()),
            "the device's own instructions are listed as it declares them"
        );
    }

    /// A device whose manual matrix instruction takes 8-bit floats on both sides contracts them in
    /// registers; one that takes `f16` alone does not.
    #[test]
    fn eight_bit_floats_are_contracted_in_registers_where_an_instruction_takes_them() {
        let e4m3 = ElemType::Float(FloatKind::E4M3);
        let mut hw = device(PLANE_32, PLANE_32, WITH_PLANE_OPS, NO_CPU_CORES);
        let config = MmaConfig {
            a_type: e4m3,
            b_type: e4m3,
            ..shape(16, 16, 16)
        };
        devices::features(&mut hw).matmul.mma.insert(config);
        assert!(hw.contracts_fp8_in_registers());
    }

    #[test]
    fn half_floats_alone_are_no_8_bit_contraction() {
        let mut hw = device(PLANE_32, PLANE_32, WITH_PLANE_OPS, NO_CPU_CORES);
        devices::features(&mut hw)
            .matmul
            .mma
            .insert(shape(16, 16, 16));
        assert!(!hw.contracts_fp8_in_registers());
    }

    #[test]
    fn supports_cube_meeting_requires_device_scope_and_u32_atomics() {
        assert!(devices::h100().supports_cube_meeting());
        assert!(devices::strix_halo().supports_cube_meeting());
        assert!(!devices::wgpu_no_subgroups().supports_cube_meeting());

        let mut no_scope = devices::h100();
        devices::features(&mut no_scope).device_memory_scope = false;
        assert!(!no_scope.supports_cube_meeting());

        let mut only_add = devices::lacking_every_feature(devices::h100());
        devices::features(&mut only_add).device_memory_scope = true;
        Arc::make_mut(&mut only_add.properties).register_atomic_type_usage(
            Type::atomic(ElemType::UInt(UIntKind::U32)),
            AtomicUsage::Add,
        );
        assert!(!only_add.supports_cube_meeting());

        let mut only_load_store = devices::lacking_every_feature(devices::h100());
        devices::features(&mut only_load_store).device_memory_scope = true;
        Arc::make_mut(&mut only_load_store.properties).register_atomic_type_usage(
            Type::atomic(ElemType::UInt(UIntKind::U32)),
            AtomicUsage::LoadStore,
        );
        assert!(!only_load_store.supports_cube_meeting());
    }
}
