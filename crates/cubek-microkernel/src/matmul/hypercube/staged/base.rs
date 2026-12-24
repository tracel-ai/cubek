use super::microkernel::HypercubeStagedMatmulResolved;
use crate::matmul::cube::{
    CubeStagedDrain, CubeStagedFill, CubeStagedMatmulMicrokernel,
    CubeStagedMatmulMicrokernelSettings, CubeStagedNeighbours, MatmulCubeSpace, MatmulPlaneLayout,
};
use crate::matmul::plane::PlaneFragmentMatmulMicrokernelSettings;
use crate::matmul::{
    MatmulDim, MatmulDimensions, MatmulDimensionsKind, MatmulLayout, MatmulMicrokernel,
    MatmulOperand, MatmulOperands, MatmulOutputWrite, MatmulStatement, MatmulWorkItem,
};
use cubecl::cmma::MatrixLayout;
use cubecl::tile::launch::{CopyEngine, Decline, VectorRequirement, Vectorization};
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Scratch, StageStorage};
use cubek_std::Hardware;
use cubek_std::layout::stored::Packing;
use cubek_std::matmul_dimensions::{M, MB, MI, N, NB, NI};
use cubek_std::microkernel::{CubePlanes, GlobalStream, KernelEstimate, Microkernel, StageLayout};

/// Alignment of a shared-memory allocation following a routine's arrival word.
const ROUTINE_ALIGNMENT_BYTES: usize = 16;

/// A box of the output several cubes own together: each cube runs a [`CubeStagedMatmulMicrokernel`]
/// over its own run of `K`, and the parts reach the output once, as the routine's
/// [`MatmulCubeWrite`](crate::matmul::cube::MatmulCubeWrite) says: into slots the last cube to
/// arrive adds up. Which cubes share which box is the
/// routine's too, so one microkernel serves every way a hypercube's cubes share their boxes.
///
/// Its settings, with the cube's settings replaced by the cube microkernel the hardware settled;
/// the cubes sharing a box are the routine's. Resolved against the box a routine places it in
/// ([`resolve`](Self::resolve)), it gives the walk its kernel runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeStagedMatmulMicrokernel {
    /// What each of its cubes runs.
    cube: CubeStagedMatmulMicrokernel,
    /// When `Some(width)`, each cube drains its fragments into a reused scalar shared-memory box
    /// and re-views it in place at `width` for coalesced vectorized `LastArrival` slot writes,
    /// merge reads, and output stores.
    staged_drain_width: Option<usize>,
}

/// The knobs of a [`HypercubeStagedMatmulMicrokernel`]: its cubes'.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HypercubeStagedMatmulMicrokernelSettings {
    /// What each cube runs.
    pub cube: CubeStagedMatmulMicrokernelSettings,
}

/// A hypercube microkernel resolved against its box ([`HypercubeStagedMatmulMicrokernel::resolve`]),
/// and what resolving its cubes decided ([`CubeStagedMatmulResolution`](crate::matmul::cube::CubeStagedMatmulResolution)).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HypercubeStagedMatmulResolution {
    /// The microkernel, its cubes' room counted: what a routine estimates.
    pub microkernel: HypercubeStagedMatmulMicrokernel,
    /// What its kernel runs.
    pub walk: HypercubeStagedMatmulResolved,
    /// How each cube's stages hold their cells, as resolving its cube laid them out.
    pub storage: StageStorage,
    /// Units of each of its planes, which its launch's plane width must match.
    pub plane_width: u32,
    /// Bytes of shared memory one cube holds.
    pub shared_memory_bytes: usize,
}

impl HypercubeStagedMatmulResolution {
    /// [`HypercubeStagedMatmulMicrokernel::resolve`]'s resolution: its cubes resolved, each in the
    /// box its own tiling places in `cube_space`, beside `neighbours`.
    fn new(
        microkernel: HypercubeStagedMatmulMicrokernel,
        hw: &Hardware,
        item: &MatmulWorkItem,
        packings: MatmulOperands<Option<Packing>>,
        cube_space: &MatmulCubeSpace,
        neighbours: CubeStagedNeighbours,
    ) -> Result<Self, Decline> {
        let cube = microkernel
            .cube
            .resolve(hw, item, packings, cube_space, neighbours)?;
        let (staged_drain_width, shared_memory_bytes) =
            staged_drain_plan(hw, item, &cube, cube_space, neighbours);
        Ok(Self {
            microkernel: HypercubeStagedMatmulMicrokernel {
                cube: cube.microkernel,
                staged_drain_width,
            },
            walk: HypercubeStagedMatmulResolved::new(cube.walk, staged_drain_width.is_some()),
            storage: cube.storage,
            plane_width: cube.plane_width,
            shared_memory_bytes,
        })
    }
}

/// Decides whether draining each cube's fragments through a reused scalar shared-memory box and
/// re-viewing in place widens global `LastArrival` slot and output accesses past what the plane's
/// instruction writes directly from registers, returning `(Some(widened_width), peak_smem_bytes)`
/// when eligible and within the device's shared-memory budget, or `(None, cube_smem_bytes)`.
fn staged_drain_plan(
    hw: &Hardware,
    item: &MatmulWorkItem,
    cube: &crate::matmul::cube::CubeStagedMatmulResolution,
    cube_space: &MatmulCubeSpace,
    neighbours: CubeStagedNeighbours,
) -> (Option<usize>, usize) {
    if cube.microkernel.scratch() != Scratch::None {
        return (None, cube.shared_memory_bytes);
    }
    let can_reinterpret = hw.properties.features.memory_reinterpret
        && (hw.properties.features.alignment || hw.properties.features.unaligned_io);
    if !can_reinterpret {
        return (None, cube.shared_memory_bytes);
    }
    let innermost = cube
        .microkernel
        .plane()
        .statement()
        .orders
        .innermost(MatmulOperand::Out);
    let out_layout = match innermost {
        MatmulDim::N => MatrixLayout::RowMajor,
        MatmulDim::M | MatmulDim::K => MatrixLayout::ColMajor,
    };
    let direct_width = match cube
        .microkernel
        .plane()
        .cost()
        .line_requirement(MatmulOperand::Out, out_layout)
    {
        VectorRequirement::Elementwise { .. } => 1,
        VectorRequirement::Access { elements, .. } => elements,
        _ => usize::MAX,
    };
    let inner_extent = match cube_space.dimensions_kind {
        MatmulDimensionsKind::Plain => cube_space.space.extent(MatmulDimensions::MNK.of(innermost)),
        MatmulDimensionsKind::BlockSplit => match innermost {
            MatmulDim::N if cube_space.space.contains(NI) => cube_space.space.extent(NI),
            MatmulDim::M if cube_space.space.contains(MI) => cube_space.space.extent(MI),
            _ => cube_space.space.extent(MatmulDimensions::MNK.of(innermost)),
        },
    };
    let Some(widened_width) = hw
        .properties
        .io_optimized_vector_sizes(item.sum.size())
        .find(|&width| width > 1 && inner_extent.is_multiple_of(width))
    else {
        return (None, cube.shared_memory_bytes);
    };
    if widened_width <= direct_width {
        return (None, cube.shared_memory_bytes);
    }
    let box_cells = cube.microkernel.stage(cube_space).output_cells();
    let staged_bytes = box_cells * item.sum.size() + CopyEngine::TMA_STAGE_ALIGNMENT;
    let routine_bytes = neighbours
        .routine_bytes
        .next_multiple_of(ROUTINE_ALIGNMENT_BYTES);
    let peak_bytes = cube.shared_memory_bytes.max(staged_bytes + routine_bytes);
    if peak_bytes > hw.shared_memory_budget() {
        return (None, cube.shared_memory_bytes);
    }
    (Some(widened_width), peak_bytes)
}

impl HypercubeStagedMatmulMicrokernel {
    /// What each of its cubes runs.
    pub fn cube(&self) -> &CubeStagedMatmulMicrokernel {
        &self.cube
    }

    /// The widened vector width this microkernel drains through a reused shared-memory box at, or
    /// `None` when fragments drain directly.
    pub fn staged_drain_width(&self) -> Option<usize> {
        self.staged_drain_width
    }

    /// This microkernel with shared-memory staged draining disabled (used when output alignment
    /// narrows the launch vector width below the in-place widened width).
    pub fn without_staged_drain(self) -> Self {
        Self {
            staged_drain_width: None,
            ..self
        }
    }

    /// This microkernel with its cubes' stages filled by `engine`, every plane contracting: each
    /// cube walks its run into one sum its planes hold, so none is set aside to fill.
    pub fn with_fill(self, engine: CopyEngine) -> Self {
        Self {
            cube: self.cube.with_fill(CubeStagedFill {
                engine,
                filling_planes: 0,
            }),
            staged_drain_width: self.staged_drain_width,
        }
    }

    /// This microkernel with its cubes' sum opened as `hw` runs it for `item`
    /// ([`CubeStagedMatmulMicrokernel::summed`]): `None` where it declines to open it.
    pub fn summed(self, hw: &Hardware, item: &MatmulWorkItem) -> Option<Self> {
        Some(Self {
            cube: self.cube.summed(hw, item)?,
            staged_drain_width: self.staged_drain_width,
        })
    }

    /// This microkernel as `hw` runs it for `item`, its cubes each handed the box `cube_space`,
    /// beside `neighbours`: its cubes resolved ([`CubeStagedMatmulMicrokernel::resolve`]), and
    /// the walk its kernel runs.
    ///
    /// # Assumptions
    ///
    /// - As [`CubeStagedMatmulMicrokernel::resolve`]'s.
    ///
    /// # Guarantees
    ///
    /// - As [`CubeStagedMatmulMicrokernel::resolve`]'s, for each cube.
    ///
    /// # Errors
    ///
    /// As [`CubeStagedMatmulMicrokernel::resolve`].
    pub fn resolve(
        self,
        hw: &Hardware,
        item: &MatmulWorkItem,
        packings: MatmulOperands<Option<Packing>>,
        cube_space: &MatmulCubeSpace,
        neighbours: CubeStagedNeighbours,
    ) -> Result<HypercubeStagedMatmulResolution, Decline> {
        HypercubeStagedMatmulResolution::new(self, hw, item, packings, cube_space, neighbours)
    }
}

impl HypercubeStagedMatmulMicrokernelSettings {
    /// A smaller box than a staged cube's own default: what a product with too few output tiles to
    /// fill the device and a long contraction wants, which is the problem a hypercube exists for.
    /// Two by four fragments on each of two by two planes.
    pub const DEFAULT: Self = Self::boxed(
        PlaneFragmentMatmulMicrokernelSettings::grid(2, 4, 1),
        (2, 2),
    );

    /// The staged cube's own box ([`CubeStagedMatmulMicrokernelSettings::DEFAULT`]).
    pub const CUBE_BOX: Self = Self {
        cube: CubeStagedMatmulMicrokernelSettings::DEFAULT,
    };

    /// The staged cube's box two instruction steps of `K` a stage.
    pub const CUBE_BOX_DEEP: Self = Self::boxed(
        PlaneFragmentMatmulMicrokernelSettings::grid(4, 4, 2),
        (2, 4),
    );

    /// Eight by two fragments two steps deep on each of two by two planes.
    pub(crate) const SQUARE: Self = Self::boxed(
        PlaneFragmentMatmulMicrokernelSettings::grid(8, 2, 2),
        (2, 2),
    );

    /// The default plane's grid two steps deep on four planes along `m`.
    pub(crate) const DEEP_ALONG_M: Self = Self::boxed(
        PlaneFragmentMatmulMicrokernelSettings::grid(4, 4, 2),
        (4, 1),
    );

    /// The default's grid four steps deep on two by two planes.
    pub(crate) const DEEPEST: Self = Self::deep(4, (2, 2));

    /// `plane` on each of `planes` (along `m` by along `n`), the cube's other settings
    /// its default's.
    pub const fn boxed(
        plane: PlaneFragmentMatmulMicrokernelSettings,
        planes: (usize, usize),
    ) -> Self {
        Self {
            cube: CubeStagedMatmulMicrokernelSettings::boxed(
                plane,
                MatmulPlaneLayout::new(planes.0, planes.1),
            ),
        }
    }

    /// The default's grid `depth` instruction steps of `K` a stage on each of `planes`: a col
    /// rhs runs along `K`, which a stage one fragment deep reads in short runs.
    pub const fn deep(depth: usize, planes: (usize, usize)) -> Self {
        Self::boxed(
            PlaneFragmentMatmulMicrokernelSettings::grid(2, 4, depth),
            planes,
        )
    }

    /// These settings with `pipelining` of each cube's stages in flight.
    pub const fn pipelined(self, pipelining: Pipelining) -> Self {
        Self {
            cube: self.cube.pipelined(pipelining),
        }
    }

    /// These settings with each plane's fragments bouncing through `scratch`.
    pub const fn with_scratch(self, scratch: Scratch) -> Self {
        Self {
            cube: CubeStagedMatmulMicrokernelSettings {
                scratch,
                ..self.cube
            },
        }
    }

    /// These settings with each stage's rows in order ([`StageLayout::Blocks`]).
    pub const fn rows_in_order(self) -> Self {
        Self {
            cube: CubeStagedMatmulMicrokernelSettings {
                stage_layout: StageLayout::Blocks,
                ..self.cube
            },
        }
    }
}

impl HypercubeStagedMatmulMicrokernelSettings {
    /// The settings [`HypercubeStagedMatmulMicrokernel`] lists on `hw`
    /// ([`Microkernel::settings`]).
    fn listed(hw: &Hardware) -> Vec<Self> {
        if !hw.properties.features.device_memory_scope {
            return Vec::new();
        }
        let lead = Self::DEFAULT;
        let deep = [2, 4]
            .into_iter()
            .flat_map(|depth| [(2, 2), (2, 1)].map(|planes| Self::deep(depth, planes)));
        [
            lead,
            Self::CUBE_BOX,
            lead.with_scratch(Scratch::WholeGrid),
            lead.pipelined(Pipelining::DOUBLE),
            Self::SQUARE,
            Self::DEEP_ALONG_M,
        ]
        .into_iter()
        .chain(deep)
        .chain([
            Self::DEEPEST.rows_in_order(),
            Self::DEEP_ALONG_M.rows_in_order(),
            Self::CUBE_BOX.pipelined(Pipelining::DOUBLE),
            Self::CUBE_BOX_DEEP,
        ])
        .collect()
    }
}

impl core::fmt::Display for HypercubeStagedMatmulMicrokernelSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.cube.fmt(f)
    }
}

impl Microkernel for HypercubeStagedMatmulMicrokernel {
    type WorkItem = MatmulWorkItem;
    type Settings = HypercubeStagedMatmulMicrokernelSettings;
    type Operand = MatmulOperand;
    type CubeSpace = MatmulCubeSpace;

    const DECLINE: &'static str = "the hypercube's cubes meet at their box, which needs a device where one cube's \
         stores reach another within a launch, and planes that each drain their own tile with \
         none set aside to fill";

    /// The boxes worth sharing between cubes: the default, the staged cube's box, the default's
    /// box with its whole partition resident in the scratch, a second stage in flight; the square and deep boxes of four planes; the default's grid
    /// two and four fragments deep on two by two and two by one planes, and the deeper on two by
    /// two with its rows in order; the deep box along `m` with its rows in order; and the staged
    /// cube's box with a second stage in flight and two steps deep. None where one cube's stores
    /// do not reach another within a launch, which is how the cubes meet.
    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        Self::Settings::listed(hw)
    }

    /// Its cubes' items.
    fn admits(item: &MatmulWorkItem) -> Result<(), Decline> {
        CubeStagedMatmulMicrokernel::admits(item)
    }

    /// Every cube microkernel this device offers whose planes each drain their own tile, with
    /// none set aside to fill: a cube walks its run into one sum, which those planes hold until
    /// the cubes meet. None where one cube's stores do not reach another within a launch, which
    /// is how the cubes meet.
    fn candidates(
        hw: &Hardware,
        item: &MatmulWorkItem,
        settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        let meets = hw.properties.features.device_memory_scope;
        CubeStagedMatmulMicrokernel::candidates(hw, item, &settings.cube)
            .filter(move |cube| meets && cube.drain() == CubeStagedDrain::EachPlane)
            .map(|cube| Self {
                cube,
                staged_drain_width: None,
            })
    }

    /// Its cubes' microkernel's: each plane drains its tile in lines to where its box meets the
    /// others, as into an output it alone writes (or widened through a reused shared-memory box
    /// when `staged_drain_width` is set).
    fn vectorize(
        &self,
        cube_space: &MatmulCubeSpace,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        if self.staged_drain_width.is_some() {
            self.cube.vectorize_staged_out(cube_space, vectorization);
        } else {
            self.cube.vectorize(cube_space, vectorization);
        }
    }

    /// Its cubes' microkernel's, each walking its run of `K` as a staged cube walks a whole box,
    /// and each also reading its box of the carry the cubes meet at and writing it back, in the
    /// sum's element, in its planes' runs of the output.
    ///
    /// # Assumptions
    ///
    /// - Its cube microkernel is resolved ([`CubeStagedMatmulMicrokernel::resolve`]).
    ///
    /// # Panics
    ///
    /// Where its cube microkernel is not resolved.
    fn estimate(
        &self,
        item: &MatmulWorkItem,
        cube_space: &MatmulCubeSpace,
        planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        estimate_with_carry(&self.cube, item, cube_space, planes, estimate);
    }
}

/// [`Microkernel::estimate`] of a hypercube whose cubes run `cube`: the cube's, then the carry
/// its cubes meet at.
fn estimate_with_carry(
    cube: &CubeStagedMatmulMicrokernel,
    item: &MatmulWorkItem,
    cube_space: &MatmulCubeSpace,
    planes: CubePlanes,
    estimate: &mut KernelEstimate,
) {
    cube.estimate(item, cube_space, planes, estimate);
    let space = &cube_space.space;
    let along = |dimensions: [_; 3]| -> usize {
        dimensions
            .into_iter()
            .map(|dimension| space.along(dimension))
            .product()
    };
    // Matmul's own dimensions, or the block-split ones: a space holds one set, the other
    // counting one along each.
    let cells = along([M, MB, MI]) * along([N, NB, NI]);
    count_carry(cube, item, cells as u64, estimate);
}

/// Add to `estimate`'s staging the carry the cubes running `cube` meet at, one cube's box of it
/// covering `cells` of the output: the cube reads them and writes them back, in the sum's element
/// of `item`, in runs of its planes' tile edge along the output's columns, whichever dimension
/// states them.
///
/// # Guarantees
///
/// Appends one read and one write, after every stream already staged; leaves an `estimate`
/// with no staging unchanged.
fn count_carry(
    cube: &CubeStagedMatmulMicrokernel,
    item: &MatmulWorkItem,
    cells: u64,
    estimate: &mut KernelEstimate,
) {
    let Some(staging) = estimate.staging.as_mut() else {
        return;
    };
    let size = item.sum.size();
    let carry = GlobalStream::new(
        cells * size as u64,
        cube.plane().tile_extent(cube.plane().dimensions().n) * size,
    );
    staging.reads.push(carry);
    staging.writes.push(carry);
}

/// Its cubes' microkernel.
impl core::fmt::Display for HypercubeStagedMatmulMicrokernel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.cube.fmt(f)
    }
}

impl MatmulMicrokernel for HypercubeStagedMatmulMicrokernel {
    /// Its cubes': each cube of the hypercube runs one cube microkernel's box.
    fn statement(&self) -> MatmulStatement {
        self.cube.statement()
    }

    /// Its cubes'.
    fn output_write(&self, out: MatmulLayout) -> MatmulOutputWrite {
        self.cube.output_write(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matmul::{
        MatmulBlocks, MatmulDestination, MatmulDimensions, MatmulOperands, MatmulReading,
        MatmulRows,
    };
    use cubecl::features::MmaConfig;
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_std::devices;
    use cubek_std::layout::stored::{Operand, Packing};
    use cubek_std::layout::tile_order;
    use cubek_std::matmul_dimensions::K;
    use cubek_std::microkernel::OperandSource;

    /// The settings list each setting once on every device stub: a race never measures the same
    /// candidate twice, which merging the rings that differed only in where a waiting stage sat
    /// would otherwise do.
    #[test]
    fn the_settings_list_each_setting_once() {
        for hw in [
            devices::strix_halo(),
            devices::rdna_range(),
            devices::h100(),
            devices::rtx_pro_6000(),
            devices::m2_pro(),
            devices::cpu_12(),
        ] {
            let listed = HypercubeStagedMatmulMicrokernel::settings(&hw);
            for (index, settings) in listed.iter().enumerate() {
                assert!(
                    !listed[..index].contains(settings),
                    "{settings} is listed twice on {hw:?}"
                );
            }
        }
    }

    /// A packed input stages decoded, as each of its cubes reads it: bound as it lies, the cubes'
    /// instruction never expands and the launch leaves the output unwritten.
    #[test]
    fn a_decoded_input_is_bound_as_its_cubes_decode_it() {
        let (f16, f32) = (
            ElemType::Float(FloatKind::F16),
            ElemType::Float(FloatKind::F32),
        );
        let hw = devices::offering_cmma(
            devices::h100(),
            [MmaConfig {
                a_type: f16,
                b_type: f16,
                cd_type: f32,
                m: 16,
                n: 16,
                k: 16,
            }],
        );
        let packings = MatmulOperands {
            rhs: Some(Packing {
                operand: Operand::packed(K, 8, K, cubek_std::NVFP4_BLOCK, 4),
                scheme: tile_order::nvfp4_scheme(),
            }),
            ..MatmulOperands::all(None)
        };
        let item = MatmulWorkItem {
            elements: MatmulOperands {
                lhs: f16,
                rhs: ElemType::Float(FloatKind::E2M1),
                out: f16,
            },
            sum: f32,
            layouts: MatmulOperands::all(MatmulLayout::Row),
            blocks: Some(MatmulBlocks {
                packings,
                m: 512,
                n: 4096,
                k: 4096,
            }),
            rows: MatmulRows::Tiled,
            destination: MatmulDestination::Buffer,
            dimensions: MatmulDimensions::INSIDE_BLOCKS,
            reading: MatmulReading::AsStored,
            sources: MatmulOperands::all(OperandSource::Direct),
        };
        let hypercube = HypercubeStagedMatmulMicrokernel::best(
            &hw,
            &item,
            &HypercubeStagedMatmulMicrokernelSettings::DEFAULT,
        )
        .unwrap();
        let statement = hypercube.statement();
        assert_eq!(statement.decoded_stage, Some(f16));
        assert_eq!(
            statement.block_scales,
            hypercube.cube.statement().block_scales
        );
    }
}
