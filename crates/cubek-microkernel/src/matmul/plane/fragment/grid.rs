use crate::matmul::plane::{
    PlaneFragmentDepth, PlaneFragmentMatmulMicrokernelSettings, PlaneFragmentRowsAlong,
};
use crate::matmul::{MatmulOperands, MatmulWorkItem};
use core::num::NonZeroUsize;
use cubecl::ir::ElemType;
use cubecl::tile::space::ComputeScope;
use cubecl::tile::{BaseRegion, Dimension, FragmentSource, ProductStep, Space};
use cubek_std::Hardware;
use cubek_std::layout::stored::Operand;
use cubek_std::matmul_dimensions::{K, M, N};

/// The grid of fragments a plane holds: its counts along `m` and `n`, how deep along `K` it walks
/// a stage, who holds each tile, how deep each fragment is and where its instruction's rows lie.
/// A resolved plane counts them in its own instruction's calls, its settings in the device's
/// matrix unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneFragmentGrid {
    /// Fragments along `m`.
    pub along_m: NonZeroUsize,
    /// Fragments along `n`.
    pub along_n: NonZeroUsize,
    /// Steps of `K` a stage.
    pub depth: NonZeroUsize,
    /// Who holds each of the plane's tiles: the plane itself, or a plane group.
    pub holder: ComputeScope,
    /// How deep along `K` each fragment is.
    pub fragment_depth: PlaneFragmentDepth,
    /// The dimension the instruction's rows, and its accumulator's, lie along.
    pub rows_along: PlaneFragmentRowsAlong,
}

impl From<PlaneFragmentMatmulMicrokernelSettings> for PlaneFragmentGrid {
    fn from(settings: PlaneFragmentMatmulMicrokernelSettings) -> Self {
        Self {
            along_m: settings.along_m,
            along_n: settings.along_n,
            depth: settings.depth,
            holder: settings.holder,
            fragment_depth: settings.fragment_depth,
            rows_along: settings.rows_along,
        }
    }
}

impl PlaneFragmentGrid {
    /// The edges along the caller's `m` and `n` of the tile a plane holds for `item` on `hw`,
    /// where this grid counts the device's matrix unit for its elements: the counts times the unit
    /// and the calls of it every load fills whole.
    ///
    /// # Guarantees
    ///
    /// - `None` where `hw` offers no matrix unit for `item`'s elements, or commits to no single
    ///   plane width, which a plane's units need.
    pub fn unit_tile(&self, hw: &Hardware, item: &MatmulWorkItem) -> Option<[usize; 2]> {
        hw.plane_dim().ok()?;
        let ([m, n, _], [calls_m, calls_n, _]) = self.unit_of(hw, item, None)?;
        Some([
            self.along_m.get() * m * calls_m,
            self.along_n.get() * n * calls_n,
        ])
    }

    /// The device's matrix unit for `item`'s elements and the calls of it every load fills whole,
    /// along the caller's dimensions: its edges exchanged where this grid lays the instruction's
    /// rows along `n`, its `k` dividing `block` where one is given.
    pub(crate) fn unit_of(
        &self,
        hw: &Hardware,
        item: &MatmulWorkItem,
        block: Option<usize>,
    ) -> Option<([usize; 3], [usize; 3])> {
        let [m, n, k] =
            Self::matrix_unit(hw, item.elements.lhs, item.elements.rhs, item.sum, block)?;
        let (m, n) = match self.rows_along {
            PlaneFragmentRowsAlong::M => (m, n),
            PlaneFragmentRowsAlong::N => (n, m),
        };
        let region = base_region(hw, &item.elements, [m, n, k]);
        Some((
            [m, n, k],
            [M, N, K].map(|dimension| region.instructions(dimension)),
        ))
    }

    /// The matrix unit `hw` offers a product of `lhs` by `rhs` summed in `sum`: the first of the
    /// Steps the device allows a plane ([`ProductStep::sizes`]), among the shapes whose `k`
    /// divides `block` where one is given, as a plane walking decoded stages a scale block at a
    /// time cannot take a deeper call.
    pub(crate) fn matrix_unit(
        hw: &Hardware,
        lhs: ElemType,
        rhs: ElemType,
        sum: ElemType,
        block: Option<usize>,
    ) -> Option<[usize; 3]> {
        ProductStep::sizes(
            &hw.properties,
            ComputeScope::Plane,
            FragmentSource::Values(lhs),
            FragmentSource::Values(rhs),
            sum,
        )
        .into_iter()
        .find(|&[_, _, k]| block.is_none_or(|block| block.is_multiple_of(k)))
    }

    /// This grid, counted in the device's matrix `unit` and the `calls` of it every load fills
    /// whole, restated in the calls of an instruction of `shape` along the caller's dimensions,
    /// over float inputs of `elements`. `None` where the instruction does not cut the tile in
    /// whole [`BaseRegion`]s.
    pub(crate) fn in_calls(
        self,
        hw: &Hardware,
        elements: &MatmulOperands<ElemType>,
        (unit, calls): ([usize; 3], [usize; 3]),
        shape: [usize; 3],
    ) -> Option<Self> {
        let [unit_m, unit_n, unit_k] = unit;
        let [calls_m, calls_n, calls_k] = calls;
        let region = base_region(hw, elements, shape);
        Some(Self {
            along_m: calls_cutting(self.along_m.get() * unit_m * calls_m, &region, M)?,
            along_n: calls_cutting(self.along_n.get() * unit_n * calls_n, &region, N)?,
            depth: calls_cutting(self.depth.get() * unit_k * calls_k, &region, K)?,
            ..self
        })
    }
}

/// The base region of a product of float inputs of `elements` under an instruction of
/// `[m, n, k]` along the caller's dimensions.
fn base_region(
    hw: &Hardware,
    elements: &MatmulOperands<ElemType>,
    [m, n, k]: [usize; 3],
) -> BaseRegion {
    let float = MatmulOperands::all(Operand::plain());
    BaseRegion::new(
        &float.vector_region(hw, elements),
        Space::new(&[(M, m), (N, n), (K, k)]),
    )
}

/// The instructions of `region` along `dimension` that cut `edge` of a plane's tile, where whole
/// regions do.
fn calls_cutting(edge: usize, region: &BaseRegion, dimension: Dimension) -> Option<NonZeroUsize> {
    let regions = Space::new(&[(dimension, edge)]).count_along(dimension, &region.space())?;
    NonZeroUsize::new(regions * region.instructions(dimension))
}
