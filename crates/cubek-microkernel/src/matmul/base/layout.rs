use crate::matmul::MatmulOperand;
use cubecl::tile::Dimension;
use cubecl::tile::layout::ElemAlignment;
use cubecl::zspace::metadata::Metadata;
use cubek_std::layout::contiguous;
use cubek_std::layout::stored::Packing;

/// How an operand's buffer lies under the view the product names it by (`[k, n]` for the rhs), as
/// the tuning key reads its strides ([`contiguous`]), so a key and the tensors it was made from
/// state one layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MatmulLayout {
    /// Contiguous along the second of its dimensions: its buffer steps in the order the product
    /// names them. A row rhs, an lhs in rows.
    Row,
    /// Contiguous along the first: its buffer is the view's transpose. A col rhs, an `[n, k]`
    /// buffer behind the view.
    Col,
    /// Contiguous along neither: read one element at a time in either order.
    Strided,
}

impl MatmulLayout {
    /// Which of `dimensions` a matrix of `extents` at `strides` is contiguous along, and what its
    /// buffer steps across its lines, or `None` for a matrix no cut here walks.
    ///
    /// The reading, apart from the tensor it is usually read off, because both of
    /// its declines are about the strides alone. The cuts walk one dimension in vectors
    /// and step rows of the other, so the matrix has to line along one of them; a
    /// dim of extent one addresses nothing and never competes for the unit stride.
    /// Padding is served, but a stride *below* the row it steps over is a
    /// narrowed, permuted or aliasing view this binding cannot describe.
    #[cfg(feature = "testing")]
    pub fn lines(
        dimensions: [Dimension; 2],
        extents: [usize; 2],
        strides: [usize; 2],
    ) -> Option<(Dimension, usize)> {
        use cubecl::tile::{Geometry, Projection};

        let dimension = contiguous(&Metadata::new(extents, strides), dimensions)?;
        if !dimensions.contains(&dimension) {
            return None;
        }
        let matrix = Projection::direct(&dimensions);
        let dims = Geometry::new(&[(extents[0], strides[0]), (extents[1], strides[1])]);
        if !matrix.is_addressable(&dims) {
            return None;
        }
        let stepped = match dimension == dimensions[0] {
            true => dimensions[1],
            false => dimensions[0],
        };
        // A direct projection names its dims in the order it spans them, so the
        // dimension's position is its dim.
        Some((dimension, strides[matrix.position(stepped)]))
    }

    /// The layout of `operand` stated by `meta`, its batch dims leading: the dimension it is
    /// contiguous along, in rows or in tiles alike ([`contiguous`]).
    pub fn new(meta: &Metadata, operand: MatmulOperand) -> Self {
        Self::along(contiguous(meta, operand.dimensions()), operand)
    }

    /// The layout of `operand` contiguous along `dimension`: col along the first of its dimensions,
    /// row along the second, strided along neither.
    pub fn along(dimension: Option<Dimension>, operand: MatmulOperand) -> Self {
        match dimension {
            Some(dimension) if dimension == operand.dimensions()[0] => Self::Col,
            Some(_) => Self::Row,
            None => Self::Strided,
        }
    }

    /// How `operand` lies packed as `packing` says, as a float one of its shape would: a col one
    /// where its words run along the first of its dimensions, a row one otherwise.
    pub fn of_packing(packing: &Packing, operand: MatmulOperand) -> Self {
        match packing.operand.lined() == operand.dimensions()[0] {
            true => Self::Col,
            false => Self::Row,
        }
    }

    /// The strides of a dense matrix of `extents` laid this way; `None` for a strided one, which
    /// no dense buffer is.
    pub fn dense_strides(self, [first, second]: [usize; 2]) -> Option<[usize; 2]> {
        match self {
            Self::Row => Some([second, 1]),
            Self::Col => Some([1, first]),
            Self::Strided => None,
        }
    }

    /// The alignment of an operand of `shape` at `strides` over the order its buffer steps: a col
    /// one's over its transposed buffer, any other's over the dimensions the product names.
    ///
    /// # Assumptions
    ///
    /// - `shape` and `strides` have the same rank, at least two for a col operand.
    ///
    /// # Panics
    ///
    /// On a col operand of rank below two.
    pub fn buffer_alignment(self, shape: &[usize], strides: &[usize]) -> ElemAlignment {
        match self {
            Self::Col => transposed_alignment(shape, strides),
            Self::Row | Self::Strided => ElemAlignment::new(shape, strides),
        }
    }
}

impl core::fmt::Display for MatmulLayout {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Row => "row",
            Self::Col => "col",
            Self::Strided => "strided",
        })
    }
}

/// The alignment of an operand of `shape` at `strides` over its buffer transposed: its last two
/// dimensions exchanged.
///
/// # Panics
///
/// On a rank below two.
fn transposed_alignment(shape: &[usize], strides: &[usize]) -> ElemAlignment {
    let rank = shape.len();
    let (mut shape, mut strides) = (shape.to_vec(), strides.to_vec());
    shape.swap(rank - 2, rank - 1);
    strides.swap(rank - 2, rank - 1);
    ElemAlignment::new(&shape, &strides)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubek_std::matmul_dimensions::{K, N};

    /// A rhs's layout is the tuning key's reading of its strides: a pitched, batched or broadcast
    /// col rhs included, and a `[k, 1]` rhs whose one column strides by anything.
    #[test]
    fn the_layout_is_the_keys_reading() {
        let (k, n) = (64, 48);
        let cases: [(&[usize], &[usize]); 7] = [
            (&[k, n], &[1, k]),
            (&[k, n], &[1, k + 8]),
            (&[3, k, n], &[k * n, 1, k]),
            (&[3, k, n], &[0, 1, k]),
            (&[k, 1], &[1, 1]),
            (&[k, n], &[n, 1]),
            (&[k, n], &[2, 2 * k]),
        ];
        for (shape, strides) in cases {
            let meta = Metadata::new(shape.to_vec(), strides.to_vec());
            let layout = MatmulLayout::new(&meta, MatmulOperand::Rhs);
            let expected = match contiguous(&meta, [K, N]) {
                Some(dimension) if dimension == K => layout == MatmulLayout::Col,
                Some(_) => layout == MatmulLayout::Row,
                None => layout == MatmulLayout::Strided,
            };
            assert!(expected, "{shape:?} at {strides:?}: {layout:?}");
        }
    }

    /// Over its buffer's order a pitched col rhs is aligned to what its pitch divides, which
    /// its stated alignment, one element, does not show.
    #[test]
    fn a_col_rhs_buffer_alignment_reads_its_pitch() {
        let (k, n) = (64, 48);
        let (shape, strides) = ([k, n], [1, k + 8]);
        let pitched = MatmulLayout::Col.buffer_alignment(&shape, &strides);
        assert!(pitched.admits(8) && !pitched.admits(16));
        assert_eq!(
            MatmulLayout::Row.buffer_alignment(&shape, &strides),
            ElemAlignment::new(&shape, &strides)
        );
    }
}
