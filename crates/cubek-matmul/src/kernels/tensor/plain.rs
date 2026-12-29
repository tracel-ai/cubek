//! Matmul-specific block-split layout extensions ([`PlainTensorMatmulExt`]) on [`PlainTensor`].

use cubecl::client::Client;
use cubecl::tile::Dimension;
use cubecl::tile::layout::ElemAlignment;
use cubecl::zspace::Tiling;
use cubecl::zspace::metadata::Metadata;
use cubek_microkernel::matmul::{MatmulBlocks, MatmulLayout};
use cubek_std::layout::{Fragments, fragments_of};
use cubek_std::tensor::PlainTensor;

/// Matmul-specific layout and block-split view operations on [`PlainTensor`].
pub trait PlainTensorMatmulExt: Sized {
    /// Alignment as a matmul product reads this tensor laid as `layout`: in tiles, the stored
    /// piece; otherwise the layout's buffer alignment.
    fn buffer_alignment(&self, layout: MatmulLayout) -> ElemAlignment;

    /// This tensor restated over the axes of `blocks` (`rows` by `columns`), keeping leading
    /// `batches` ahead of the block-split dimensions.
    fn restated(
        &self,
        blocks: &MatmulBlocks,
        rows: Dimension,
        columns: Dimension,
        batches: &[Dimension],
    ) -> (Self, Vec<Dimension>);

    /// This `[sources, k]` tensor as a `[sources, 1, k]` pool of one-row pages restated over
    /// `blocks`, led by `page_axis`.
    fn restated_pool(
        &self,
        blocks: &MatmulBlocks,
        dimensions: [Dimension; 2],
        page_axis: Dimension,
    ) -> (Self, Vec<Dimension>);

    /// This `[.., rows, values]` buffer stated as `[.., blocks, values / blocks, rows]`, the blocks
    /// left out where there is one: the same bytes, a line of `run_value_count` values lying along
    /// the values while the rows are the innermost coordinate.
    ///
    /// # Assumptions
    ///
    /// - It is not storage-tiled, has rank at least two and steps its values one by one.
    /// - `run_value_count` divides the values one block holds.
    fn across_runs(&self, block_count: usize, run_value_count: usize) -> Self;

    /// This operand where it lies when storage tiles split evenly into `block`, or a contiguous
    /// row-major copy otherwise.
    fn readable_in_blocks(self, client: &Client, block: Option<usize>) -> Self;
}

impl PlainTensorMatmulExt for PlainTensor {
    fn buffer_alignment(&self, layout: MatmulLayout) -> ElemAlignment {
        match self.is_tiled() {
            true => self.elem_alignment(),
            false => layout.buffer_alignment(&self.binding().shape, &self.binding().strides),
        }
    }

    fn restated(
        &self,
        blocks: &MatmulBlocks,
        rows: Dimension,
        columns: Dimension,
        batches: &[Dimension],
    ) -> (Self, Vec<Dimension>) {
        if self.is_tiled() {
            return restated_in_pieces(self, blocks, [rows, columns]);
        }
        let (shape, strides) = (&self.binding().shape, &self.binding().strides);
        let kept = batches.len();
        let dense = match kept {
            0 => self.as_rows(blocks.extent(rows), blocks.extent(columns)),
            _ => self.clone(),
        };
        let step = dense.row_step().unwrap_or(blocks.extent(columns));
        let dims = blocks.restated_dims(rows, columns, step);
        let meta = Metadata::new(
            shape[..kept]
                .iter()
                .copied()
                .chain(dims.iter().map(|&(_, extent, _)| extent))
                .collect::<Vec<_>>(),
            strides[..kept]
                .iter()
                .copied()
                .chain(dims.iter().map(|&(_, _, stride)| stride))
                .collect::<Vec<_>>(),
        );
        (
            dense.viewed(meta),
            dims.iter().map(|&(axis, _, _)| axis).collect(),
        )
    }

    fn restated_pool(
        &self,
        blocks: &MatmulBlocks,
        [rows, columns]: [Dimension; 2],
        page_axis: Dimension,
    ) -> (Self, Vec<Dimension>) {
        let one_row = MatmulBlocks { m: 1, ..*blocks };
        let (pool, axes) = self
            .pool_of_rows()
            .restated(&one_row, rows, columns, &[page_axis]);
        (pool, [page_axis].into_iter().chain(axes).collect())
    }

    fn across_runs(&self, block_count: usize, run_value_count: usize) -> Self {
        let (shape, strides) = (&self.binding().shape, &self.binding().strides);
        let leading = shape.len() - 2;
        let (row_count, row_step) = (shape[leading], strides[leading]);
        let block_value_count = shape[leading + 1] / block_count;
        let blocks = (block_count > 1).then_some((block_count, block_value_count));
        let axes: Vec<(usize, usize)> = (0..leading)
            .map(|axis| (shape[axis], strides[axis]))
            .chain(blocks)
            .chain([
                (block_value_count / run_value_count, run_value_count),
                (row_count, row_step),
                (run_value_count, 1),
            ])
            .collect();
        let whole = axes.len() - 3;
        let fragments: Vec<usize> = (0..whole).map(|_| 1).chain([2, 1]).collect();
        let (shape, strides): (Vec<usize>, Vec<usize>) = axes.into_iter().unzip();
        self.viewed(
            Metadata::new(shape, strides)
                .with_tiling(Tiling::new(&fragments).expect("a matrix has few dims"))
                .expect("the tiling lists the axes"),
        )
    }

    fn readable_in_blocks(self, client: &Client, block: Option<usize>) -> Self {
        let splits = match (fragments_of::<2>(&self.meta()), block) {
            (Ok([_, contracted]), Some(block)) => Self::split_pieces(&contracted, block).is_some(),
            (Ok(_), None) => true,
            (Err(_), _) => false,
        };
        match self.is_tiled() && splits && !self.is_tiled_column_first() {
            true => self,
            false => self.make_contiguous(client),
        }
    }
}

/// Restates a storage-tiled 2D matrix over `blocks`, splitting any piece that straddles a block
/// boundary into two physical axes.
fn restated_in_pieces(
    tensor: &PlainTensor,
    blocks: &MatmulBlocks,
    dimensions: [Dimension; 2],
) -> (PlainTensor, Vec<Dimension>) {
    let matrix = fragments_of::<2>(&tensor.meta()).expect("one matrix, stored in tiles");
    let mut pieces: Vec<(Dimension, Fragments)> = Vec::new();
    for (dimension, stored) in dimensions.into_iter().zip(matrix) {
        let [(block, count), (inside, extent)] = blocks.dimensions(dimension);
        let (across, within) = match count {
            1 => (Fragments::new(), stored.clone()),
            _ => PlainTensor::split_pieces(&stored, extent).expect("tiles a block of K splits"),
        };
        let within = match count > 1 && PlainTensor::block_in_one_tile(&stored, extent) {
            true => PlainTensor::stated_whole(within),
            false => within,
        };
        if count > 1 {
            pieces.push((block, across));
        }
        pieces.push((inside, within));
    }
    let mut axes: Vec<(usize, usize)> = pieces
        .iter()
        .flat_map(|(_, pieces)| pieces.iter().copied())
        .collect();
    axes.sort_by_key(|&(extent, stride)| core::cmp::Reverse((stride, extent)));
    let mut listed = vec![false; axes.len()];
    let mut place = |piece: &(usize, usize)| {
        let axis = (0..axes.len())
            .find(|&axis| !listed[axis] && axes[axis] == *piece)
            .expect("every piece is an axis");
        listed[axis] = true;
        axis
    };
    let placed: Vec<Vec<usize>> = pieces
        .iter()
        .map(|(_, pieces)| pieces.iter().map(&mut place).collect())
        .collect();
    let (shape, strides): (Vec<usize>, Vec<usize>) = axes.iter().copied().unzip();
    let meta = Metadata::new(shape, strides)
        .with_tiling(Tiling::from_physical_dims(&placed).expect("each axis is one piece"))
        .expect("the tiling lists the axes");
    (
        tensor.viewed(meta),
        pieces.iter().map(|&(dimension, _)| dimension).collect(),
    )
}
