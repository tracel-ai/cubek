//! Non-TMA tile binding for [`StoredTensor`]: packed words, block scales, outer scales, and
//! contraction-constant scales.

use super::super::PlainTensor;
use super::base::{PackedStack, StoredRead, StoredTensor, WORD};
use cubecl::ir::ElemType;
use cubecl::prelude::TensorBinding;
use cubecl::tile::kind::Field;
use cubecl::tile::launch::{Arg, Decline, Labelled};
use cubecl::tile::layout::PhysicalAxisMap;
use cubecl::tile::{Dimension, Launcher, Projection, TileTensorLaunch};
use cubecl::zspace::metadata::Metadata;
use cubek_microkernel::matmul::MatmulBlocks;
use cubek_std::layout::stored::{BlockScales, Operand, OuterScale};
use cubek_std::layout::tile_order::{self, TileOrder};
use cubek_std::matmul_dimensions::{K, M, MI, blocked};
use cubek_std::routine::{ADMITTED_PLAN_RUNS, Breakable};

/// What should hold of a matrix bound with its block scales as words.
const SCALE_WORDS_OF_WHOLE_ROWS: &str =
    "block scales bound as words lie in rows, and no window of rows reads them";

/// What should hold of a block-scale row pitch bound as whole `u32` words.
const SCALE_WORDS_PITCH_ALIGNED: &str =
    "block scales bound as u32 words must have a 4-byte-aligned row pitch";

/// The extents of one scale, and the strides of a column of them.
const ONE_SCALE: [usize; 2] = [1, 1];

/// The strides of a run of scales, one a row of a single column.
const ONE_COLUMN_STRIDES: [usize; 2] = [1, 1];

impl StoredTensor {
    /// The matrix as one tile under `launcher`, its words `width` values wide: the words under
    /// their block scales, read as `scales` says, under the per-tensor scale where the scheme has
    /// one, multiplied in as `outer` says.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the tile engine refuses what the routine prepared, on block
    /// scales read as words that lie in tiles or under a window of rows, or on a non-4B-aligned
    /// scale row pitch.
    pub fn bind(
        &self,
        launcher: &Launcher,
        operand: Operand,
        width: usize,
        scales: BlockScales,
        outer: OuterScale,
    ) -> Result<TileTensorLaunch, Decline> {
        let packed = self.packed_ref();
        let lined = packed.lined;
        let rows_along = self.other_dimension(lined);
        let rows = self.stored_rows();
        let dimensions = self
            .stack_dim()
            .axis(self.rows_dim(rows_along))
            .axis(self.dim(lined))
            .build();
        let across = self.other_dimension(K);
        let values_dimensions = tile_order::values_dimensions(across);
        let values_bound: Vec<Dimension> = self.stacked_dimensions(&values_dimensions).collect();
        let scales_dimensions = tile_order::scales_dimensions(across);
        let scales_bound: Vec<Dimension> = self.stacked_dimensions(&scales_dimensions).collect();
        let (words_dimensions, words): (Vec<Dimension>, _) = match operand.tile_order() {
            None => (
                [rows_along, lined]
                    .into_iter()
                    .flat_map(|dimension| <[Dimension; 2]>::from(blocked(dimension)))
                    .collect(),
                launcher
                    .arg(
                        self.per_slab(packed.words.rows_unpacked(
                            rows,
                            self.matrix_extent(lined),
                            packed.scheme.num_quants(),
                        )),
                        WORD,
                    )
                    .gathered(dimensions),
            ),
            Some(order) => (
                values_dimensions.to_vec(),
                launcher
                    .arg(
                        packed.words.bound_as(
                            self.values_in_tiles(order, width / packed.scheme.num_quants()),
                        ),
                        WORD,
                    )
                    .dimensions(&values_bound),
            ),
        };
        let words = words.vectorize(width);
        let tiled_along = operand
            .scaled_along()
            .expect("a block-scaled matrix groups one of its dimensions");
        let (blocks_dimension, inside) = blocked(tiled_along);
        let blocks = self.matrix_extent(tiled_along) / launcher.space().extent(inside);
        let scale_rows = match operand.tile_order() {
            None => self.rows_dim(rows_along),
            Some(_) => PhysicalAxisMap::of(blocked(rows_along).1),
        };
        let outer_scales = self.outer_scales(launcher, &words_dimensions, tiled_along)?;
        match scales {
            BlockScales::Fields if self.read_as(operand).reads_scales_alone() => {
                let block_scales = self.scales_alone(
                    launcher,
                    rows,
                    blocks,
                    scale_rows,
                    blocks_dimension,
                    &scales_bound,
                );
                self.shifted_words(words).and_then(|words| {
                    Ok(Self::under_scales(
                        words,
                        self.shifted(block_scales.build()?.arg()),
                        outer_scales,
                        outer,
                    ))
                })
            }
            BlockScales::Fields => {
                let block_scales = self.scale_fields(
                    &operand,
                    launcher,
                    rows,
                    blocks,
                    scale_rows,
                    blocks_dimension,
                    &scales_bound,
                );
                self.shifted_words(words).and_then(|words| {
                    let field = self.block_scale_field();
                    let block_scales = self.shifted(block_scales.packed(field).build()?.arg());
                    Ok(Self::under_scales(words, block_scales, outer_scales, outer))
                })
            }
            BlockScales::Words
                if packed.window.is_some()
                    || operand.tile_order().is_some_and(TileOrder::scales_in_tiles) =>
            {
                Breakable::broken(SCALE_WORDS_OF_WHOLE_ROWS)
            }
            BlockScales::Words => self
                .scale_words(&operand, launcher, scale_rows, blocks_dimension, blocks)
                .and_then(|block_scales| {
                    let words = words.packed(packed.scheme.value).build()?.arg();
                    Ok(Self::under_scales(words, block_scales, outer_scales, outer))
                }),
        }
        .or_broken(ADMITTED_PLAN_RUNS)
    }

    /// `values`, its values bound as a tile, under its scales: one operand the kernel factors them
    /// out of.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the tile engine refuses the scales as the routine prepared them.
    pub fn bind_scales_along(
        &self,
        launcher: &Launcher,
        blocks: &MatmulBlocks,
        values: TileTensorLaunch,
    ) -> Result<TileTensorLaunch, Decline> {
        let StoredRead::ScalesAlong(scaled_along) = self.read() else {
            panic!("only 8-bit floats under scales constant along the contraction are bound so");
        };
        let (position, axis, count) = match scaled_along {
            Some(dimension) => {
                let position = blocked(dimension).1;
                (
                    position,
                    PhysicalAxisMap::of(position),
                    blocks.extent(dimension),
                )
            }
            None => (blocked(K).1, PhysicalAxisMap::broadcast(), 1),
        };
        let scales = self
            .block_scale_tensor()
            .bound_as(Metadata::new([count, 1], ONE_COLUMN_STRIDES));
        let scales = launcher
            .arg(scales, self.block_scale_tensor().elem())
            .gathered(Projection::new(
                &[position],
                &[axis, PhysicalAxisMap::broadcast()],
            ))
            .build()
            .or_broken(ADMITTED_PLAN_RUNS)?;
        Ok(values.scales(scales.arg()))
    }

    /// `values`, a producer's rows of 8-bit floats bound over [`MI`] and the row span, under this
    /// matrix's one scale a row, which the producer writes.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the tile engine refuses to gather the scales.
    pub fn bind_scales_of_rows(
        &self,
        launcher: &Launcher,
        values: TileTensorLaunch,
    ) -> Result<TileTensorLaunch, Decline> {
        assert_eq!(
            self.read(),
            StoredRead::ScalesAlong(Some(M)),
            "a producer's rows of 8-bit floats lie under one scale a row"
        );
        let rows = self.matrix_extent(M);
        let scales = self
            .block_scale_tensor()
            .bound_as(Metadata::new([rows], [1]));
        let scales = launcher
            .arg(scales, self.block_scale_tensor().elem())
            .dimensions(&[MI])
            .build()
            .or_broken(ADMITTED_PLAN_RUNS)?;
        Ok(values.scales(scales.arg()))
    }
}

impl StoredTensor {
    pub(super) fn under_scales(
        words: TileTensorLaunch,
        block_scales: TileTensorLaunch,
        outer_scales: Option<TileTensorLaunch>,
        outer: OuterScale,
    ) -> TileTensorLaunch {
        match (outer, outer_scales) {
            (OuterScale::Factored, Some(scales)) => words.scales(block_scales).scales(scales),
            (OuterScale::Kept, Some(scales)) => words
                .scales(block_scales.scales(scales))
                .scales(TileTensorLaunch::one()),
            (OuterScale::Factored | OuterScale::Kept, None) => {
                words.scales(block_scales).scales(TileTensorLaunch::one())
            }
        }
    }

    pub(super) fn outer_scales(
        &self,
        launcher: &Launcher,
        words_dimensions: &[Dimension],
        tiled_along: Dimension,
    ) -> Result<Option<TileTensorLaunch>, Decline> {
        let packed = self.packed_ref();
        let lined = self
            .dimensions()
            .iter()
            .position(|&dimension| dimension == packed.lined);
        let (Some(level), Some(scales), Some(lined)) = (
            packed.scheme.levels().nth(1),
            packed.outer_scales.as_ref(),
            lined,
        ) else {
            return Ok(None);
        };
        let Some(along) = Operand::constant_along(&level, lined) else {
            return Ok(None);
        };
        let (binding, projection) = match along {
            None => (
                scales.bound_as(Metadata::new(ONE_SCALE, ONE_SCALE)),
                Self::over_whole_matrix(words_dimensions, tiled_along),
            ),
            Some(_) => self.outer_scales_of_rows(scales),
        };
        let outer = launcher
            .arg(binding, ElemType::from_scale_dtype(level.dtype))
            .gathered(projection)
            .build()
            .or_broken(ADMITTED_PLAN_RUNS)?;
        Ok(Some(outer.arg()))
    }

    fn outer_scales_of_rows(&self, scales: &PlainTensor) -> (TensorBinding, Projection) {
        let packed = self.packed_ref();
        let row = PhysicalAxisMap::of(blocked(self.rows_dimension()).1);
        let binding = scales.bound_as(Metadata::new([self.stored_rows(), 1], ONE_SCALE));
        let shared =
            matches!(packed.stack, Some(PackedStack::Slabs { along, .. }) if along == packed.lined);
        let (binding, axes) = match shared {
            true => (binding, Projection::axes()),
            false => (self.per_slab(binding), self.stack_dim()),
        };
        (
            binding,
            axes.axis(row).axis(PhysicalAxisMap::broadcast()).build(),
        )
    }

    fn shifted_words(&self, words: Arg<'_, Labelled>) -> Result<TileTensorLaunch, Decline> {
        Ok(self.shifted(words.packed(self.packed_ref().scheme.value).build()?.arg()))
    }

    fn shifted(&self, arg: TileTensorLaunch) -> TileTensorLaunch {
        match self.runtime_offsets() {
            offsets if offsets.is_empty() => arg,
            offsets => arg.runtime_map(Vec::new(), offsets),
        }
    }

    pub(super) fn scales_alone<'l>(
        &self,
        launcher: &'l Launcher,
        rows: usize,
        blocks: usize,
        scale_rows: PhysicalAxisMap,
        blocks_dimension: Dimension,
        scales_dimensions: &'l [Dimension],
    ) -> Arg<'l, Labelled> {
        let scale = ElemType::from_scale_dtype(Self::block_scales_meta(self.packed_ref()).dtype);
        match self.scales_in_tiles(1) {
            None => launcher
                .arg(self.per_slab(self.block_scale_bytes(rows, blocks)), scale)
                .gathered(self.scales_gathered(scale_rows, blocks_dimension)),
            Some(stated) => launcher
                .arg(self.block_scale_tensor().bound_as(stated), scale)
                .dimensions(scales_dimensions),
        }
        .vectorize(1)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the planned reads beside the grid the scales are gathered over"
    )]
    pub(super) fn scale_fields<'l>(
        &self,
        operand: &Operand,
        launcher: &'l Launcher,
        rows: usize,
        blocks: usize,
        scale_rows: PhysicalAxisMap,
        blocks_dimension: Dimension,
        scales_dimensions: &'l [Dimension],
    ) -> Arg<'l, Labelled> {
        let rows_a_read = operand.scale_read(self.other_dimension(K));
        match self.scales_in_tiles(rows_a_read) {
            None => launcher
                .arg(
                    self.per_slab(self.block_scale_tensor().rows(rows, blocks)),
                    WORD,
                )
                .gathered(self.scales_gathered(scale_rows, blocks_dimension)),
            Some(stated) => launcher
                .arg(self.block_scale_tensor().bound_as(stated), WORD)
                .dimensions(scales_dimensions),
        }
        .vectorize(operand.scale_read_values())
    }

    fn scales_gathered(
        &self,
        scale_rows: PhysicalAxisMap,
        blocks_dimension: Dimension,
    ) -> Projection {
        self.stack_dim()
            .axis(scale_rows)
            .axis(self.dim(self.packed_ref().lined))
            .build()
            .scales_per(blocks_dimension)
    }

    fn block_scale_bytes(&self, rows: usize, blocks: usize) -> TensorBinding {
        let scale =
            ElemType::from_scale_dtype(Self::block_scales_meta(self.packed_ref()).dtype).size();
        let per_element = self.block_scale_tensor().elem().size();
        let step = self
            .block_scale_tensor()
            .row_step()
            .map_or(blocks, |step| step * per_element / scale);
        self.block_scale_tensor()
            .bound_as(Metadata::new([rows, blocks], [step, 1]))
    }

    pub(super) fn scale_words(
        &self,
        operand: &Operand,
        launcher: &Launcher,
        scale_rows: PhysicalAxisMap,
        blocks_dimension: Dimension,
        blocks: usize,
    ) -> Result<TileTensorLaunch, Decline> {
        let per_word = operand.scales_per_word();
        let rows = self.stored_rows();
        let binding = self.block_scale_words(rows, blocks / per_word)?;
        let arg = launcher.arg(self.per_slab(binding), WORD).gathered(
            self.stack_dim()
                .axis(scale_rows)
                .axis(PhysicalAxisMap::of(blocks_dimension).over(per_word))
                .build(),
        );
        Ok(arg.words(self.block_scale_field()).build()?.arg())
    }

    /// The block scales as `u32` words, validating that multi-row buffers have a 4-byte-aligned
    /// row pitch (preventing silent truncation on unaligned pitches or rank-1 `u8` scale tensors).
    pub(super) fn block_scale_words(
        &self,
        rows: usize,
        words: usize,
    ) -> Result<TensorBinding, Decline> {
        let scales = self.block_scale_tensor();
        let binding = scales.binding();
        let row_stride_words = if rows <= 1 {
            words
        } else {
            if binding.shape.rank() < 2 {
                return Breakable::broken(SCALE_WORDS_PITCH_ALIGNED);
            }
            let pitch_bytes = binding.strides[0].saturating_mul(scales.elem().size());
            if pitch_bytes == 0 || !pitch_bytes.is_multiple_of(4) {
                return Breakable::broken(SCALE_WORDS_PITCH_ALIGNED);
            }
            pitch_bytes / 4
        };
        Ok(scales.bound_as(Metadata::new([rows, words], [row_stride_words, 1])))
    }

    pub(super) fn block_scale_field(&self) -> Field {
        Field::of_scale(Self::block_scales_meta(self.packed_ref()).dtype)
    }

    fn over_whole_matrix(words_dimensions: &[Dimension], tiled_along: Dimension) -> Projection {
        let inside = blocked(tiled_along).1;
        let dimensions: Vec<Dimension> = words_dimensions
            .iter()
            .copied()
            .filter(|&dimension| dimension != inside)
            .collect();
        Projection::new(
            &dimensions,
            &[PhysicalAxisMap::broadcast(), PhysicalAxisMap::broadcast()],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::UIntKind;
    use cubek_std::layout::tile_order::nvfp4_scheme;
    use cubek_std::matmul_dimensions::N;
    use cubek_test_utils::client;

    #[test]
    fn block_scale_words_rejects_unaligned_pitch_and_rank1_multi_row() {
        let client = client();
        let u8s = ElemType::UInt(UIntKind::U8);
        let scheme = nvfp4_scheme();

        // Multi-row rank-2 u8 scales with odd pitch (5 bytes, not a multiple of 4).
        let unaligned = StoredTensor::new(
            PlainTensor::zeros(&client, &[4, 8], [8, 1], WORD),
            PlainTensor::zeros(&client, &[4, 4], [5, 1], u8s),
            Some(PlainTensor::zeros(&client, &[1, 1], [1, 1], WORD)),
            scheme,
            K,
            None,
            [(K, 64), (N, 4)],
        );
        assert!(matches!(
            unaligned.block_scale_words(4, 1),
            Err(Decline::Broken { .. })
        ));

        // Multi-row rank-1 u8 scales (stride[0] == 1 -> 1 / 4 would truncate to 0).
        let rank1 = StoredTensor::new(
            PlainTensor::zeros(&client, &[4, 8], [8, 1], WORD),
            PlainTensor::zeros(&client, &[16], [1], u8s),
            Some(PlainTensor::zeros(&client, &[1, 1], [1, 1], WORD)),
            scheme,
            K,
            None,
            [(K, 64), (N, 4)],
        );
        assert!(matches!(
            rank1.block_scale_words(4, 1),
            Err(Decline::Broken { .. })
        ));
    }
}
