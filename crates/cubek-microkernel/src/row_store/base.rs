use core::num::NonZeroUsize;
use cubecl::features::Plane;
use cubecl::ir::{ElemType, FloatKind, UIntKind};
use cubecl::quant::scheme::{
    BlockExtent, BlockScale, BlockSize, QuantScheme, QuantStore, QuantValue, ScaleDtype,
};
use cubecl::tile::kind::Field;
use cubecl::tile::launch::{Decline, MaskedExtent, VectorRequirement};
use cubecl::tile::{Dimension, Partitioning, Space};
use cubecl::zspace::metadata::Metadata;
use cubek_std::Hardware;
use cubek_std::matmul_dimensions::{K, KB, KI, MB, MI};

/// The dimension a producer's rows run along: the rows of the product's lhs it writes, which a
/// packed matrix binds as the position inside the one block of the product's rows.
pub const ROWS: Dimension = MI;
/// The dimension a producer's row spans: the contraction of the product its rows feed.
pub const WIDTH: Dimension = K;

/// What a packed store declines before preparing anything: an output whose scales are not blocks
/// along the row, under at most one scale over the whole tensor, or a row that is not whole words
/// of block scales, which every read of them takes.
pub const PACKED_STORE_UNSERVED: Decline = Decline::FormatUnserved {
    why: "a packed store writes block scales along each row, whole words of them a row, under at \
          most one scale over the whole tensor",
};

/// How a producer stores the rows it computes: as its element, packed under block scales of
/// `block` elements along each row, `scales_per_word` of them a word, or as 8-bit floats under one
/// scale a row, each as the lhs of a product reads it.
///
/// It decides the space the producer runs over: a plain or a scaled store's rows and row span are
/// [`ROWS`] and [`WIDTH`]; a packed one's are the dimensions a packed matrix binds over, [`M`] and
/// [`K`] each split into its blocks and the position inside one, so its output binds as a
/// product's packed lhs does and the producer's own operands are restated over the same space.
///
/// [`M`]: cubek_std::matmul_dimensions::M
/// [`K`]: cubek_std::matmul_dimensions::K
///
/// # Assumptions
///
/// - A packed store's rows are whole words of its block scales, as [`packed`](Self::packed)
///   builds it.
///
/// # Guarantees
///
/// - A plain store asks nothing of the device and stages nothing; an encoding one stages a cube's
///   rows and needs plane instructions ([`runs_on`](Self::runs_on)).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RowStore {
    /// Each line written as computed.
    Plain,
    /// Each row encoded in blocks of `block` elements, under the scales the store calibrates,
    /// stored `scales_per_word` to a word: a run an owner writes is whole words of them, since a
    /// word of scales is read and written whole.
    Packed {
        block: NonZeroUsize,
        scales_per_word: NonZeroUsize,
    },
    /// Each row encoded as 8-bit floats under one scale the store calibrates over the whole row,
    /// which the product applies outside its sum: a cube encodes whole rows, since no two cubes
    /// write one scale.
    Scaled,
}

/// What one owner of a cube holds in shared memory under a packed store: the elements of its row
/// it stages, and the bytes it holds of its own beside them.
///
/// # Assumptions
///
/// - None.
///
/// # Guarantees
///
/// - [`bytes`](Self::bytes) counts the stage at its element's size beside the scratch bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OwnerMemory {
    /// Elements of its row the owner stages.
    pub staged_elements: usize,
    /// The element the stage holds.
    pub element: ElemType,
    /// Shared memory the owner holds of its own, past its stage.
    pub scratch_bytes: usize,
}

impl OwnerMemory {
    /// Bytes the owner holds: its stage and its own.
    pub fn bytes(&self) -> usize {
        self.staged_elements * self.element.size() + self.scratch_bytes
    }
}

impl RowStore {
    /// The store a packed output under `scheme` takes for rows of `width` elements: block scales
    /// along the last dimension, whole words of them a row, under at most one scale over the whole
    /// tensor, which the store reads and never writes. A producer that writes its rows in one pass
    /// cannot take the largest magnitude of rows it has not computed yet, so that scale is the
    /// caller's, a calibrated one.
    ///
    /// # Assumptions
    ///
    /// - None.
    ///
    /// # Guarantees
    ///
    /// - A [`Packed`](Self::Packed) store of the scheme's one block along the row and of as many
    ///   scales a word as their width fits, its rows of `width` whole words of scales.
    ///
    /// # Errors
    ///
    /// [`PACKED_STORE_UNSERVED`]: a scheme of no level or more than two, a second level over less
    /// than the tensor, a scale a value, a block not along the row alone, a scale wider than a
    /// word, or a row of part of a word of scales.
    pub fn packed(scheme: &QuantScheme, width: usize) -> Result<Self, Decline> {
        let mut levels = scheme.levels();
        let (Some(blocks), outer, None) = (levels.next(), levels.next(), levels.next()) else {
            return Err(PACKED_STORE_UNSERVED);
        };
        if outer.is_some_and(|outer| outer.size != BlockSize::TENSOR) {
            return Err(PACKED_STORE_UNSERVED);
        }
        let block = match (blocks.size.extents[0], scheme.packing_dim()) {
            (BlockExtent::VALUE, _) => return Err(PACKED_STORE_UNSERVED),
            (BlockExtent::Values(block), Some(0))
                if blocks.size == BlockSize::new([block.get()]) =>
            {
                NonZeroUsize::from(block)
            }
            _ => return Err(PACKED_STORE_UNSERVED),
        };
        let scales_per_word = NonZeroUsize::new(Field::of_scale(blocks.dtype).per_word())
            .ok_or(PACKED_STORE_UNSERVED)?;
        let store = Self::Packed {
            block,
            scales_per_word,
        };
        match width.is_multiple_of(store.cube_run_step_of_row(width)) {
            true => Ok(store),
            false => Err(PACKED_STORE_UNSERVED),
        }
    }

    /// The dimensions `rows` rows are stated over: [`ROWS`], or the one block of the product's rows
    /// and the rows inside it.
    ///
    /// # Guarantees
    ///
    /// - The dimensions' extents multiply to `rows`.
    pub fn rows_dimensions(&self, rows: usize) -> Vec<(Dimension, usize)> {
        match self {
            Self::Plain | Self::Scaled => vec![(ROWS, rows)],
            Self::Packed { .. } => vec![(MB, 1), (ROWS, rows)],
        }
    }

    /// The dimensions `extent` elements of a row are stated over: [`WIDTH`], or its blocks and the
    /// position inside one.
    ///
    /// # Assumptions
    ///
    /// - Under a packed store, `extent` is whole blocks.
    ///
    /// # Guarantees
    ///
    /// - The dimensions' extents multiply to `extent`.
    ///
    /// # Panics
    ///
    /// Where `extent` is not whole blocks: a store's every run is.
    pub fn width_dimensions(&self, extent: usize) -> Vec<(Dimension, usize)> {
        match self {
            Self::Plain | Self::Scaled => vec![(WIDTH, extent)],
            Self::Packed { block, .. } => {
                assert!(
                    extent.is_multiple_of(block.get()),
                    "a packed store states whole blocks of a row, not {extent} elements"
                );
                vec![(KB, extent / block.get()), (KI, block.get())]
            }
        }
    }

    /// The dimension a row is cut along between owners or cubes: [`WIDTH`], or its blocks.
    ///
    /// # Guarantees
    ///
    /// - It is one of the dimensions [`width_dimensions`](Self::width_dimensions) states.
    pub fn cut(&self) -> Dimension {
        match self {
            Self::Plain | Self::Scaled => WIDTH,
            Self::Packed { .. } => KB,
        }
    }

    /// The elements an owner's run of a row in a cube's stage comes in whole multiples of: one, or
    /// a block, which a packed stage states the row in.
    ///
    /// # Guarantees
    ///
    /// - At least one.
    pub fn owner_run_step(&self) -> usize {
        match self {
            Self::Plain | Self::Scaled => 1,
            Self::Packed { block, .. } => block.get(),
        }
    }

    /// The elements a cube's run of a row of `row` elements comes in whole multiples of: one,
    /// whole words of block scales, since a word of scales is bound, read and written whole and no
    /// two cubes write one, or the whole row, whose one scale no two cubes write.
    ///
    /// # Guarantees
    ///
    /// - At least one where `row` is.
    pub fn cube_run_step_of_row(&self, row: usize) -> usize {
        match self {
            Self::Plain => 1,
            Self::Scaled => row,
            Self::Packed {
                block,
                scales_per_word,
            } => block.get() * scales_per_word.get(),
        }
    }

    /// Whether `hw` runs this store: every device a plain one, and one that encodes its rows
    /// where the device has plane instructions, which its encoding calibrates scales with, the
    /// lanes holding their values meeting through the plane.
    ///
    /// # Assumptions
    ///
    /// - None.
    ///
    /// # Guarantees
    ///
    /// - `Ok` for a plain store on every device, and for an encoding one wherever the device has
    ///   plane instructions.
    ///
    /// # Errors
    ///
    /// [`Decline::PlanesUnavailable`] for an encoding store on a device without plane
    /// instructions.
    pub fn runs_on(&self, hw: &Hardware) -> Result<(), Decline> {
        let planes = hw.properties.features.plane.contains(Plane::Ops);
        match (self, planes) {
            (Self::Packed { .. } | Self::Scaled, false) => Err(Decline::PlanesUnavailable),
            _ => Ok(()),
        }
    }

    /// The owners a cube holds at most on `hw` under this store, each holding `owner` in shared
    /// memory: as many as the device's budget holds, or no bound for a plain store, which stages
    /// nothing.
    ///
    /// # Guarantees
    ///
    /// - At least one, so a cube always holds an owner; an owner past the budget is the
    ///   launcher's to decline.
    pub fn owners_staged(&self, hw: &Hardware, owner: OwnerMemory) -> usize {
        match self {
            Self::Plain => usize::MAX,
            Self::Packed { .. } | Self::Scaled => {
                (hw.shared_memory_budget() / owner.bytes().max(1)).max(1)
            }
        }
    }

    /// The dimensions a kernel leaves to the launch: the rows of a plain store. An encoding
    /// store's scales vary along the rows, and the tile engine windows them through extents it
    /// knows at expansion, so its rows are compiled in, as a product's packed lhs's are.
    ///
    /// # Guarantees
    ///
    /// - Every dimension returned is one [`rows_dimensions`](Self::rows_dimensions) states.
    pub fn dynamic_dimensions(&self) -> &'static [Dimension] {
        match self {
            Self::Plain => &[ROWS],
            Self::Packed { .. } | Self::Scaled => &[],
        }
    }

    /// The mask `partitioning`'s tiles put on `operand`'s row where they overhang it anywhere along
    /// the dimensions it is stated over, or none where they do not: a plain or a scaled row's lines
    /// are tested against its width, which a dividing width never straddles; a packed row's edge spans its
    /// blocks and the position inside one, two dimensions no line can be tested along whole, so it
    /// binds one element at a time.
    ///
    /// # Assumptions
    ///
    /// - `partitioning` runs over a space this store states.
    ///
    /// # Guarantees
    ///
    /// - A mask exactly where a tile overhangs the row.
    pub fn mask<O: Copy + Eq>(
        &self,
        operand: O,
        partitioning: &Partitioning,
    ) -> Option<VectorRequirement<O>> {
        match self {
            Self::Plain | Self::Scaled => partitioning
                .overhangs(WIDTH)
                .then(|| VectorRequirement::masked(operand, partitioning.space(), WIDTH)),
            Self::Packed { .. } => (partitioning.overhangs(KB) || partitioning.overhangs(KI))
                .then_some(VectorRequirement::Masked {
                    operand,
                    extent: MaskedExtent::Unknown,
                }),
        }
    }

    /// The stage a cube writes its rows into first: none for a plain store, which writes them
    /// straight out, or the cube's box over the dimensions the encoded output binds over (for a
    /// packed matrix the rows, the blocks of the row and the position inside one; for scaled rows
    /// the rows and the row span), each at the cube's extent along it. A dimension of the cube's
    /// box the output does not run along, a batch entry the partitioning walks apart or the halves
    /// of a gated row, is left out, as the encoding's window, which the stage must be, leaves it
    /// out. So is the one block of the product's rows: a window in rows runs along it one wide,
    /// which the encoding drops, and a window in tile order does not run along it at all.
    ///
    /// # Guarantees
    ///
    /// - [`CubeStage::Direct`] exactly for a plain store.
    pub fn cube_stage(&self, cube_box: &Space) -> CubeStage {
        match self {
            Self::Plain => CubeStage::Direct,
            Self::Packed { .. } => CubeStage::encoded(cube_box, &[MI, KB, KI]),
            Self::Scaled => CubeStage::encoded(cube_box, &[ROWS, WIDTH]),
        }
    }

    /// Bytes of shared memory a cube's stage of `elements` elements of `element` takes: none for
    /// a plain store.
    ///
    /// # Guarantees
    ///
    /// - The bytes of the stage [`cube_stage`](Self::cube_stage) states over `elements`.
    pub fn stage_bytes(&self, elements: usize, element: ElemType) -> usize {
        match self {
            Self::Plain => 0,
            Self::Packed { .. } | Self::Scaled => elements * element.size(),
        }
    }

    /// `meta`, rows whose leading dims `leading` names, as the store binds them: as they lie over
    /// `leading` then [`WIDTH`], or, packed, with the last dim split into the blocks and the
    /// position inside one.
    ///
    /// # Assumptions
    ///
    /// - `meta` has a last dim, the rows' width, and under a packed store it is whole blocks.
    /// - `leading` names every dim of `meta` but its last.
    ///
    /// # Guarantees
    ///
    /// - The restated metadata addresses exactly the cells `meta` does.
    ///
    /// # Panics
    ///
    /// Under a packed store, where `meta` has no dim or its last is not whole blocks.
    pub fn restated(&self, meta: &Metadata, leading: &[Dimension]) -> (Metadata, Vec<Dimension>) {
        match self {
            Self::Plain | Self::Scaled => (meta.clone(), [leading, &[WIDTH]].concat()),
            Self::Packed { block, .. } => {
                let (shape, strides) = (meta.shape(), meta.strides());
                let (Some((&width, outer_shape)), Some((&step, outer_steps))) =
                    (shape.split_last(), strides.split_last())
                else {
                    panic!("a packed store restates rows that have a last dim, their width");
                };
                let block = block.get();
                assert!(
                    width.is_multiple_of(block),
                    "a packed store restates rows of whole blocks of {block}, not {width} elements"
                );
                let dims = [outer_shape, &[width / block, block]].concat();
                let steps = [outer_steps, &[block * step, step]].concat();
                (Metadata::new(dims, steps), [leading, &[KB, KI]].concat())
            }
        }
    }

    /// The storage element and quantization scheme representing this store when binding an output
    /// operand, or `None` for [`RowStore::Plain`].
    ///
    /// # Guarantees
    ///
    /// - Returns `Ok(None)` for `Plain`, `Ok(Some((E4M3, fp8_per_row)))` for `Scaled`, and a
    ///   packed `U32` per-block `E4M3` scheme for `Packed` stores whose block size fits in `u8`
    ///   and whose `scales_per_word` is `1` (`F32`), `2` (`F16`), or `4` (`UE8M0`).
    ///
    /// # Errors
    ///
    /// Returns [`PACKED_STORE_UNSERVED`] when a packed store's block size exceeds `u8::MAX` or its
    /// `scales_per_word` matches no supported scale dtype.
    pub fn try_into_quant_scheme(self) -> Result<Option<(ElemType, QuantScheme)>, Decline> {
        match self {
            Self::Plain => Ok(None),
            Self::Scaled => Ok(Some((
                ElemType::Float(FloatKind::E4M3),
                QuantScheme::fp8_per_row(),
            ))),
            Self::Packed {
                block,
                scales_per_word,
            } => packed_store_scheme(block, scales_per_word).map(Some),
        }
    }
}

/// Converts a packed [`RowStore`]'s block size and scales-per-word count into its storage element
/// and quantization scheme.
fn packed_store_scheme(
    block: NonZeroUsize,
    scales_per_word: NonZeroUsize,
) -> Result<(ElemType, QuantScheme), Decline> {
    let block = u8::try_from(block.get()).map_err(|_| PACKED_STORE_UNSERVED)?;
    let scale = match scales_per_word.get() {
        4 => ScaleDtype::UE8M0,
        2 => ScaleDtype::F16,
        1 => ScaleDtype::F32,
        _ => return Err(PACKED_STORE_UNSERVED),
    };
    Ok((
        ElemType::UInt(UIntKind::U32),
        QuantScheme::new(QuantValue::E4M3, QuantStore::PackedU32(0))
            .with_levels([BlockScale::per_block([block], scale)]),
    ))
}

/// The stage a cube's owners write their rows into before they reach the output: none, or one of
/// the cube's box, encoded into the packed output once every owner has written it. A comptime
/// decision of the kernel, read off the routine's [`RowStore`] and the cube's box.
///
/// # Assumptions
///
/// - An encoded stage's box is the encoded output's window of the cube, as
///   [`RowStore::cube_stage`] states it.
///
/// # Guarantees
///
/// - Under [`Encoded`](Self::Encoded), the cube's owners write the stage and the cube encodes it
///   once every owner has ([`CubeStore`](crate::row_store::CubeStore)).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum CubeStage {
    /// Each owner writes its lines straight into its window of the output.
    Direct,
    /// Each owner writes its lines into its run of a stage over `cube_box`, laid out in rows.
    Encoded { cube_box: Space },
}

impl CubeStage {
    /// A stage over `dimensions`, each at `cube_box`'s extent along it, or one wide where the box
    /// does not run along it.
    fn encoded(cube_box: &Space, dimensions: &[Dimension]) -> Self {
        let dimensions: Vec<(Dimension, usize)> = dimensions
            .iter()
            .map(|&dimension| match cube_box.contains(dimension) {
                true => (dimension, cube_box.extent(dimension)),
                false => (dimension, 1),
            })
            .collect();
        Self::Encoded {
            cube_box: Space::new(&dimensions),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::FloatKind;
    use cubecl::quant::scheme::{BlockScale, QuantStore, QuantValue, ScaleDtype};
    use cubecl::tile::Levels;
    use cubek_std::devices;

    /// A plain row its tiles overhang is masked at its width, which a width dividing it never
    /// straddles; a packed row its blocks overhang at an unknown edge, one element at a time; a
    /// row no tile overhangs is not masked at all.
    #[test]
    fn a_row_its_tiles_overhang_is_masked_at_its_edge() {
        let plain = |width: usize| {
            let space = Space::new(&[(ROWS, 4), (WIDTH, width)]);
            let levels = Levels::leaf(&[(ROWS, 1), (WIDTH, 64)])
                .planes(&[(ROWS, 1)])
                .cubes(&[WIDTH, ROWS])
                .build();
            RowStore::Plain.mask('x', &Partitioning::new(space, levels))
        };
        assert_eq!(
            plain(100),
            Some(VectorRequirement::Masked {
                operand: 'x',
                extent: MaskedExtent::Known(100),
            })
        );
        assert_eq!(plain(128), None);
        let packed = RowStore::Packed {
            block: NonZeroUsize::new(32).unwrap(),
            scales_per_word: NonZeroUsize::new(4).unwrap(),
        };
        let space = Space::new(&[(MB, 1), (MI, 4), (KB, 3), (KI, 32)]);
        let levels = Levels::leaf(&[(MI, 1), (KB, 2), (KI, 32)])
            .planes(&[(MI, 1)])
            .cubes(&[KB, MI])
            .build();
        assert_eq!(
            packed.mask('x', &Partitioning::new(space, levels)),
            Some(VectorRequirement::Masked {
                operand: 'x',
                extent: MaskedExtent::Unknown,
            })
        );
    }

    /// Block scales along the row are a packed store, its scales as many a word as their width
    /// fits, under one scale over the whole tensor or none.
    #[test]
    fn a_packed_store_is_block_scales_along_the_row() {
        let mxfp8 = scheme(QuantValue::E4M3, 32, ScaleDtype::UE8M0);
        assert_eq!(
            RowStore::packed(&mxfp8, 2560),
            Ok(RowStore::Packed {
                block: NonZeroUsize::new(32).unwrap(),
                scales_per_word: NonZeroUsize::new(4).unwrap()
            })
        );
        let q8 = scheme(QuantValue::Q8S, 32, ScaleDtype::F32);
        assert_eq!(
            RowStore::packed(&q8, 96),
            Ok(RowStore::Packed {
                block: NonZeroUsize::new(32).unwrap(),
                scales_per_word: NonZeroUsize::MIN
            })
        );
        let nvfp4 = QuantScheme::new(QuantValue::E2M1, QuantStore::PackedU32(0)).with_levels([
            BlockScale::per_block([16], ScaleDtype::UE4M3),
            BlockScale::per_tensor(ScaleDtype::F32),
        ]);
        assert_eq!(
            RowStore::packed(&nvfp4, 2560),
            Ok(RowStore::Packed {
                block: NonZeroUsize::new(16).unwrap(),
                scales_per_word: NonZeroUsize::new(4).unwrap()
            })
        );
    }

    /// A row of part of a word of scales is no packed store: three blocks of 8-bit scales.
    #[test]
    fn a_row_of_a_part_word_of_scales_is_no_packed_store() {
        let mxfp8 = scheme(QuantValue::E4M3, 32, ScaleDtype::UE8M0);
        assert_eq!(RowStore::packed(&mxfp8, 96), Err(PACKED_STORE_UNSERVED));
    }

    /// A second level over less than the whole tensor is no packed store.
    #[test]
    fn a_second_level_short_of_the_tensor_is_no_packed_store() {
        assert_eq!(
            RowStore::packed(&QuantScheme::mxfp4_row_factored(), 2560),
            Err(PACKED_STORE_UNSERVED)
        );
    }

    /// A block across the rows is no packed store.
    #[test]
    fn a_block_across_the_rows_is_no_packed_store() {
        let across = QuantScheme::default()
            .with_value(QuantValue::E4M3)
            .with_levels([BlockScale::per_block([32, 32], ScaleDtype::UE8M0)])
            .with_store(QuantStore::PackedU32(0));
        assert_eq!(RowStore::packed(&across, 2560), Err(PACKED_STORE_UNSERVED));
    }

    /// A scheme of no level, or of a third, is no packed store.
    #[test]
    fn a_scheme_of_no_level_or_three_is_no_packed_store() {
        let none = QuantScheme::default()
            .with_value(QuantValue::E4M3)
            .with_levels([])
            .with_store(QuantStore::PackedU32(0));
        assert_eq!(RowStore::packed(&none, 2560), Err(PACKED_STORE_UNSERVED));
        let three = QuantScheme::new(QuantValue::E2M1, QuantStore::PackedU32(0)).with_levels([
            BlockScale::per_block([16], ScaleDtype::UE4M3),
            BlockScale::per_block([64], ScaleDtype::UE8M0),
            BlockScale::per_tensor(ScaleDtype::F32),
        ]);
        assert_eq!(RowStore::packed(&three, 2560), Err(PACKED_STORE_UNSERVED));
    }

    /// A scale a value is no packed store: a block of one value has no run to share a scale.
    #[test]
    fn a_scale_a_value_is_no_packed_store() {
        let per_value = scheme(QuantValue::E4M3, 1, ScaleDtype::UE8M0);
        assert_eq!(
            RowStore::packed(&per_value, 2560),
            Err(PACKED_STORE_UNSERVED)
        );
    }

    /// A packed store states its rows over the dimensions a packed lhs binds over, the row split
    /// into its blocks, and cuts a row between its blocks.
    #[test]
    fn a_packed_store_states_its_rows_as_a_packed_lhs_binds_them() {
        let packed = RowStore::Packed {
            block: NonZeroUsize::new(32).unwrap(),
            scales_per_word: NonZeroUsize::new(4).unwrap(),
        };
        assert_eq!(packed.rows_dimensions(3), vec![(MB, 1), (MI, 3)]);
        assert_eq!(packed.width_dimensions(256), vec![(KB, 8), (KI, 32)]);
        assert_eq!(packed.cut(), KB);
    }

    /// A plain store leaves its rows to the launch; an encoding one compiles them in.
    #[test]
    fn only_a_plain_store_leaves_its_rows_to_the_launch() {
        let packed = RowStore::Packed {
            block: NonZeroUsize::new(32).unwrap(),
            scales_per_word: NonZeroUsize::new(4).unwrap(),
        };
        assert_eq!(RowStore::Plain.dynamic_dimensions(), &[ROWS]);
        assert!(packed.dynamic_dimensions().is_empty());
        assert!(RowStore::Scaled.dynamic_dimensions().is_empty());
    }

    /// A packed store's owner runs are whole blocks and its cube runs whole words of scales.
    #[test]
    fn a_packed_store_runs_in_blocks_and_words_of_scales() {
        let packed = RowStore::Packed {
            block: NonZeroUsize::new(32).unwrap(),
            scales_per_word: NonZeroUsize::new(4).unwrap(),
        };
        assert_eq!(packed.owner_run_step(), 32);
        assert_eq!(packed.cube_run_step_of_row(2560), 128);
    }

    /// A plain store's runs, an owner's or a cube's, come in single elements.
    #[test]
    fn a_plain_store_runs_in_single_elements() {
        assert_eq!(RowStore::Plain.owner_run_step(), 1);
        assert_eq!(RowStore::Plain.cube_run_step_of_row(2560), 1);
    }

    /// A scaled store's cube run is its whole row, under the row's one scale, and its owners split
    /// the row anywhere.
    #[test]
    fn a_scaled_store_encodes_whole_rows() {
        assert_eq!(RowStore::Scaled.cube_run_step_of_row(256), 256);
        assert_eq!(RowStore::Scaled.owner_run_step(), 1);
    }

    /// A plain store runs on a device without plane instructions; an encoding one declines it.
    #[test]
    fn an_encoding_store_needs_plane_instructions() {
        let packed = RowStore::Packed {
            block: NonZeroUsize::new(32).unwrap(),
            scales_per_word: NonZeroUsize::new(4).unwrap(),
        };
        let no_planes = devices::wgpu_no_subgroups();
        assert_eq!(RowStore::Plain.runs_on(&no_planes), Ok(()));
        assert_eq!(packed.runs_on(&no_planes), Err(Decline::PlanesUnavailable));
        assert_eq!(
            RowStore::Scaled.runs_on(&no_planes),
            Err(Decline::PlanesUnavailable)
        );
        assert_eq!(packed.runs_on(&devices::m2_pro()), Ok(()));
    }

    /// A plain store bounds no cube's owners; an encoding one holds as many as the shared memory
    /// budget fits, and at least one.
    #[test]
    fn an_encoding_store_holds_the_owners_its_budget_fits() {
        let m2 = devices::m2_pro();
        let owner = |staged_elements: usize| OwnerMemory {
            staged_elements,
            element: ElemType::Float(FloatKind::F32),
            scratch_bytes: 4,
        };
        assert_eq!(RowStore::Plain.owners_staged(&m2, owner(1024)), usize::MAX);
        assert_eq!(
            RowStore::Scaled.owners_staged(&m2, owner(1023)),
            m2.shared_memory_budget() / 4096
        );
        assert_eq!(RowStore::Scaled.owners_staged(&m2, owner(1 << 30)), 1);
    }

    /// A packed store restates its rows' width as whole blocks and the place inside one, each at
    /// the stride the width's elements step by; a plain one leaves the rows as they lie.
    #[test]
    fn a_packed_store_restates_the_width_as_its_blocks() {
        let packed = RowStore::Packed {
            block: NonZeroUsize::new(32).unwrap(),
            scales_per_word: NonZeroUsize::new(4).unwrap(),
        };
        let rows = Metadata::new([3usize, 256], [256usize, 1]);
        let (restated, dimensions) = packed.restated(&rows, &[MI]);
        assert_eq!(restated, Metadata::new([3usize, 8, 32], [256usize, 32, 1]));
        assert_eq!(dimensions, vec![MI, KB, KI]);
        assert_eq!(
            RowStore::Plain.restated(&rows, &[MI]),
            (rows.clone(), vec![MI, WIDTH])
        );
    }

    /// A packed store refuses rows whose width is not whole blocks rather than dropping the
    /// partial block.
    #[test]
    #[should_panic(expected = "whole blocks")]
    fn a_packed_store_refuses_a_width_of_a_partial_block() {
        let packed = RowStore::Packed {
            block: NonZeroUsize::new(32).unwrap(),
            scales_per_word: NonZeroUsize::new(4).unwrap(),
        };
        packed.restated(&Metadata::new([3usize, 100], [100usize, 1]), &[MI]);
    }

    /// A packed store stages a cube's rows over the dimensions a window in tile order runs along,
    /// leaving out the one block of the product's rows, which a window in rows runs along one
    /// wide.
    #[test]
    fn a_packed_stage_leaves_out_the_block_of_the_rows() {
        let packed = RowStore::Packed {
            block: NonZeroUsize::new(16).unwrap(),
            scales_per_word: NonZeroUsize::new(4).unwrap(),
        };
        let cube_box = Space::new(&[(MB, 1), (MI, 3), (KB, 12), (KI, 16)]);
        assert_eq!(
            packed.cube_stage(&cube_box),
            CubeStage::Encoded {
                cube_box: Space::new(&[(MI, 3), (KB, 12), (KI, 16)])
            }
        );
    }

    /// A scaled store states its rows and its row span as a plain one does.
    #[test]
    fn a_scaled_store_states_its_rows_as_a_plain_one_does() {
        let scaled = RowStore::Scaled;
        assert_eq!(scaled.rows_dimensions(3), vec![(ROWS, 3)]);
        assert_eq!(scaled.width_dimensions(256), vec![(WIDTH, 256)]);
        assert_eq!(scaled.cut(), WIDTH);
    }

    /// A scaled store stages the cube's whole box, over the rows and the row span.
    #[test]
    fn a_scaled_store_stages_the_cube_box() {
        let cube_box = Space::new(&[(ROWS, 4), (WIDTH, 256)]);
        assert_eq!(
            RowStore::Scaled.cube_stage(&cube_box),
            CubeStage::Encoded { cube_box }
        );
    }

    fn scheme(value: QuantValue, block: u8, scale: ScaleDtype) -> QuantScheme {
        QuantScheme::default()
            .with_value(value)
            .with_levels([BlockScale::per_block([block], scale)])
            .with_store(QuantStore::PackedU32(0))
    }
}
