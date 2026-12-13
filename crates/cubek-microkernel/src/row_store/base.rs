use core::num::NonZeroUsize;
use cubecl::features::Plane;
use cubecl::ir::ElemType;
use cubecl::quant::scheme::{BlockExtent, BlockSize, QuantScheme};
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
pub const PACKED_STORE_UNSERVED: Decline = Decline::Unserved {
    why: "a packed store writes block scales along each row, whole words of them a row, under at \
          most one scale over the whole tensor",
};

/// What a routine declines a store that encodes its rows with on a device without plane
/// instructions: the encoding calibrates its scales across the lanes holding their values.
pub const ENCODED_STORE_NEEDS_PLANES: Decline = Decline::Unserved {
    why: "a store that encodes its rows calibrates their scales across a plane's lanes, and this \
          device has no plane instructions",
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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OwnerMemory {
    /// Elements of its row the owner stages.
    pub staged: usize,
    /// The element the stage holds.
    pub element: ElemType,
    /// Shared memory the owner holds of its own, past its stage.
    pub scratch_bytes: usize,
}

impl OwnerMemory {
    /// Bytes the owner holds: its stage and its own.
    pub fn bytes(&self) -> usize {
        self.staged * self.element.size() + self.scratch_bytes
    }
}

impl RowStore {
    /// The store a packed output under `scheme` takes for rows of `width` elements: block scales
    /// along the last dimension, whole words of them a row, under at most one scale over the whole
    /// tensor, which the store reads and never writes. A producer that writes its rows in one pass
    /// cannot take the largest magnitude of rows it has not computed yet, so that scale is the
    /// caller's, a calibrated one.
    ///
    /// # Errors
    ///
    /// [`PACKED_STORE_UNSERVED`].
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
        match store.holds_cube_run(width, width) {
            true => Ok(store),
            false => Err(PACKED_STORE_UNSERVED),
        }
    }

    /// The dimensions `rows` rows are stated over: [`ROWS`], or the one block of the product's rows
    /// and the rows inside it.
    pub fn rows_dimensions(&self, rows: usize) -> Vec<(Dimension, usize)> {
        match self {
            Self::Plain | Self::Scaled => vec![(ROWS, rows)],
            Self::Packed { .. } => vec![(MB, 1), (ROWS, rows)],
        }
    }

    /// The dimensions `extent` elements of a row are stated over: [`WIDTH`], or its blocks and the
    /// position inside one.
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
    pub fn cut(&self) -> Dimension {
        match self {
            Self::Plain | Self::Scaled => WIDTH,
            Self::Packed { .. } => KB,
        }
    }

    /// Whether a run of `elements` of a row is one an owner may write into a cube's stage: any,
    /// or whole blocks, which a packed stage states the row in.
    pub fn holds_owner_run(&self, elements: usize) -> bool {
        match self {
            Self::Plain | Self::Scaled => true,
            Self::Packed { block, .. } => elements.is_multiple_of(block.get()),
        }
    }

    /// Whether a run of `elements` of a row of `row` elements is one a cube may encode: any, whole
    /// words of block scales, since a word of scales is bound, read and written whole and no two
    /// cubes write one, or the whole row, whose one scale no two cubes write.
    pub fn holds_cube_run(&self, elements: usize, row: usize) -> bool {
        match self {
            Self::Plain => true,
            Self::Scaled => elements == row,
            Self::Packed {
                block,
                scales_per_word,
            } => elements.is_multiple_of(block.get() * scales_per_word.get()),
        }
    }

    /// Whether `hw` runs this store: every device a plain one, and one that encodes its rows
    /// where the device has plane instructions, which its encoding calibrates scales with, the
    /// lanes holding their values meeting through the plane.
    ///
    /// # Errors
    ///
    /// [`ENCODED_STORE_NEEDS_PLANES`].
    pub fn runs_on(&self, hw: &Hardware) -> Result<(), Decline> {
        let planes = hw.properties.features.plane.contains(Plane::Ops);
        match (self, planes) {
            (Self::Packed { .. } | Self::Scaled, false) => Err(ENCODED_STORE_NEEDS_PLANES),
            _ => Ok(()),
        }
    }

    /// The owners a cube holds at most on `hw` under this store, each holding `owner` in shared
    /// memory: as many as the device's budget holds, or no bound for a plain store, which stages
    /// nothing.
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
    pub fn cube_stage(&self, cube_box: &Space) -> CubeStage {
        match self {
            Self::Plain => CubeStage::Direct,
            Self::Packed { .. } => CubeStage::encoded(cube_box, &[MI, KB, KI]),
            Self::Scaled => CubeStage::encoded(cube_box, &[ROWS, WIDTH]),
        }
    }

    /// Bytes of shared memory a cube's stage of `elements` elements of `element` takes: none for
    /// a plain store.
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
}

/// The stage a cube's owners write their rows into before they reach the output: none, or one of
/// the cube's box, encoded into the packed output once every owner has written it. A comptime
/// decision of the kernel, read off the routine's [`RowStore`] and the cube's box.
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
    use cubecl::quant::scheme::{BlockScale, QuantStore, QuantValue, ScaleDtype};
    use cubecl::tile::Levels;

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
    /// fits, under one scale over the whole tensor or none; a second level over less than the
    /// tensor, a block across the rows, or a row of a part-word of scales is not.
    #[test]
    fn a_packed_store_is_block_scales_along_the_row_in_whole_words() {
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
        // Three blocks of 8-bit scales are part of a word.
        assert_eq!(RowStore::packed(&mxfp8, 96), Err(PACKED_STORE_UNSERVED));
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
        assert_eq!(
            RowStore::packed(&QuantScheme::mxfp4_row_factored(), 2560),
            Err(PACKED_STORE_UNSERVED)
        );
        let across = QuantScheme::default()
            .with_value(QuantValue::E4M3)
            .with_levels([BlockScale::per_block([32, 32], ScaleDtype::UE8M0)])
            .with_store(QuantStore::PackedU32(0));
        assert_eq!(RowStore::packed(&across, 2560), Err(PACKED_STORE_UNSERVED));
    }

    /// A packed store states its rows over the dimensions a packed lhs binds over, the row split
    /// into its blocks, and compiles its rows in; a plain one states them as they are and leaves
    /// them to the launch.
    #[test]
    fn a_store_states_the_rows_it_writes() {
        let packed = RowStore::Packed {
            block: NonZeroUsize::new(32).unwrap(),
            scales_per_word: NonZeroUsize::new(4).unwrap(),
        };
        assert_eq!(packed.rows_dimensions(3), vec![(MB, 1), (MI, 3)]);
        assert_eq!(packed.width_dimensions(256), vec![(KB, 8), (KI, 32)]);
        assert_eq!(packed.cut(), KB);
        assert!(packed.dynamic_dimensions().is_empty());
        assert!(packed.holds_cube_run(128, 2560) && !packed.holds_cube_run(96, 2560));
        assert!(packed.holds_owner_run(96) && !packed.holds_owner_run(48));
        assert_eq!(RowStore::Plain.width_dimensions(256), vec![(K, 256)]);
        assert_eq!(RowStore::Plain.dynamic_dimensions(), &[ROWS]);
        assert!(RowStore::Plain.holds_cube_run(3, 9) && RowStore::Plain.holds_owner_run(3));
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

    /// A scaled store states its rows as a plain one does but compiles them in, holds any owner
    /// run, and a cube run only as the whole row, under the row's one scale.
    #[test]
    fn a_scaled_store_encodes_whole_rows_over_the_plain_space() {
        let scaled = RowStore::Scaled;
        assert_eq!(scaled.rows_dimensions(3), vec![(ROWS, 3)]);
        assert_eq!(scaled.width_dimensions(256), vec![(WIDTH, 256)]);
        assert_eq!(scaled.cut(), WIDTH);
        assert!(scaled.dynamic_dimensions().is_empty());
        assert!(scaled.holds_owner_run(3));
        assert!(scaled.holds_cube_run(256, 256) && !scaled.holds_cube_run(128, 256));
        let cube_box = Space::new(&[(ROWS, 4), (WIDTH, 256)]);
        assert_eq!(
            scaled.cube_stage(&cube_box),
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
