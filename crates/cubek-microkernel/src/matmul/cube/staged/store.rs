use crate::matmul::cube::{MatmulCubeSpace, MatmulCubeWrite};
use crate::matmul::{
    MatmulBuffers, MatmulDestination, MatmulOperand, MatmulSink, MatmulStage, MatmulWorkItem,
};
use core::num::NonZeroUsize;
use cubecl::tile::launch::{CopyEngine, Decline, VectorRequirement, Vectorization};
use cubek_std::matmul_dimensions::{MB, NB};
use cubek_std::{Hardware, TMA_ALIGNMENT_BYTES};

/// Who moves a cube microkernel's box of the output into global memory once its walk ends. The
/// routine's structure, never a setting: each routine stores one way and refuses a problem it
/// cannot store so.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CubeStagedStore {
    /// Each plane's fragments store their own cells, through a scratch where they cannot land
    /// them on their own.
    Fragments,
    /// The planes drain the box into shared memory, laid dense, and the cube hands it whole to
    /// its destination. A buffer's is stored by the TMA engine in one bulk copy, which the
    /// descriptor clips at the output's edge: every row of the box leaves whole, where a
    /// fragment's cells leave a few bytes a row each. A sink takes the box whole
    /// ([`MatmulSink::WholeBoxes`]) and moves it out itself.
    Tma,
}

/// Why a cube microkernel cannot hand its box whole to its destination, out of shared memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CubeStagedBoxDecline {
    /// The cubes do not each write their box once: they take turns at it, or merge their parts
    /// in it, and those meetings read the output back.
    Shared(MatmulCubeWrite),
    /// The planes split `K` and merge their partials in shared memory, which the cube then copies
    /// out itself.
    SplitAlongK,
    /// The product is a packed one's whose scales cut the output's rows or columns into several
    /// blocks, so its box is stated in more than the two dimensions a box is laid in.
    BlockSplit,
    /// The box's columns are not whole groups of the sink's `column_group`
    /// ([`MatmulSink::WholeBoxes`]).
    GroupCut,
}

impl CubeStagedBoxDecline {
    /// Why the boxes of `item`'s product, in the box `cube_space`, its cubes reaching the output
    /// as `write` and its planes split `planes_along_k` ways along `K`, cannot be handed whole to
    /// the item's destination; `None` where they can.
    pub fn new(
        item: &MatmulWorkItem,
        cube_space: &MatmulCubeSpace,
        write: MatmulCubeWrite,
        planes_along_k: NonZeroUsize,
    ) -> Option<Self> {
        let block_split = [MB, NB]
            .into_iter()
            .any(|blocks| cube_space.space.contains(blocks) && cube_space.space.extent(blocks) > 1);
        let columns = cube_space.space.extent(item.dimensions.n);
        if write.shares_box() {
            Some(Self::Shared(write))
        } else if planes_along_k.get() > 1 {
            Some(Self::SplitAlongK)
        } else if block_split {
            Some(Self::BlockSplit)
        } else if let MatmulDestination::Sink(MatmulSink::WholeBoxes { column_group }) =
            item.destination
            && !columns.is_multiple_of(column_group.max(1))
        {
            Some(Self::GroupCut)
        } else {
            None
        }
    }
}

/// Why the TMA engine cannot store a cube microkernel's box into a buffer: what a descriptor
/// cannot address.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CubeStagedTmaStoreDecline {
    /// The device offers no bulk tensor copy ([`Hardware::bulk_tensor_copy`]).
    NoBulkTensorCopy,
    /// A descriptor addresses one matrix, and the problem holds several.
    Batched,
    /// The output's rows are not whole 16-byte lines, which a descriptor's strides must be.
    Misaligned,
    /// The output's view starts at an address a descriptor cannot encode.
    UnalignedStart,
    /// The box's edge is past what one descriptor's box holds.
    BoxPastDescriptor,
}

impl CubeStagedTmaStoreDecline {
    /// Why `hw` cannot store the boxes of `item`'s product, over buffers as `buffers` states them,
    /// in the box `cube_space`, by the TMA engine; `None` where it can. Asked only of a product
    /// landing in a buffer: a sink has no address for a descriptor to encode, and takes the box
    /// whole instead.
    pub fn new(
        hw: &Hardware,
        item: &MatmulWorkItem,
        buffers: &MatmulBuffers,
        cube_space: &MatmulCubeSpace,
    ) -> Option<Self> {
        let out = MatmulOperand::Out;
        let bits = item.elements.get(out).size_bits().max(1);
        if !hw.bulk_tensor_copy() {
            Some(Self::NoBulkTensorCopy)
        } else if cube_space.batched {
            Some(Self::Batched)
        } else if buffers.alignments.get(out).is_stored_piece()
            || !buffers
                .alignments
                .get(out)
                .admits((TMA_ALIGNMENT_BYTES * 8 / bits).max(1))
        {
            Some(Self::Misaligned)
        } else if !buffers
            .start_bytes
            .get(out)
            .is_multiple_of(TMA_ALIGNMENT_BYTES as u64)
        {
            Some(Self::UnalignedStart)
        } else if CopyEngine::Tma
            .moves(
                &cube_space
                    .space
                    .subspace(&cube_space.dimensions_kind.output_dimensions()),
            )
            .is_err()
        {
            Some(Self::BoxPastDescriptor)
        } else {
            None
        }
    }
}

impl CubeStagedStore {
    /// Bytes of shared memory the box it stores through takes, `elem_bytes` a cell, aligned as a
    /// bulk copy's box is: none where the fragments store.
    pub fn box_bytes(self, stage: &MatmulStage, elem_bytes: usize) -> usize {
        match self {
            Self::Fragments => 0,
            Self::Tma => {
                let dimensions = stage.dimensions();
                stage.extent(dimensions.m) * stage.extent(dimensions.n) * elem_bytes
                    + CopyEngine::TMA_STAGE_ALIGNMENT
            }
        }
    }

    /// What it asks of the output's width, landing in `destination`: a descriptor moves whole
    /// elements, so a box the TMA engine stores into a buffer binds the output one element wide;
    /// a sink reading whole boxes reads half a group of columns as whole lines, the run of a pair
    /// it reads together; the fragments, and a sink reading lines, ask nothing.
    pub fn vectorize(
        self,
        destination: MatmulDestination,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        let operand = MatmulOperand::Out;
        match (self, destination) {
            (Self::Fragments, _) | (Self::Tma, MatmulDestination::Sink(MatmulSink::Lines)) => {}
            (Self::Tma, MatmulDestination::Buffer) => {
                vectorization.require(VectorRequirement::Elementwise { operand })
            }
            (Self::Tma, MatmulDestination::Sink(MatmulSink::WholeBoxes { column_group })) => {
                vectorization.require(VectorRequirement::Access {
                    operand,
                    elements: (column_group / 2).max(1),
                })
            }
        }
    }
}

impl From<CubeStagedBoxDecline> for Decline {
    fn from(decline: CubeStagedBoxDecline) -> Self {
        let why = match decline {
            CubeStagedBoxDecline::Shared(_) => {
                "the cubes share their boxes, and their meetings read the output back"
            }
            CubeStagedBoxDecline::SplitAlongK => {
                "the planes split K and merge in shared memory, which the cube copies out itself"
            }
            CubeStagedBoxDecline::BlockSplit => {
                "the packed inputs' scales cut the output's rows or columns into blocks, and a descriptor's box is its rows and columns"
            }
            CubeStagedBoxDecline::GroupCut => {
                "the box's columns are not whole groups of the columns the sink reads together"
            }
        };
        Decline::Unserved { why }
    }
}

impl From<CubeStagedTmaStoreDecline> for Decline {
    fn from(decline: CubeStagedTmaStoreDecline) -> Self {
        let why = match decline {
            CubeStagedTmaStoreDecline::NoBulkTensorCopy => {
                "this device offers no bulk tensor copy for the TMA engine to store the box with"
            }
            CubeStagedTmaStoreDecline::Batched => {
                "a descriptor addresses one matrix, and the problem holds several"
            }
            CubeStagedTmaStoreDecline::Misaligned => {
                "the output's rows are not whole 16-byte lines"
            }
            CubeStagedTmaStoreDecline::UnalignedStart => {
                "the output's view starts at an address a descriptor cannot encode"
            }
            CubeStagedTmaStoreDecline::BoxPastDescriptor => {
                "the box's edge is past what one descriptor's box holds"
            }
        };
        Decline::Unserved { why }
    }
}
