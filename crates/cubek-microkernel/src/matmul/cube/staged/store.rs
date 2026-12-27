use crate::matmul::cube::{MatmulCubeSpace, MatmulCubeWrite, MatmulPlaneLayout};
use crate::matmul::{MatmulBuffers, MatmulDestination, MatmulOperand, MatmulStage, MatmulWorkItem};
use core::num::NonZeroUsize;
use cubecl::tile::launch::{CopyEngine, Decline, VectorRequirement};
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
    /// The planes drain the box into shared memory, laid dense, and the TMA engine stores it in
    /// one bulk copy, which the descriptor clips at the output's edge: every row of the box leaves
    /// whole, where a fragment's cells leave a few bytes a row each. A destination taking the box
    /// whole reads it out of shared memory itself instead.
    Tma,
}

/// Why a cube's box cannot drain whole into shared memory, whoever takes it out of there: the
/// TMA engine, or a destination reading the box itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CubeStagedBoxDecline {
    /// The cubes do not each write their box once: they take turns at it, or merge their parts
    /// in it, and those meetings read the output back.
    Shared(MatmulCubeWrite),
    /// The planes split `K` and merge their partials in shared memory, which the cube then copies
    /// out itself.
    SplitAlongK,
    /// The product is a packed one's whose scales cut the output's rows or columns into several
    /// blocks, so its box is stated in more dimensions than a box is laid in.
    BlockSplit,
    /// The planes along the columns are not a whole number of the roles the box holds, so a plane
    /// would hold two roles, whose fragments no plane's grid lays.
    RolesInOnePlane,
}

impl CubeStagedBoxDecline {
    /// Why the boxes `cube_space` cannot drain whole into shared memory, its cubes reaching the
    /// output as `write`, its planes laid as `planes` and split `planes_along_k` ways along `K`;
    /// `None` where they can.
    ///
    /// # Guarantees
    ///
    /// `None` exactly where every cube writes its box once, the planes do not split `K`, the box
    /// is not block-split, and `planes.along_n` is a multiple of the roles the box holds
    /// ([`MatmulCubeSpace::roles`]).
    pub fn new(
        cube_space: &MatmulCubeSpace,
        write: MatmulCubeWrite,
        planes: MatmulPlaneLayout,
        planes_along_k: NonZeroUsize,
    ) -> Option<Self> {
        let block_split = [MB, NB]
            .into_iter()
            .any(|blocks| cube_space.space.contains(blocks) && cube_space.space.extent(blocks) > 1);
        write
            .shares_box()
            .then_some(Self::Shared(write))
            .or_else(|| Self::of_split(planes_along_k))
            .or_else(|| block_split.then_some(Self::BlockSplit))
            .or_else(|| Self::of_planes(planes, cube_space.roles()))
    }

    /// Why planes laid as `planes` cannot each hold one role of a box holding `roles` roles:
    /// [`RolesInOnePlane`](Self::RolesInOnePlane) where `planes.along_n` is not a multiple of
    /// them, which [`MatmulPlaneLayout::counts_in`] cuts the roles by; `None` where it is. A
    /// routine asks it before it places its cubes, which counts the planes in the roles.
    pub fn of_planes(planes: MatmulPlaneLayout, roles: usize) -> Option<Self> {
        (!planes.along_n.get().is_multiple_of(roles)).then_some(Self::RolesInOnePlane)
    }
}

impl CubeStagedBoxDecline {
    /// [`SplitAlongK`](Self::SplitAlongK) where `planes_along_k` planes split `K`, more than one:
    /// the one place that decline is decided, which resolving a cube whose box the TMA engine
    /// stores asks too.
    pub(crate) fn of_split(planes_along_k: NonZeroUsize) -> Option<Self> {
        (planes_along_k.get() > 1).then_some(Self::SplitAlongK)
    }
}

/// Why the TMA engine cannot store a cube microkernel's box.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CubeStagedTmaStoreDecline {
    /// The box cannot drain whole into the shared memory the engine stores it from.
    Box(CubeStagedBoxDecline),
    /// The device offers no bulk tensor copy ([`Hardware::bulk_tensor_copy`]).
    NoBulkTensorCopy,
    /// The output is a sink a caller binds, which has no address for a descriptor to encode.
    Sink,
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
    /// in the box `cube_space`, its cubes reaching the output as `write`, its planes laid as
    /// `planes` and split `planes_along_k` ways along `K`, by the TMA engine; `None` where it can.
    /// Whether the box drains whole is asked first ([`CubeStagedBoxDecline`]), then whether a
    /// descriptor stores it.
    pub fn new(
        hw: &Hardware,
        item: &MatmulWorkItem,
        buffers: &MatmulBuffers,
        cube_space: &MatmulCubeSpace,
        write: MatmulCubeWrite,
        planes: MatmulPlaneLayout,
        planes_along_k: NonZeroUsize,
    ) -> Option<Self> {
        let out = MatmulOperand::Out;
        let bits = item.elements.get(out).size_bits().max(1);
        if let Some(decline) = CubeStagedBoxDecline::new(cube_space, write, planes, planes_along_k)
        {
            return Some(Self::Box(decline));
        }
        if !hw.bulk_tensor_copy() {
            return Some(Self::NoBulkTensorCopy);
        }
        if item.destination == MatmulDestination::Sink {
            return Some(Self::Sink);
        }
        if cube_space.batched {
            return Some(Self::Batched);
        }
        if buffers.alignments.get(out).is_stored_piece()
            || !buffers
                .alignments
                .get(out)
                .admits((TMA_ALIGNMENT_BYTES * 8 / bits).max(1))
        {
            return Some(Self::Misaligned);
        }
        if !buffers
            .start_bytes
            .get(out)
            .is_multiple_of(TMA_ALIGNMENT_BYTES as u64)
        {
            return Some(Self::UnalignedStart);
        }
        CopyEngine::Tma
            .moves(
                &cube_space
                    .space
                    .subspace(&cube_space.dimensions_kind.output_dimensions()),
            )
            .is_err()
            .then_some(Self::BoxPastDescriptor)
    }
}

impl CubeStagedStore {
    /// Bytes of shared memory the box it stores through takes, `elem_bytes` a cell, aligned as a
    /// bulk copy's box is: none where the fragments store. The box holds a cell for every point of
    /// the stage's output ([`MatmulStage::output_cells`]), every role it holds among them.
    pub fn box_bytes(self, stage: &MatmulStage, elem_bytes: usize) -> usize {
        match self {
            Self::Fragments => 0,
            Self::Tma => stage.output_cells() * elem_bytes + CopyEngine::TMA_STAGE_ALIGNMENT,
        }
    }

    /// What it asks of the output's width: a descriptor moves whole elements, so a box the TMA
    /// engine stores binds the output one element wide.
    pub fn vector_requirements(self) -> impl Iterator<Item = VectorRequirement<MatmulOperand>> {
        let stored = (self == Self::Tma).then_some(MatmulOperand::Out);
        stored
            .into_iter()
            .map(|operand| VectorRequirement::Elementwise { operand })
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
                "the packed inputs' scales cut the output's rows or columns into blocks, and a box is laid over its rows and columns"
            }
            CubeStagedBoxDecline::RolesInOnePlane => {
                "the planes along the columns are not a whole number of the weight's roles, so a plane would hold two roles"
            }
        };
        Decline::Unserved { why }
    }
}

impl From<CubeStagedTmaStoreDecline> for Decline {
    fn from(decline: CubeStagedTmaStoreDecline) -> Self {
        let why = match decline {
            CubeStagedTmaStoreDecline::Box(decline) => return decline.into(),
            CubeStagedTmaStoreDecline::NoBulkTensorCopy => {
                "this device offers no bulk tensor copy for the TMA engine to store the box with"
            }
            CubeStagedTmaStoreDecline::Sink => {
                "the output is a sink, which has no address for a descriptor to encode"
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matmul::{
        MatmulDimensions, MatmulDimensionsKind, MatmulLayout, MatmulOperands, MatmulReading,
        MatmulRows,
    };
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::Space;
    use cubecl::tile::layout::ElemAlignment;
    use cubek_std::matmul_dimensions::{K, M, N, S};
    use cubek_std::microkernel::OperandSource;

    /// A cube's box over `M`, the roles `S` where `roles` holds two, and `N`.
    fn cube_space(roles: usize) -> MatmulCubeSpace {
        let roles = match roles {
            1 => vec![],
            roles => vec![(S, roles)],
        };
        let space = Space::new(&[vec![(M, 128)], roles, vec![(N, 64), (K, 256)]].concat());
        MatmulCubeSpace {
            leaf: Space::new(&[(M, 16), (N, 8), (K, 16)]),
            space,
            dimensions_kind: MatmulDimensionsKind::Plain,
            overhangs_output: false,
            batched: false,
        }
    }

    /// Two planes along `M` by one along `N` over a box of two roles would put both roles in one
    /// plane: refused as an Unsupported naming it. Two along `N` give each plane its role.
    #[test]
    fn a_box_cutting_both_roles_into_one_plane_is_unsupported() {
        let write = MatmulCubeWrite::Replace;
        let decline = |along_n| {
            CubeStagedBoxDecline::new(
                &cube_space(2),
                write,
                MatmulPlaneLayout::new(2, along_n),
                NonZeroUsize::MIN,
            )
        };

        assert_eq!(decline(1), Some(CubeStagedBoxDecline::RolesInOnePlane));
        assert_eq!(decline(2), None);
        assert!(!Decline::from(CubeStagedBoxDecline::RolesInOnePlane).is_broken());
    }

    /// Whatever drains whole, a sink taking the product line by line is still refused by the TMA
    /// engine's store.
    #[test]
    fn a_tma_store_still_refuses_a_per_line_sink() {
        let hw = cubek_std::devices::h100();
        let f16 = ElemType::Float(FloatKind::F16);
        let item = MatmulWorkItem {
            elements: MatmulOperands::all(f16),
            sum: f16,
            layouts: MatmulOperands::all(MatmulLayout::Row),
            blocks: None,
            rows: MatmulRows::Tiled,
            destination: MatmulDestination::Sink,
            dimensions: MatmulDimensions::MNK,
            reading: MatmulReading::AsStored,
            sources: MatmulOperands::all(OperandSource::Direct),
        };
        let buffers = MatmulBuffers {
            alignments: MatmulOperands::all(ElemAlignment::dense_rows(64)),
            start_bytes: MatmulOperands::all(0),
            stored_tiles: MatmulOperands::all(None),
        };
        let decline = CubeStagedTmaStoreDecline::new(
            &hw,
            &item,
            &buffers,
            &cube_space(1),
            MatmulCubeWrite::Replace,
            MatmulPlaneLayout::new(2, 2),
            NonZeroUsize::MIN,
        );

        assert_eq!(decline, Some(CubeStagedTmaStoreDecline::Sink));
    }

    #[test]
    fn tma_store_declines_packed_decoded_sink() {
        use crate::matmul::MatmulBlocks;
        use cubek_std::layout::stored::{Operand, Packing};
        use cubek_std::layout::tile_order;

        let hw = cubek_std::devices::h100();
        let f16 = ElemType::Float(FloatKind::F16);
        let f32 = ElemType::Float(FloatKind::F32);
        let nvfp4 = Packing {
            operand: Operand::packed(K, 8, K, cubek_std::NVFP4_BLOCK, 4),
            scheme: tile_order::nvfp4_scheme(),
        };
        let item = MatmulWorkItem {
            elements: MatmulOperands {
                lhs: f16,
                rhs: f32,
                out: f16,
            },
            sum: f32,
            layouts: MatmulOperands::all(MatmulLayout::Row),
            blocks: Some(MatmulBlocks {
                packings: MatmulOperands {
                    lhs: None,
                    rhs: Some(nvfp4),
                    out: None,
                },
                scale_shifted: MatmulOperands::all(false),
                m: 128,
                n: 64,
                k: 256,
            }),
            rows: MatmulRows::Tiled,
            destination: MatmulDestination::Sink,
            dimensions: MatmulDimensions::INSIDE_BLOCKS,
            reading: MatmulReading::AsStored,
            sources: MatmulOperands::all(OperandSource::Direct),
        };
        let buffers = MatmulBuffers {
            alignments: MatmulOperands::all(ElemAlignment::dense_rows(64)),
            start_bytes: MatmulOperands::all(0),
            stored_tiles: MatmulOperands::all(None),
        };
        let decline = CubeStagedTmaStoreDecline::new(
            &hw,
            &item.decoded(),
            &buffers,
            &cube_space(1),
            MatmulCubeWrite::Replace,
            MatmulPlaneLayout::new(2, 2),
            NonZeroUsize::MIN,
        );

        assert_eq!(decline, Some(CubeStagedTmaStoreDecline::Sink));
    }
}
