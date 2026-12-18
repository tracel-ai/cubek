//! Shared pure contraction extraction and work-item helpers for scope launch preparers.

use cubecl::ir::ElemType;
use cubecl::quant::scheme::QuantStore;
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::space::{ComputeScope, CubeOrder};
use cubecl::tile::{Dimension, Levels, Partitioning, Semiring, Space};
use cubek_microkernel::matmul::cube::MatmulCubeSpace;
use cubek_microkernel::matmul::{
    MatmulBlocks, MatmulBuffers, MatmulDestination, MatmulDimensions, MatmulDimensionsKind,
    MatmulLayout, MatmulOperand, MatmulOperands, MatmulReading, MatmulRows, MatmulWorkItem,
};
use cubek_std::Hardware;
use cubek_std::layout::stored::{Operand, Packing};
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_std::microkernel::OperandSource;
use cubek_std::operand::{OperandBindingSpec, OperandSpec};

use crate::planning::StagePlan;
use crate::prepare::extract::StageExtractor;
use crate::problem::ElementaryProblem;

/// Maximum reduction loop unroll count accepted by composition preparers.
pub const MAX_REDUCTION_UNROLL_COUNT: u8 = 16;

const UNSUPPORTED_CONTRACTION_SHAPE: &str = "contraction launch preparer requires a single SumProd contraction with two inputs and one output";
const MISSING_OPERAND_SPEC: &str = "stage problem omits operand metadata referenced by its node";
const MISSING_OPERAND_BINDING: &str = "stage plan omits operand binding metadata";

/// Extracted operand metadata and canonical dimensions of a single `SumProd` contraction stage.
pub struct ContractionSpecs<'a> {
    /// Left-hand input operand specification.
    pub lhs: &'a OperandSpec,
    /// Right-hand input operand specification.
    pub rhs: &'a OperandSpec,
    /// Left-hand input binding specification.
    pub lhs_binding: &'a OperandBindingSpec,
    /// Right-hand input binding specification.
    pub rhs_binding: &'a OperandBindingSpec,
    /// Output binding specification.
    pub out_binding: &'a OperandBindingSpec,
    /// Output row dimension in the stage space.
    pub m_dim: Dimension,
    /// Output column dimension in the stage space.
    pub n_dim: Dimension,
    /// Contracted reduction dimension in the stage space.
    pub k_dim: Dimension,
    /// Leading batch dimensions shared across operands.
    pub batch_dims: Vec<Dimension>,
    /// Accumulation element type.
    pub accum_elem: ElemType,
}

impl<'a> ContractionSpecs<'a> {
    /// Extracts the single binary `SumProd` contraction from `stage`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if `stage` does not contain a single two-input, one-output,
    /// rank-2+ `SumProd` contraction with one contracted dimension.
    pub fn extract(stage: &'a StagePlan) -> Result<Self, Decline> {
        let extractor = StageExtractor::new(stage);
        let node = extractor.single_node(UNSUPPORTED_CONTRACTION_SHAPE)?;
        let ElementaryProblem::Contract {
            semiring: Semiring::SumProd,
            dims,
            accum_elem,
        } = &node.problem
        else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_CONTRACTION_SHAPE,
            });
        };
        let ([lhs_id, rhs_id], [out_id], [k_dim]) = (
            node.inputs.as_slice(),
            node.outputs.as_slice(),
            dims.as_slice(),
        ) else {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_CONTRACTION_SHAPE,
            });
        };
        let lhs = extractor.operand(*lhs_id, MISSING_OPERAND_SPEC)?;
        let rhs = extractor.operand(*rhs_id, MISSING_OPERAND_SPEC)?;
        let out = extractor.operand(*out_id, MISSING_OPERAND_SPEC)?;
        let lhs_binding = extractor.binding(*lhs_id).ok_or(Decline::Unserved {
            why: MISSING_OPERAND_BINDING,
        })?;
        let rhs_binding = extractor.binding(*rhs_id).ok_or(Decline::Unserved {
            why: MISSING_OPERAND_BINDING,
        })?;
        let out_binding = extractor.binding(*out_id).ok_or(Decline::Unserved {
            why: MISSING_OPERAND_BINDING,
        })?;
        if out.dims.len() < 2 {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_CONTRACTION_SHAPE,
            });
        }
        let m_dim = out.dims[out.dims.len() - 2];
        let n_dim = out.dims[out.dims.len() - 1];
        let batch_dims = out.dims[..out.dims.len() - 2].to_vec();
        if !lhs.dims.contains(k_dim)
            || !lhs.dims.contains(&m_dim)
            || !rhs.dims.contains(k_dim)
            || !rhs.dims.contains(&n_dim)
        {
            return Err(Decline::Unserved {
                why: UNSUPPORTED_CONTRACTION_SHAPE,
            });
        }
        Ok(Self {
            lhs,
            rhs,
            lhs_binding,
            rhs_binding,
            out_binding,
            m_dim,
            n_dim,
            k_dim: *k_dim,
            batch_dims,
            accum_elem: *accum_elem,
        })
    }

    /// Builds optional packed block descriptions for both contraction inputs.
    pub fn build_packings(&self, hw: &Hardware) -> MatmulOperands<Option<Packing>> {
        MatmulOperands {
            lhs: build_one_packing(hw, self.lhs_binding, [M, K], M),
            rhs: build_one_packing(hw, self.rhs_binding, [K, N], N),
            out: None,
        }
    }

    /// Returns whether an operand binding carries quantized scaling levels or non-native packed
    /// storage.
    pub fn is_packed(binding: &OperandBindingSpec) -> bool {
        binding.scheme.levels().count() > 0 || !matches!(binding.scheme.store, QuantStore::Native)
    }

    /// Builds a [`MatmulWorkItem`] from extracted contraction metadata and row-handling mode.
    pub fn build_work_item(
        &self,
        packings: MatmulOperands<Option<Packing>>,
        m_len: usize,
        n_len: usize,
        k_len: usize,
        rows: MatmulRows,
        is_sink: bool,
    ) -> MatmulWorkItem {
        let lhs_layout = match self.lhs.dims.last().copied() == Some(self.k_dim) {
            true => MatmulLayout::Row,
            false => MatmulLayout::Col,
        };
        let rhs_layout = match self.rhs.dims.last().copied() == Some(self.n_dim) {
            true => MatmulLayout::Row,
            false => MatmulLayout::Col,
        };
        let blocks = (packings.lhs.is_some() || packings.rhs.is_some()).then_some(MatmulBlocks {
            packings,
            m: m_len,
            n: n_len,
            k: k_len,
        });
        let destination = match is_sink {
            true => MatmulDestination::Sink,
            false => MatmulDestination::Buffer,
        };
        MatmulWorkItem {
            elements: MatmulOperands {
                lhs: self.lhs_binding.storage_elem,
                rhs: self.rhs_binding.storage_elem,
                out: self.out_binding.storage_elem,
            },
            sum: self.accum_elem,
            layouts: MatmulOperands {
                lhs: lhs_layout,
                rhs: rhs_layout,
                out: MatmulLayout::Row,
            },
            blocks,
            rows,
            destination,
            dimensions: MatmulDimensions::MNK,
            reading: MatmulReading::AsStored,
            sources: MatmulOperands::all(OperandSource::Direct),
        }
    }

    /// Builds the canonical `[batches.., M, N, K]` work space (preserving block-split spaces as-is).
    pub fn build_work_space(
        &self,
        m_len: usize,
        n_len: usize,
        k_len: usize,
        item: &MatmulWorkItem,
        original: &Space,
    ) -> Space {
        if item.blocks.is_some() {
            return original.clone();
        }
        let mut extents = Vec::with_capacity(self.batch_dims.len() + 3);
        for &dim in &self.batch_dims {
            extents.push((dim, original.extent(dim)));
        }
        extents.push((M, m_len));
        extents.push((N, n_len));
        extents.push((K, k_len));
        let dynamic: Vec<Dimension> = [(self.m_dim, M), (self.n_dim, N), (self.k_dim, K)]
            .into_iter()
            .chain(self.batch_dims.iter().copied().map(|dim| (dim, dim)))
            .filter_map(|(orig_dim, mapped_dim)| {
                original.is_dynamic(orig_dim).then_some(mapped_dim)
            })
            .collect();
        Space::new(&extents).with_dynamic(&dynamic)
    }

    /// Builds [`MatmulCubeSpace`] from a cube-level tiling and work space.
    pub fn build_cube_space(
        space: &Space,
        tiling: Levels,
        cube_order: CubeOrder,
        item: &MatmulWorkItem,
        batched: bool,
        shared_cubes: Option<usize>,
    ) -> MatmulCubeSpace {
        let builder = tiling.cubes(&[item.dimensions.m, item.dimensions.n]);
        let levels = match shared_cubes {
            Some(cubes) => builder.shared_by(cubes).build(),
            None => builder.ordered(cube_order).build(),
        };
        let partitioning = Partitioning::new(space.clone(), levels);
        let cube = partitioning.box_of(ComputeScope::Cube);
        let leaf = partitioning.leaf();
        let dimensions_kind = MatmulDimensionsKind::from_space(space);
        let overhangs_output =
            partitioning.overhangs(item.dimensions.m) || partitioning.overhangs(item.dimensions.n);
        MatmulCubeSpace {
            space: cube,
            leaf,
            dimensions_kind,
            overhangs_output,
            batched,
        }
    }

    /// Builds [`MatmulBuffers`] alignment and start-offset metadata from the operand bindings.
    pub fn build_buffers(&self) -> MatmulBuffers {
        let align_of = |spec: &OperandBindingSpec| {
            let align_bytes = binding_alignment_bytes(spec);
            ElemAlignment::at_start(align_bytes, spec.storage_elem.size().max(1))
        };
        MatmulBuffers {
            alignments: MatmulOperands {
                lhs: align_of(self.lhs_binding),
                rhs: align_of(self.rhs_binding),
                out: align_of(self.out_binding),
            },
            start_bytes: MatmulOperands {
                lhs: self.lhs_binding.placement.start_bytes,
                rhs: self.rhs_binding.placement.start_bytes,
                out: self.out_binding.placement.start_bytes,
            },
            stored_tiles: MatmulOperands::all(None),
        }
    }

    /// Computes the total output element count across batches, `m_len`, and `n_len`.
    pub fn output_element_count(&self, space: &Space, m_len: usize, n_len: usize) -> usize {
        self.batch_dims
            .iter()
            .fold(m_len.saturating_mul(n_len), |acc, &dim| {
                acc.saturating_mul(space.extent(dim))
            })
    }

    /// Computes the output vector width permitted by `hw`, `out_binding`, `n_len`, and `leaf_n`.
    pub fn compute_output_width(
        hw: &Hardware,
        out_elem: ElemType,
        out_binding: Option<&OperandBindingSpec>,
        leaf_n: usize,
        n_len: usize,
    ) -> usize {
        let mut vec = Vectorization::new();
        let operand = MatmulOperand::Out;
        vec.require(VectorRequirement::Access {
            operand,
            elements: n_len.max(1),
        });
        vec.require(VectorRequirement::Access {
            operand,
            elements: leaf_n.max(1),
        });
        if let Some(binding) = out_binding {
            let align_bytes = binding_alignment_bytes(binding);
            vec.require(VectorRequirement::Aligned {
                operand,
                alignment: ElemAlignment::at_start(align_bytes, out_elem.size().max(1)),
            });
        }
        vec.width(operand, |_| hw.vector_ceiling(out_elem)).max(1)
    }
}

fn binding_alignment_bytes(binding: &OperandBindingSpec) -> u64 {
    match binding.alignment_bytes > 0 {
        true => u64::from(binding.alignment_bytes),
        false => binding.placement.start_bytes,
    }
}

fn apply_tile_order(
    hw: &Hardware,
    operand: Operand,
    order: cubek_std::layout::tile_order::TileOrder,
    across: Dimension,
) -> Option<Operand> {
    let read = hw.load_values(ElemType::UInt(cubecl::ir::UIntKind::U32));
    operand.in_tile_order(order, across, read)
}

fn build_one_packing(
    hw: &Hardware,
    binding: &OperandBindingSpec,
    dims: [Dimension; 2],
    across: Dimension,
) -> Option<Packing> {
    if !ContractionSpecs::is_packed(binding) {
        return None;
    }
    let operand = Operand::of_scheme(&binding.scheme, K, dims)?;
    let operand = match binding.tile_order {
        Some(order) => apply_tile_order(hw, operand, order, across)?,
        None => operand,
    };
    Some(Packing {
        operand,
        scheme: binding.scheme,
    })
}
