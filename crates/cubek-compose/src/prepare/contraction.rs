//! Shared pure contraction extraction and work-item helpers for scope launch preparers.

use cubecl::ir::ElemType;
use cubecl::quant::scheme::QuantStore;
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::space::{ComputeScope, CubeOrder};
use cubecl::tile::{Dimension, Levels, Partitioning, Space};
use cubek_microkernel::matmul::cube::MatmulCubeSpace;
use cubek_microkernel::matmul::{
    MatmulBlocks, MatmulBuffers, MatmulDestination, MatmulDimensions, MatmulDimensionsKind,
    MatmulLayout, MatmulOperand, MatmulOperands, MatmulReading, MatmulRows, MatmulWorkItem,
};
use cubek_std::algebra::Semiring;
use cubek_std::layout::stored::{Operand, Packing};
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_std::microkernel::OperandSource;
use cubek_std::operand::{OperandBindingSpec, OperandSpec, TensorId};
use cubek_std::routine::ScratchSpec;
use cubek_std::{Hardware, TMA_ALIGNMENT_BYTES};

use crate::compile::StagePlan;
use crate::problem::ElementaryProblem;

/// Maximum reduction loop unroll count accepted by composition preparers.
pub const MAX_REDUCTION_UNROLL_COUNT: u8 = 16;

const UNSUPPORTED_CONTRACTION_SHAPE: &str = "contraction launch preparer requires a single AddMul contraction with two inputs and one output";
const MISSING_OPERAND_SPEC: &str = "stage problem omits operand metadata referenced by its node";

/// Extracted operand metadata and canonical dimensions of a single `AddMul` contraction stage.
pub struct ContractionSpecs<'a> {
    /// Left-hand input operand specification.
    pub lhs: &'a OperandSpec,
    /// Right-hand input operand specification.
    pub rhs: &'a OperandSpec,
    /// Output operand specification.
    pub out: &'a OperandSpec,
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

/// Extracts the single binary `AddMul` contraction from `stage`.
///
/// # Errors
///
/// Returns [`Decline::Unserved`] if `stage` does not contain a single two-input, one-output,
/// rank-2+ `AddMul` contraction with one contracted dimension.
pub fn extract_contraction(stage: &StagePlan) -> Result<ContractionSpecs<'_>, Decline> {
    let [node] = stage.problem.nodes.as_slice() else {
        return Err(Decline::Unserved {
            why: UNSUPPORTED_CONTRACTION_SHAPE,
        });
    };
    let ElementaryProblem::Contract {
        semiring: Semiring::AddMul,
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
    let lhs = find_operand(&stage.problem.operands, *lhs_id)?;
    let rhs = find_operand(&stage.problem.operands, *rhs_id)?;
    let out = find_operand(&stage.problem.operands, *out_id)?;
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
    Ok(ContractionSpecs {
        lhs,
        rhs,
        out,
        m_dim,
        n_dim,
        k_dim: *k_dim,
        batch_dims,
        accum_elem: *accum_elem,
    })
}

/// Finds the optional binding specification for `id`.
pub fn find_binding(bindings: &[OperandBindingSpec], id: TensorId) -> Option<&OperandBindingSpec> {
    bindings.iter().find(|spec| spec.id == id)
}

/// Builds optional packed block descriptions for both contraction inputs.
pub fn build_packings(
    hw: &Hardware,
    specs: &ContractionSpecs<'_>,
    lhs_binding: Option<&OperandBindingSpec>,
    rhs_binding: Option<&OperandBindingSpec>,
) -> MatmulOperands<Option<Packing>> {
    MatmulOperands {
        lhs: build_one_packing(hw, specs.lhs, lhs_binding, [M, K], M),
        rhs: build_one_packing(hw, specs.rhs, rhs_binding, [K, N], N),
        out: None,
    }
}

/// Returns whether an operand carries quantized scaling levels or non-native packed storage.
pub fn is_packed(spec: &OperandSpec) -> bool {
    spec.scheme.levels().count() > 0 || !matches!(spec.scheme.store, QuantStore::Native)
}

/// Builds a [`MatmulWorkItem`] from extracted contraction metadata and row-handling mode.
pub fn build_work_item(
    specs: &ContractionSpecs<'_>,
    packings: MatmulOperands<Option<Packing>>,
    m_len: usize,
    n_len: usize,
    k_len: usize,
    rows: MatmulRows,
    is_sink: bool,
) -> MatmulWorkItem {
    let lhs_layout = match specs.lhs.dims.last().copied() == Some(specs.k_dim) {
        true => MatmulLayout::Row,
        false => MatmulLayout::Col,
    };
    let rhs_layout = match specs.rhs.dims.last().copied() == Some(specs.n_dim) {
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
            lhs: specs.lhs.storage_elem,
            rhs: specs.rhs.storage_elem,
            out: specs.out.storage_elem,
        },
        sum: specs.accum_elem,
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
    specs: &ContractionSpecs<'_>,
    m_len: usize,
    n_len: usize,
    k_len: usize,
    item: &MatmulWorkItem,
    original: &Space,
) -> Space {
    if item.blocks.is_some() {
        return original.clone();
    }
    let mut extents = Vec::with_capacity(specs.batch_dims.len() + 3);
    for &dim in &specs.batch_dims {
        extents.push((dim, original.extent(dim)));
    }
    extents.push((M, m_len));
    extents.push((N, n_len));
    extents.push((K, k_len));
    let mut dynamic = Vec::new();
    for &(orig_dim, mapped_dim) in &[(specs.m_dim, M), (specs.n_dim, N), (specs.k_dim, K)] {
        if original.is_dynamic(orig_dim) {
            dynamic.push(mapped_dim);
        }
    }
    for &dim in &specs.batch_dims {
        if original.is_dynamic(dim) {
            dynamic.push(dim);
        }
    }
    Space::new(&extents).with_dynamic(&dynamic)
}

/// Builds [`MatmulCubeSpace`] from a cube-level tiling and work space.
pub fn build_cube_space_from_levels(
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

/// Builds [`MatmulBuffers`] alignment and start-offset metadata from optional bindings.
pub fn build_buffers(
    specs: &ContractionSpecs<'_>,
    lhs: Option<&OperandBindingSpec>,
    rhs: Option<&OperandBindingSpec>,
    out: Option<&OperandBindingSpec>,
) -> MatmulBuffers {
    let align_of = |binding: Option<&OperandBindingSpec>, elem: ElemType| match binding {
        Some(spec) if spec.alignment_bytes > 0 => {
            ElemAlignment::at_start(u64::from(spec.alignment_bytes), elem.size().max(1))
        }
        Some(spec) => ElemAlignment::at_start(spec.placement.start_bytes, elem.size().max(1)),
        None => ElemAlignment::at_start(TMA_ALIGNMENT_BYTES as u64, elem.size().max(1)),
    };
    let start_of =
        |binding: Option<&OperandBindingSpec>| binding.map_or(0, |spec| spec.placement.start_bytes);
    MatmulBuffers {
        alignments: MatmulOperands {
            lhs: align_of(lhs, specs.lhs.storage_elem),
            rhs: align_of(rhs, specs.rhs.storage_elem),
            out: align_of(out, specs.out.storage_elem),
        },
        start_bytes: MatmulOperands {
            lhs: start_of(lhs),
            rhs: start_of(rhs),
            out: start_of(out),
        },
        stored_tiles: MatmulOperands::all(None),
    }
}

/// Computes the total output element count across batches, `m_len`, and `n_len`.
pub fn output_element_count(
    space: &Space,
    batch_dims: &[Dimension],
    m_len: usize,
    n_len: usize,
) -> usize {
    batch_dims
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
        let align_bytes = binding.alignment_bytes.max(1) as u64;
        vec.require(VectorRequirement::Aligned {
            operand,
            alignment: ElemAlignment::at_start(align_bytes, out_elem.size().max(1)),
        });
    }
    vec.width(operand, |_| hw.vector_ceiling(out_elem)).max(1)
}

/// Sums the aligned byte sizes of all non-retained scratch buffers in `scratch`.
pub fn total_workspace_bytes(scratch: &[ScratchSpec]) -> usize {
    scratch
        .iter()
        .filter(|spec| !spec.is_arrival_counter)
        .fold(0usize, |acc, spec| {
            let align = spec.alignment_bytes.max(1);
            let bytes = spec.element_count.saturating_mul(spec.elem.size().max(1));
            acc.saturating_add(bytes.next_multiple_of(align))
        })
}

fn find_operand(operands: &[OperandSpec], id: TensorId) -> Result<&OperandSpec, Decline> {
    operands
        .iter()
        .find(|spec| spec.id == id)
        .ok_or(Decline::Unserved {
            why: MISSING_OPERAND_SPEC,
        })
}

fn build_one_packing(
    hw: &Hardware,
    spec: &OperandSpec,
    binding: Option<&OperandBindingSpec>,
    dims: [Dimension; 2],
    across: Dimension,
) -> Option<Packing> {
    if !is_packed(spec) {
        return None;
    }
    let operand = Operand::of_scheme(&spec.scheme, K, dims)?;
    let operand = match binding.and_then(|b| b.tile_order) {
        Some(order) => {
            let read = hw.load_values(ElemType::UInt(cubecl::ir::UIntKind::U32));
            operand.in_tile_order(order, across, read)?
        }
        None => operand,
    };
    Some(Packing {
        operand,
        scheme: spec.scheme,
    })
}
