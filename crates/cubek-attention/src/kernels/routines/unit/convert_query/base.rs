//! The query converted ahead of an attention, into the workspace
//! ([`UnitConvertQueryAttentionRoutine`]): what a routine reads at an element its stage cannot
//! decode it into, where the query is small enough that one pass over it is nothing beside the
//! attention. The query of a prompt chunk read at its keys' `e4m3` is one: a few megabytes,
//! against a cache of gigabytes.

use super::kernel::unit_convert_query_attention_kernel;
use crate::kernels::{
    ATTENTION_EXTENT_EMPTY, AttentionRoutineProblem, AttentionWorkspaceBytes, QueryLayout,
};
use core::fmt::{self, Display};
use core::num::NonZeroUsize;
use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::tile::launch::{Decline, VectorRequirement, Vectorization};
use cubecl::tile::space::UnitCube;
use cubecl::tile::{Dimension, Levels, Partitioning, Space};
use cubecl::tune::Work;
use cubecl::zspace::Tiling;
use cubecl::zspace::metadata::Metadata;
use cubecl::zspace::striding::row_major_contiguous_strides;
use cubecl::{self as cubecl, cube};
use cubek_microkernel::attention::AttentionOperand;
use cubek_std::Hardware;
use cubek_std::microkernel::{
    ArithmeticInstruction, CubePlanes, KernelEstimate, Microkernel, UnitWork,
};
use cubek_std::routine::{CubeResources, EstimatedProblem, Grid, Routine};
use cubek_std::tensor::PlainTensor;

/// The query's elements, one a unit: the only dimension of the conversion's space.
const ELEMENT: Dimension = Dimension(0);

/// What the conversion declines of a query whose elements a `u32` does not count.
pub const CONVERTED_QUERY_UNCOUNTED: Decline = Decline::Unserved {
    why: "a converted query's elements are counted in a u32",
};

/// The `element_count` values of a query stored at `stored`, converted to `served` into the
/// workspace whose capacity the attention states, `None` where none is attached.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnitConvertQueryAttentionProblem {
    pub element_count: usize,
    pub stored: ElemType,
    pub served: ElemType,
    pub workspace: Option<AttentionWorkspaceBytes>,
}

impl UnitConvertQueryAttentionProblem {
    /// The conversion of `problem`'s query to `served`: every value it holds once, queries end to
    /// end counted once and not once a sequence, into `problem`'s workspace.
    pub fn for_query(problem: &AttentionRoutineProblem, served: ElemType) -> Self {
        let element_count = match problem.queries {
            QueryLayout::EndToEnd { total_count } => {
                problem.heads() * total_count * problem.head_dim_count
            }
            QueryLayout::Dense { .. } => problem.elements_of(AttentionOperand::Query),
        };
        Self {
            element_count,
            stored: problem.elements.query,
            served,
            workspace: problem.workspace,
        }
    }

    /// The workspace bytes the converted query takes.
    pub fn workspace_bytes(&self) -> AttentionWorkspaceBytes {
        AttentionWorkspaceBytes {
            query_bytes: (self.element_count * self.served.size()) as u64,
            ..AttentionWorkspaceBytes::ZERO
        }
    }
}

impl EstimatedProblem for UnitConvertQueryAttentionProblem {
    /// Every element read once at its stored element and written once at the served one.
    fn demand(&self) -> Work {
        Work {
            bytes: self.element_count * (self.stored.size() + self.served.size()),
            compute_ops: self.element_count,
        }
    }
}

/// How the conversion microkernel names its operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnitConvertQueryOperand {
    Stored,
    Converted,
}

/// The conversion microkernel's knobs: none.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct UnitConvertQueryMicrokernelSettings;

impl Display for UnitConvertQueryMicrokernelSettings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("default")
    }
}

/// One unit converting one element of the query ([`convert`](Self::convert)).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct UnitConvertQueryMicrokernel;

impl Microkernel for UnitConvertQueryMicrokernel {
    type WorkItem = ();
    type Settings = UnitConvertQueryMicrokernelSettings;
    type Operand = UnitConvertQueryOperand;
    type CubeSpace = ();

    const DECLINE: &'static str = "the query conversion microkernel runs on every device";

    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        vec![UnitConvertQueryMicrokernelSettings]
    }

    fn candidates(
        _hw: &Hardware,
        _item: &(),
        _settings: &Self::Settings,
    ) -> impl Iterator<Item = Self> {
        core::iter::once(Self)
    }

    /// Every element is read and written alone, at a coordinate of its own.
    fn vectorize(&self, _space: &(), vectorization: &mut Vectorization<UnitConvertQueryOperand>) {
        for operand in [
            UnitConvertQueryOperand::Stored,
            UnitConvertQueryOperand::Converted,
        ] {
            vectorization.require(VectorRequirement::Elementwise { operand });
        }
    }

    fn estimate(
        &self,
        _item: &(),
        _space: &(),
        _planes: CubePlanes,
        estimate: &mut KernelEstimate,
    ) {
        estimate.work = Some(UnitWork {
            instruction: ArithmeticInstruction::Vector,
            registers: 8,
        });
    }
}

#[cube]
impl UnitConvertQueryMicrokernel {
    /// Writes `dst[element]`: `src` read at the coordinate of `dst`'s row-major `element` through
    /// `src`'s own strides, cast to `dst`'s element.
    pub fn convert<S: Float, D: Float>(src: &Tensor<S>, dst: &mut Tensor<D>, element: usize) {
        let rank = dst.rank();
        let mut remainder = element;
        let mut src_at = 0;
        for step in 0..rank {
            let axis = rank - 1 - step;
            let coordinate = remainder % dst.shape(axis);
            remainder /= dst.shape(axis);
            src_at += coordinate * src.stride(axis);
        }
        dst[element] = D::cast_from(src[src_at]);
    }
}

/// The conversion routine's knobs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UnitConvertQueryAttentionRoutineSettings {
    /// Units a cube holds.
    pub units: NonZeroUsize,
}

impl UnitConvertQueryAttentionRoutineSettings {
    /// A cube of 256 units.
    pub const DEFAULT: Self = Self {
        units: NonZeroUsize::new(256).expect("256 should be a count"),
    };
}

impl Display for UnitConvertQueryAttentionRoutineSettings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "units={}", self.units)
    }
}

/// What the conversion compiles: one unit an element of the query.
#[derive(Debug, Clone, PartialEq)]
pub struct UnitConvertQueryAttentionBlueprint {
    pub partitioning: Partitioning,
}

/// Converts the query, one unit an element, into the workspace before the attention reads it
/// there.
///
/// # Guarantees
///
/// `prepare` declines [`ATTENTION_WORKSPACE_ABSENT`](crate::ATTENTION_WORKSPACE_ABSENT) and
/// [`ATTENTION_WORKSPACE_SHORT`](crate::ATTENTION_WORKSPACE_SHORT) where the problem's workspace
/// does not hold the converted query.
#[derive(Debug, Clone, Copy, Default)]
pub struct UnitConvertQueryAttentionRoutine;

impl Routine for UnitConvertQueryAttentionRoutine {
    type Problem = UnitConvertQueryAttentionProblem;
    type Microkernel = UnitConvertQueryMicrokernel;
    type Settings = UnitConvertQueryAttentionRoutineSettings;
    type Blueprint = UnitConvertQueryAttentionBlueprint;
    type Partitioning = ();

    fn settings(_hw: &Hardware) -> Vec<Self::Settings> {
        vec![UnitConvertQueryAttentionRoutineSettings::DEFAULT]
    }

    fn vectorize(
        microkernel: &Self::Microkernel,
        partitioning: &(),
        vectorization: &mut Vectorization<UnitConvertQueryOperand>,
    ) {
        microkernel.vectorize(partitioning, vectorization);
    }

    fn prepare(
        hw: &Hardware,
        problem: &Self::Problem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        if problem.element_count == 0 {
            return Err(ATTENTION_EXTENT_EMPTY);
        }
        if u32::try_from(problem.element_count).is_err() {
            return Err(CONVERTED_QUERY_UNCOUNTED);
        }
        problem.workspace_bytes().held_by(problem.workspace)?;
        let plane_width = hw.dispatch_plane_size();
        let cube = UnitCube {
            plane_unit_count: plane_width as usize,
            plane_count: settings.units.get().div_ceil(plane_width as usize),
        };
        let levels = Levels::leaf(&[(ELEMENT, 1)])
            .launch_units(&[ELEMENT], cube)
            .build();
        let space = Space::new(&[(ELEMENT, problem.element_count)]);
        let partitioning = Partitioning::new(space, levels);
        let resources = CubeResources {
            plane_width,
            shared_memory: 0,
        };
        let cubes = partitioning.cube_count_for(&hw.properties.hardware);
        let grid = Grid::with_cube_count(hw, &partitioning, resources, cubes)?;
        Ok((UnitConvertQueryAttentionBlueprint { partitioning }, grid))
    }

    fn estimate(
        problem: &Self::Problem,
        _blueprint: &Self::Blueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        estimate.demand = Some(problem.demand());
        UnitConvertQueryMicrokernel.estimate(&(), &(), grid.planes(), estimate);
    }
}

impl UnitConvertQueryAttentionRoutine {
    /// Where `query` converted to `served` lies in `handle`: from the end of what it holds,
    /// contiguous over what `query` holds once ([`distinct_element_count`](Self::distinct_element_count)),
    /// viewed at `query`'s shape, a dim `query` repeats at stride zero repeated the same way.
    /// Queries packed end to end and viewed once a sequence, the batch at stride zero, convert as
    /// the packed queries, not once a sequence.
    ///
    /// # Assumptions
    ///
    /// `handle` holds the distinct elements of `query` at `served`.
    pub fn converted_view(handle: &Handle, query: &PlainTensor, served: ElemType) -> PlainTensor {
        let (shape, strides) = (&query.binding().shape, &query.binding().strides);
        let distinct = Self::distinct_shape(shape, strides);
        let bytes = (distinct.iter().product::<usize>() * served.size()) as u64;
        let region = handle.clone().offset_end(handle.size_in_used() - bytes);
        let contiguous = row_major_contiguous_strides(&distinct);
        let repeated = strides
            .iter()
            .zip(contiguous.iter())
            .map(|(&stride, &distinct)| match stride {
                0 => 0,
                _ => distinct,
            })
            .collect::<Vec<_>>();
        let binding = TensorBinding {
            handle: region.binding(),
            strides: repeated.into(),
            shape: shape.clone(),
            tiling: Tiling::UNTILED,
        };
        PlainTensor::new(binding, served)
    }

    /// The estimate of the launch `prepare` gave for a problem, its demand the problem's.
    pub fn estimate_launch(
        (problem, blueprint, grid): &(
            UnitConvertQueryAttentionProblem,
            UnitConvertQueryAttentionBlueprint,
            Grid,
        ),
    ) -> KernelEstimate {
        let mut estimate = KernelEstimate::from(grid);
        Self::estimate(problem, blueprint, grid, &mut estimate);
        estimate
    }

    /// How many elements `tensor` has in memory, each counted once however often its view repeats
    /// it.
    pub fn distinct_element_count(tensor: &PlainTensor) -> usize {
        let binding = tensor.binding();
        Self::distinct_shape(&binding.shape, &binding.strides)
            .iter()
            .product()
    }

    /// The launch on `grid` casting every value `query` holds into `converted`, its
    /// [`converted_view`](Self::converted_view).
    ///
    /// # Assumptions
    ///
    /// `grid` is what [`prepare`](Routine::prepare) gave on the device of `client` for a problem of
    /// at least the [`distinct_element_count`](Self::distinct_element_count) of `query`.
    pub fn launch(client: &Client, grid: &Grid, query: &PlainTensor, converted: &PlainTensor) {
        let strides = &query.binding().strides;
        let distinct = Self::distinct_shape(&query.binding().shape, strides);
        let elements: usize = distinct.iter().product();
        let read = query.viewed(Metadata::new(distinct.clone(), strides.clone()));
        let written =
            converted.viewed(Metadata::new(distinct, converted.binding().strides.clone()));
        // SAFETY: every unit past `elements` returns before it reads; each reads `query` at its
        // own coordinate through its strides and writes its own element of `converted`.
        unsafe {
            unit_convert_query_attention_kernel::launch_unchecked(
                client,
                grid.launch.cube_count.clone(),
                grid.launch.cube_dim,
                read.binding().clone().into_tensor_arg(),
                written.binding().clone().into_tensor_arg(),
                elements as u32,
                [query.elem(), converted.elem()],
            );
        }
    }
}

impl UnitConvertQueryAttentionRoutine {
    /// The shape of what a view at `shape` and `strides` holds once: each dim at stride zero,
    /// which repeats the same values, one long.
    fn distinct_shape(shape: &[usize], strides: &[usize]) -> Vec<usize> {
        shape
            .iter()
            .zip(strides)
            .map(|(&extent, &stride)| match stride {
                0 => extent.min(1),
                _ => extent,
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ATTENTION_WORKSPACE_ABSENT, ATTENTION_WORKSPACE_SHORT};
    use cubecl::ir::FloatKind;
    use cubek_std::devices;

    /// Devstral's query, 32 heads of 128 over 8 key heads, for 64 sequences of 512 queries packed
    /// end to end, `[32768, 32, 128]`, as the attention views it, `[b, kv, g, Σq, d]` with the
    /// batch at stride zero: a logical `2^33` values, past a `u32`, of which the conversion holds
    /// the `2^27` the packed queries are.
    #[test]
    fn packed_queries_convert_once() {
        let (sequences, queries, heads, kv_heads, head) = (64, 64 * 512, 32, 8, 128);
        let group = heads / kv_heads;
        let shape = [sequences, kv_heads, group, queries, head];
        let strides = [0, group * head, head, heads * head, 1];
        assert_eq!(shape.iter().product::<usize>(), 1 << 33);
        let distinct = UnitConvertQueryAttentionRoutine::distinct_shape(&shape, &strides);
        assert_eq!(distinct, [1, kv_heads, group, queries, head]);
        let elements: usize = distinct.iter().product();
        assert_eq!(elements, queries * heads * head);
        assert!(u32::try_from(elements).is_ok());
    }

    /// A view that repeats nothing keeps its whole shape, an empty one holding nothing.
    #[test]
    fn a_view_without_repeats_keeps_its_shape() {
        let distinct = UnitConvertQueryAttentionRoutine::distinct_shape;
        assert_eq!(distinct(&[2, 3, 4], &[12, 4, 1]), [2, 3, 4]);
        assert_eq!(distinct(&[0, 3], &[0, 1]), [0, 3]);
    }

    /// The routine reads no feature: it prepares on a device lacking every one.
    #[test]
    fn prepares_on_a_featureless_device() {
        let hw = devices::lacking_every_feature(devices::m2_pro());
        let (f16, f32) = (
            ElemType::Float(FloatKind::F16),
            ElemType::Float(FloatKind::F32),
        );
        let problem = UnitConvertQueryAttentionProblem {
            element_count: 3 * 5 * 7,
            stored: f32,
            served: f16,
            workspace: Some(AttentionWorkspaceBytes::UNBOUNDED),
        };
        let settings = UnitConvertQueryAttentionRoutineSettings::DEFAULT;

        assert!(UnitConvertQueryAttentionRoutine::prepare(&hw, &problem, &settings).is_ok());
    }

    /// A query converts only into a workspace that holds it: none attached, or one too short,
    /// declines.
    #[test]
    fn a_workspace_short_of_the_query_declines() {
        let hw = devices::m2_pro();
        let problem = UnitConvertQueryAttentionProblem {
            element_count: 3 * 5 * 7,
            stored: ElemType::Float(FloatKind::F32),
            served: ElemType::Float(FloatKind::F16),
            workspace: None,
        };
        let settings = UnitConvertQueryAttentionRoutineSettings::DEFAULT;
        let short = AttentionWorkspaceBytes {
            query_bytes: problem.workspace_bytes().query_bytes - 1,
            ..AttentionWorkspaceBytes::UNBOUNDED
        };

        assert_eq!(
            UnitConvertQueryAttentionRoutine::prepare(&hw, &problem, &settings).err(),
            Some(ATTENTION_WORKSPACE_ABSENT)
        );
        let short = UnitConvertQueryAttentionProblem {
            workspace: Some(short),
            ..problem
        };
        assert_eq!(
            UnitConvertQueryAttentionRoutine::prepare(&hw, &short, &settings).err(),
            Some(ATTENTION_WORKSPACE_SHORT)
        );
    }
}
