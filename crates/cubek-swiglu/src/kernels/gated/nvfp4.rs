//! Fused gated product + SwiGLU + NVFP4 quantization in a single launch:
//! each cube drains its `[box_m, 2, box_n_role]` Region into shared memory, gates
//! `silu(gate) ⊙ up`, calibrates 16-element `ue4m3` block scales in registers, and writes packed
//! `e2m1` nibbles, packed block-scale words, and the `f32` per-tensor scale directly to global
//! memory.

use crate::kernels::gated::destination::unwritten_sink;
use crate::kernels::gated::routine::smem_read_width;
use crate::kernels::{
    CubeStagedGatedProductRoutine, CubeStagedGatedProductRoutineSettings, GATED_CALL_MISSTATED,
    GatedProductKey, GatedSink,
};
use core::marker::PhantomData;
use cubecl::features::Plane;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::server::Handle;
use cubecl::tile::kind::{GlobalOperand, Write};
use cubecl::tile::launch::{
    Decline, Destination, DestinationLaunch, OpenedDestination, OpenedDestinationExpand,
    ServedDestination, ServedDestinationExpand, Unbound, Vectorization,
};
use cubecl::tile::layout::RuntimeGeometry;
use cubecl::tile::{Partitioning, Region, Tile, TileSpec};
use cubecl::tune::Work;
use cubecl::{self as cubecl, cube, prelude::*};
use cubek_matmul::kernels::plan::MatmulCall;
use cubek_matmul::kernels::{
    CubeStagedMatmulRoutineBlueprint, CubeStagedTmaStoredMatmulRoutine, GATED_HALF_MISSHAPEN,
    MatmulPartitioning, MatmulRegionOutput, MatmulRoutineProblem, MatmulTensors,
};
use cubek_microkernel::matmul::MatmulOperand;
use cubek_microkernel::matmul::cube::CubeStagedMicrokernel;
use cubek_microkernel::swiglu::cube::{
    BoundScalar, BoundScalarArgs, CubeRegionSwigluNvfp4Microkernel, Nvfp4OutputLayout,
    Nvfp4OutputLayoutArgs, RowsNvfp4LayoutLaunch, TileOrderNvfp4LayoutLaunch,
};
use cubek_std::Hardware;
use cubek_std::layout::ColumnRoles;
use cubek_std::matmul_dimensions::S;
use cubek_std::microkernel::{GlobalStream, KernelEstimate};
use cubek_std::routine::{Breakable, EstimatedProblem, Grid, Routine};

/// Declined when a cube's role column extent is not a multiple of 64 (4 NVFP4 blocks = 1 `u32`
/// scale word).
pub const GATED_NVFP4_BOX_N_UNALIGNED: Decline = Decline::Unserved {
    why: "fused gated SwiGLU + NVFP4 requires each cube's role width to be a multiple of 64",
};

/// Declined when the output width or layout cannot hold whole 64-element NVFP4 scale words.
pub const GATED_NVFP4_LAYOUT_UNSERVED: Decline = Decline::Unserved {
    why: "fused gated SwiGLU + NVFP4 requires columns to be a multiple of 64 and aligned output tiles",
};

/// Declined on devices without plane shuffle instructions.
pub const GATED_NVFP4_NEEDS_PLANES: Decline = Decline::Unserved {
    why: "fused gated SwiGLU + NVFP4 requires plane shuffle instructions",
};

/// What should hold of the call a gated NVFP4 launch is handed, and it is
/// [`Broken`](Decline::Broken) without.
const GATED_NVFP4_CALL_PREPARED: &str =
    "the gated NVFP4 call matches the problem its blueprint was prepared on";

/// Host-side descriptor of how the packed NVFP4 words and block-scale words are laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Nvfp4LayoutSpec {
    /// Row-major packed `u32` words and `u32` block-scale words.
    Rows {
        rows: usize,
        n_half: usize,
        row_words: usize,
        row_scale_words: usize,
    },
    /// Row-by-row tile order `(tile_k, tile_rows)` with optional strip stagger.
    TileOrder {
        rows: usize,
        n_half: usize,
        tile_k: usize,
        tile_rows: usize,
        strip_words: usize,
        strip_scale_words: usize,
    },
}

impl Nvfp4LayoutSpec {
    /// Dense row-major layout with contiguous row strides.
    pub fn dense_rows(rows: usize, n_half: usize) -> Self {
        Self::Rows {
            rows,
            n_half,
            row_words: n_half / 8,
            row_scale_words: n_half / 64,
        }
    }

    pub fn rows(self) -> usize {
        match self {
            Self::Rows { rows, .. } | Self::TileOrder { rows, .. } => rows,
        }
    }

    pub fn n_half(self) -> usize {
        match self {
            Self::Rows { n_half, .. } | Self::TileOrder { n_half, .. } => n_half,
        }
    }

    /// The sink tag distinguishing this layout in [`GatedProductKey`].
    pub fn sink(self) -> GatedSink {
        match self {
            Self::Rows { .. } => GatedSink::SwigluNvfp4Rows,
            Self::TileOrder {
                tile_k, tile_rows, ..
            } => GatedSink::SwigluNvfp4TileOrder { tile_k, tile_rows },
        }
    }

    /// Validates layout invariants against the problem shape.
    pub fn validate(self) -> Result<(), Decline> {
        let (rows, n_half) = (self.rows(), self.n_half());
        if n_half == 0 || !n_half.is_multiple_of(64) {
            return Err(GATED_NVFP4_LAYOUT_UNSERVED);
        }
        match self {
            Self::Rows {
                row_words,
                row_scale_words,
                ..
            } => {
                if row_words < n_half / 8 || row_scale_words < n_half / 64 {
                    return Err(GATED_NVFP4_LAYOUT_UNSERVED);
                }
            }
            Self::TileOrder {
                tile_k,
                tile_rows,
                strip_words,
                strip_scale_words,
                ..
            } => {
                if tile_k == 0
                    || !tile_k.is_multiple_of(64)
                    || tile_rows == 0
                    || !n_half.is_multiple_of(tile_k)
                    || !rows.is_multiple_of(tile_rows)
                {
                    return Err(GATED_NVFP4_LAYOUT_UNSERVED);
                }
                let k_tiles = n_half / tile_k;
                let min_strip_words = k_tiles * tile_rows * (tile_k / 8);
                let min_strip_scale_words = k_tiles * tile_rows * (tile_k / 64);
                if strip_words < min_strip_words || strip_scale_words < min_strip_scale_words {
                    return Err(GATED_NVFP4_LAYOUT_UNSERVED);
                }
            }
        }
        Ok(())
    }

    fn into_launch_args(self) -> Nvfp4OutputLayoutArgs {
        match self {
            Self::Rows {
                rows,
                n_half,
                row_words,
                row_scale_words,
            } => Nvfp4OutputLayoutArgs::Rows(RowsNvfp4LayoutLaunch::new(
                rows as u32,
                n_half as u32,
                row_words as u32,
                row_scale_words as u32,
            )),
            Self::TileOrder {
                rows,
                n_half,
                tile_k,
                tile_rows,
                strip_words,
                strip_scale_words,
            } => Nvfp4OutputLayoutArgs::TileOrder(TileOrderNvfp4LayoutLaunch::new(
                rows as u32,
                n_half as u32,
                tile_k,
                tile_rows,
                strip_words as u32,
                strip_scale_words as u32,
            )),
        }
    }
}

/// One fused gated SwiGLU + NVFP4 launch call.
#[derive(Clone)]
pub struct GatedProductNvfp4Call {
    pub product: MatmulCall,
    pub out_words: Handle,
    pub out_words_len: usize,
    pub out_scales: Handle,
    pub out_scales_len: usize,
    pub out_global_scale: Handle,
    pub bound: Handle,
    pub bound_elem: ElemType,
    pub layout: Nvfp4LayoutSpec,
}

impl GatedProductNvfp4Call {
    /// The autotune key identifying this fused gated NVFP4 call.
    pub fn key(&self) -> GatedProductKey {
        GatedProductKey {
            product: self.product.key(),
            sink: self.layout.sink(),
        }
    }

    /// The bound product tensors for an unbound Region destination (no float `half` buffer).
    pub fn tensors(&self) -> Result<MatmulTensors<MatmulRegionOutput>, Decline> {
        if self.product.destination.is_some()
            || !matches!(
                self.bound_elem,
                ElemType::Float(FloatKind::F32 | FloatKind::F16 | FloatKind::BF16)
            )
        {
            return Err(GATED_CALL_MISSTATED);
        }
        let tensors = MatmulTensors::for_region_unbound(
            &self.product.client,
            self.product.lhs.tensor.clone(),
            self.product.rhs.tensor.clone(),
            ColumnRoles::Pairs,
            self.product.out,
        )?;
        let [rows, columns] = tensors.out().shape;
        if self.layout.rows() != rows || self.layout.n_half() != columns {
            return Err(GATED_HALF_MISSHAPEN);
        }
        Ok(tensors)
    }

    /// The problem this call states, which every setting prepares against.
    pub fn problem(&self) -> Result<GatedProductNvfp4Problem, Decline> {
        Ok(GatedProductNvfp4Problem {
            product: self.tensors()?.problem(),
            layout: self.layout,
        })
    }
}

/// The problem solved by [`CubeStagedGatedNvfp4Routine`].
#[derive(Debug, Clone, PartialEq)]
pub struct GatedProductNvfp4Problem {
    pub product: MatmulRoutineProblem,
    pub layout: Nvfp4LayoutSpec,
}

impl EstimatedProblem for GatedProductNvfp4Problem {
    fn demand(&self) -> Work {
        let product = &self.product;
        let roles = product.roles.count();
        let one_role = product.demand();
        let weight_role = product.inputs.rhs.bytes(product.k * product.n);
        let elements = product.stated_rows * product.n;
        // Packed NVFP4 writes 0.5 bytes/elem for codes + 1/16 bytes/elem for ue4m3 scales.
        let out_bytes = elements / 2 + elements / 16;
        let plain_out_bytes = elements * product.elements.out.size();
        Work {
            compute_ops: roles * one_role.compute_ops + 8 * elements,
            bytes: one_role.bytes - plain_out_bytes + out_bytes + (roles - 1) * weight_role,
        }
    }
}

/// Destination taking each cube's drained `[box_m, 2, box_n_role]` Region in shared memory,
/// computing `silu(gate) ⊙ up`, and writing packed NVFP4 words, packed `ue4m3` scales, and the
/// `f32` per-tensor scale directly to global memory.
pub struct GatedSwigluNvfp4Destination;

#[derive(CubeType, CubeLaunch)]
pub struct GatedSwigluNvfp4Arg {
    pub out_words: Box<[u32]>,
    pub out_scales: Box<[u32]>,
    pub out_global_scale: Box<[f32]>,
    pub bound: BoundScalar,
    pub layout: Nvfp4OutputLayout,
    pub shape: Sequence<u32>,
    pub strides: Sequence<u32>,
    pub elements: u32,
    #[cube(comptime)]
    pub width: usize,
    #[cube(comptime)]
    pub rank: usize,
    #[cube(comptime)]
    pub spec: TileSpec,
    #[cube(comptime)]
    pub microkernel: CubeRegionSwigluNvfp4Microkernel,
}

#[derive(CubeType)]
pub struct GatedSwigluNvfp4ServedDestination<E: Numeric> {
    product: Tile,
    out_words: Box<[u32]>,
    out_scales: Box<[u32]>,
    out_global_scale: Box<[f32]>,
    bound: BoundScalar,
    layout: Nvfp4OutputLayout,
    #[cube(comptime)]
    microkernel: CubeRegionSwigluNvfp4Microkernel,
    #[cube(comptime)]
    _box: PhantomData<E>,
}

#[derive(CubeType)]
pub struct GatedSwigluNvfp4OpenedDestination<E: Numeric> {
    out_words: Box<[u32]>,
    out_scales: Box<[u32]>,
    out_global_scale: Box<[f32]>,
    bound: BoundScalar,
    layout: Nvfp4OutputLayout,
    #[cube(comptime)]
    microkernel: CubeRegionSwigluNvfp4Microkernel,
    #[cube(comptime)]
    _box: PhantomData<E>,
}

#[cube]
impl Destination for GatedSwigluNvfp4Destination {
    type Arg<E: Numeric> = GatedSwigluNvfp4Arg;
    type Served<E: Numeric> = GatedSwigluNvfp4ServedDestination<E>;

    fn serve<E: Numeric, V: Size>(
        arg: &mut Self::Arg<E>,
        partitioning: &Partitioning,
    ) -> GatedSwigluNvfp4ServedDestination<E> {
        let mut geometry = RuntimeGeometry::new();
        #[unroll]
        for dimension in 0..comptime!(arg.rank) {
            geometry.push(*arg.shape.index(dimension), *arg.strides.index(dimension));
        }
        let size!(W) = comptime!(arg.width);
        let unwritten = unwritten_sink::<E, W>(arg.elements as usize);
        let product = GlobalOperand::sink::<E>(
            unwritten,
            geometry,
            comptime!(arg.width),
            comptime!(partitioning.space().clone()),
            comptime!(arg.spec.clone()),
            Write::Replace,
        )
        .tile::<E>(comptime!(partitioning.levels().to_vec()));
        GatedSwigluNvfp4ServedDestination::<E> {
            product,
            out_words: arg.out_words.clone(),
            out_scales: arg.out_scales.clone(),
            out_global_scale: arg.out_global_scale.clone(),
            bound: arg.bound.clone(),
            layout: arg.layout.clone(),
            microkernel: comptime!(arg.microkernel),
            _box: PhantomData,
        }
    }
}

#[cube]
impl<E: Numeric> ServedDestination for GatedSwigluNvfp4ServedDestination<E> {
    type Opened = GatedSwigluNvfp4OpenedDestination<E>;

    fn tile(&self) -> Tile {
        self.product.clone()
    }

    fn open(&self, _owner: &Region, _sum: &Tile) -> GatedSwigluNvfp4OpenedDestination<E> {
        GatedSwigluNvfp4OpenedDestination::<E> {
            out_words: self.out_words.clone(),
            out_scales: self.out_scales.clone(),
            out_global_scale: self.out_global_scale.clone(),
            bound: self.bound.clone(),
            layout: self.layout.clone(),
            microkernel: comptime!(self.microkernel),
            _box: PhantomData,
        }
    }

    fn finish(&self) {}
}

#[cube]
impl<E: Numeric> OpenedDestination for GatedSwigluNvfp4OpenedDestination<E> {
    fn consume(&mut self, at: &Region, sum: &Tile) {
        sync_cube();
        let microkernel = comptime!(self.microkernel);
        let read_width = comptime!(microkernel.read_width());
        let wide = if comptime!(read_width > 1) {
            sum.revectored(read_width)
        } else {
            sum.clone()
        };
        let gate = wide.restricted(S, 0usize);
        let up = wide.restricted(S, 1usize);
        let row_dim = comptime!(gate.space().dimension_at(0));
        let col_dim = comptime!(gate.space().dimension_at(1));
        let m_start = at.origin(row_dim) as u32;
        let n_start = at.origin(col_dim) as u32;
        microkernel.runtime().swiglu_nvfp4(
            &gate,
            &up,
            m_start,
            n_start,
            &self.bound,
            &self.layout,
            &mut self.out_words,
            &mut self.out_scales,
            &mut self.out_global_scale,
        );
    }

    fn close(&mut self) {
        sync_cube();
    }
}

/// Operand built by [`CubeStagedGatedNvfp4Routine::launch`] for [`GatedSwigluNvfp4Destination`].
pub struct GatedSwigluNvfp4Operand {
    pub product: Unbound,
    pub out_words: Handle,
    pub out_words_len: usize,
    pub out_scales: Handle,
    pub out_scales_len: usize,
    pub out_global_scale: Handle,
    pub bound: Handle,
    pub bound_elem: ElemType,
    pub layout: Nvfp4LayoutSpec,
    pub microkernel: CubeRegionSwigluNvfp4Microkernel,
}

impl DestinationLaunch for GatedSwigluNvfp4Destination {
    type Operand = GatedSwigluNvfp4Operand;

    fn arg<E: Numeric>(operand: GatedSwigluNvfp4Operand) -> GatedSwigluNvfp4ArgLaunch {
        let Unbound {
            spec,
            vector_value_count,
            geometry,
        } = operand.product;
        let elements = geometry.shape().iter().product::<usize>();
        let bound = match operand.bound_elem {
            ElemType::Float(FloatKind::F32) => BoundScalarArgs::F32(unsafe {
                BufferArg::from_raw_parts(operand.bound, 1)
            }),
            ElemType::Float(FloatKind::F16) => BoundScalarArgs::F16(unsafe {
                BufferArg::from_raw_parts(operand.bound, 1)
            }),
            ElemType::Float(FloatKind::BF16) => BoundScalarArgs::Bf16(unsafe {
                BufferArg::from_raw_parts(operand.bound, 1)
            }),
            other => panic!("GatedSwigluNvfp4Destination: unsupported bound element {other:?}"),
        };
        GatedSwigluNvfp4ArgLaunch::new(
            unsafe { BufferArg::from_raw_parts(operand.out_words, operand.out_words_len) },
            unsafe { BufferArg::from_raw_parts(operand.out_scales, operand.out_scales_len) },
            unsafe { BufferArg::from_raw_parts(operand.out_global_scale, 1) },
            bound,
            operand.layout.into_launch_args(),
            geometry.shape().iter().map(|&e| e as u32).collect(),
            geometry.strides().iter().map(|&s| s as u32).collect(),
            elements as u32,
            vector_value_count,
            geometry.rank(),
            spec,
            operand.microkernel,
        )
    }
}

/// Fused gated product + SwiGLU + NVFP4 quantization in a single launch.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CubeStagedGatedNvfp4Routine;

/// Prepared blueprint for [`CubeStagedGatedNvfp4Routine`].
#[derive(Debug, Clone, PartialEq)]
pub struct CubeStagedGatedNvfp4RoutineBlueprint {
    pub product: CubeStagedMatmulRoutineBlueprint,
    pub sink: CubeRegionSwigluNvfp4Microkernel,
}

impl CubeStagedGatedNvfp4Routine {
    /// Launches `call` using a prepared `blueprint` and `grid`.
    pub fn launch(
        &self,
        call: &GatedProductNvfp4Call,
        blueprint: CubeStagedGatedNvfp4RoutineBlueprint,
        grid: Grid,
    ) -> Result<(), Decline> {
        let tensors = call.tensors().or_broken(GATED_NVFP4_CALL_PREPARED)?;
        let microkernel = blueprint.sink;
        CubeStagedTmaStoredMatmulRoutine.dispatch_into_region::<GatedSwigluNvfp4Destination>(
            &tensors,
            blueprint.product,
            grid,
            |region| GatedSwigluNvfp4Operand {
                product: region.product,
                out_words: call.out_words.clone(),
                out_words_len: call.out_words_len,
                out_scales: call.out_scales.clone(),
                out_scales_len: call.out_scales_len,
                out_global_scale: call.out_global_scale.clone(),
                bound: call.bound.clone(),
                bound_elem: call.bound_elem,
                layout: call.layout,
                microkernel,
            },
        )
    }
}

impl Routine for CubeStagedGatedNvfp4Routine {
    type Problem = GatedProductNvfp4Problem;
    type Microkernel = CubeStagedMicrokernel;
    type Settings = CubeStagedGatedProductRoutineSettings;
    type Blueprint = CubeStagedGatedNvfp4RoutineBlueprint;
    type Partitioning = MatmulPartitioning;

    fn settings(hw: &Hardware) -> Vec<Self::Settings> {
        CubeStagedGatedProductRoutine::settings(hw)
    }

    fn vectorize(
        microkernel: &CubeStagedMicrokernel,
        partitioning: &MatmulPartitioning,
        vectorization: &mut Vectorization<MatmulOperand>,
    ) {
        <CubeStagedTmaStoredMatmulRoutine as Routine>::vectorize(
            microkernel,
            partitioning,
            vectorization,
        );
    }

    fn prepare(
        hw: &Hardware,
        problem: &GatedProductNvfp4Problem,
        settings: &Self::Settings,
    ) -> Result<(Self::Blueprint, Grid), Decline> {
        if !hw.properties.features.plane.contains(Plane::Ops) {
            return Err(GATED_NVFP4_NEEDS_PLANES);
        }
        problem.layout.validate()?;
        let (mut product, grid) = CubeStagedTmaStoredMatmulRoutine::prepare_for_region(
            hw,
            &problem.product,
            &settings.product,
        )?;
        let box_n_role = product.partitioning.columns() as usize;
        if !box_n_role.is_multiple_of(64) {
            return Err(GATED_NVFP4_BOX_N_UNALIGNED);
        }
        product.widths.out = 1;
        let read_width = smem_read_width(hw, problem.product.elements.out, box_n_role);
        let sink = CubeRegionSwigluNvfp4Microkernel::new(problem.product.elements.out, read_width);
        Ok((
            CubeStagedGatedNvfp4RoutineBlueprint { product, sink },
            grid,
        ))
    }

    fn estimate(
        problem: &GatedProductNvfp4Problem,
        blueprint: &Self::Blueprint,
        grid: &Grid,
        estimate: &mut KernelEstimate,
    ) {
        <CubeStagedTmaStoredMatmulRoutine as Routine>::estimate(
            &problem.product,
            &blueprint.product,
            grid,
            estimate,
        );
        let Some(staging) = estimate.staging.as_mut() else {
            return;
        };
        let roles = problem.product.roles.count();
        let partitioning = &blueprint.product.partitioning;
        let (rows, columns) = (partitioning.rows(), partitioning.columns() as usize);
        staging.operations *= roles as f64;
        if let [_, rhs] = staging.reads.as_mut_slice() {
            rhs.bytes *= roles as u64;
        }
        // Packed NVFP4 writes 0.5 bytes/elem for codes + 1/16 bytes/elem for scales.
        let run_bytes = columns / 2 + columns / 16;
        staging.writes = vec![GlobalStream {
            bytes: rows * run_bytes as u64,
            run_bytes,
        }];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_matmul::kernels::MatmulRoutineProblem;
    use cubek_std::devices;
    use cubek_std::layout::ColumnRoles;

    #[test]
    fn declines_box_n_role_not_divisible_by_64() {
        let bf16 = ElemType::Float(FloatKind::BF16);
        let problem = GatedProductNvfp4Problem {
            product: MatmulRoutineProblem::dense(64, 2 * 256, 256, bf16)
                .in_roles(ColumnRoles::Pairs),
            layout: Nvfp4LayoutSpec::dense_rows(64, 256),
        };
        let hw = devices::rtx_pro_6000();
        let settings = CubeStagedGatedNvfp4Routine::settings(&hw);
        assert!(!settings.is_empty());
        for setting in settings {
            match CubeStagedGatedNvfp4Routine::prepare(&hw, &problem, &setting) {
                Ok((bp, _)) => {
                    assert!(
                        (bp.product.partitioning.columns() as usize).is_multiple_of(64),
                        "accepted setting must have box_n_role % 64 == 0"
                    );
                }
                Err(decline) => {
                    assert!(!decline.is_broken(), "{setting}: {decline:?}");
                }
            }
        }
    }

    #[test]
    fn declines_n_half_not_divisible_by_64() {
        let bf16 = ElemType::Float(FloatKind::BF16);
        let problem = GatedProductNvfp4Problem {
            product: MatmulRoutineProblem::dense(64, 2 * 96, 256, bf16)
                .in_roles(ColumnRoles::Pairs),
            layout: Nvfp4LayoutSpec::dense_rows(64, 96),
        };
        let hw = devices::rtx_pro_6000();
        for setting in CubeStagedGatedNvfp4Routine::settings(&hw) {
            let err = CubeStagedGatedNvfp4Routine::prepare(&hw, &problem, &setting)
                .expect_err("n_half=96 is not divisible by 64");
            assert_eq!(err, GATED_NVFP4_LAYOUT_UNSERVED);
        }
    }
}
