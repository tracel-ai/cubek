//! Plane-scope packed tile dequantizer facade ([`MatmulDequantizer`]) and settings
//! ([`PlaneDequantizeMatmulRoutineSettings`]) routed through `cubek-compose`'s `PlaneTileCast`.

use crate::kernels::tensor::{PlainTensor, StoredTensor};
use crate::kernels::{
    MATMUL_PACKED_FLOAT_ELEMENT_UNVERIFIED, MATMUL_STREAMED_INPUT_FLOAT, MatmulDequantizeBinding,
    MatmulInputs, MatmulRoutineProblem,
};
use core::num::NonZeroUsize;
use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::kind::Write;
use cubecl::tile::launch::{Buffered, Decline};
use cubecl::tile::layout::ElemAlignment;
use cubecl::zspace::metadata::Metadata;
use cubek_compose::problem::MapOp;
use cubek_compose::settings::{
    PlaneCompositionSettings, PlaneStageSettings, PlaneTileCastSettings, ScopeSettings,
};
use cubek_compose::{
    Composable, CompositionRecorder, KernelOperandsLaunch, LaunchOperands, PreparedLaunch,
    WorkspacePolicy,
};
use cubek_microkernel::matmul::plane::PlaneShuffleMatmulMicrokernelSettings;
use cubek_std::Hardware;
use cubek_std::layout::stored::{OuterScaleSpread, Packing};
use cubek_std::matmul_dimensions::{K, N};
use cubek_std::operand::OperandBindingSpec;
use cubek_std::routine::Breakable;
use cubek_std::tensor::Placement;

const DEQUANTIZE_WIDTHS_PRESENT: &str = "prepared plane tile-cast carries settled operand widths";

/// Settings for [`MatmulDequantizer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlaneDequantizeMatmulRoutineSettings {
    pub microkernel: PlaneShuffleMatmulMicrokernelSettings,
    /// Planes one cube holds, side by side along `n`.
    pub planes: NonZeroUsize,
}

impl PlaneDequantizeMatmulRoutineSettings {
    /// Default decode settings: one step a unit, four planes a cube.
    pub const DEFAULT: Self = Self {
        microkernel: PlaneShuffleMatmulMicrokernelSettings::stepping(1, None),
        planes: NonZeroUsize::new(4).unwrap(),
    };

    /// Lists the hardware-tuned decode setting for `hw`.
    pub fn list(hw: &Hardware) -> Vec<Self> {
        vec![MatmulDequantizer::for_hardware(hw)]
    }

    /// Converts these settings into the [`ScopeSettings`] accepted by `cubek-compose`.
    pub const fn scope_settings(self) -> ScopeSettings {
        ScopeSettings::Plane(PlaneCompositionSettings {
            stage: Some(PlaneStageSettings::TileCast(PlaneTileCastSettings {
                microkernel: self.microkernel,
                plane_count: self.planes,
            })),
            ..PlaneCompositionSettings::DEFAULT
        })
    }
}

impl Default for PlaneDequantizeMatmulRoutineSettings {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl core::fmt::Display for PlaneDequantizeMatmulRoutineSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "plane-dequantize-matmul {} planes={}",
            self.microkernel, self.planes
        )
    }
}

/// Zero-allocation [`Composable`] description of a 2-D packed block-scaled tile dequantize
/// (`MapOp::Cast` over `[K, N]`).
#[derive(Debug, Clone, Copy)]
pub struct MatmulDequantizeProblem {
    /// Contraction/inner dimension extent (`K`).
    pub k: usize,
    /// Column extent (`N`).
    pub n: usize,
    /// Packed source descriptor.
    pub packing: Packing,
    /// Outer-scale spread on the packed source.
    pub outer_spread: OuterScaleSpread,
    /// Decoded float output element type.
    pub out_elem: ElemType,
    /// Precomputed element alignment of the dense row-major decoded output.
    pub out_alignment: ElemAlignment,
}

impl MatmulDequantizeProblem {
    /// Derives a dequantize problem from `problem`'s packed `rhs` operand, returning
    /// [`MATMUL_STREAMED_INPUT_FLOAT`] when `rhs` is plain or checking unindexed/single-role
    /// invariants.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if `problem` is indexed, multi-role, has an unverified float
    /// output element, or has a plain `rhs`.
    pub fn from_matmul_problem(problem: &MatmulRoutineProblem) -> Result<Self, Decline> {
        problem.check_outer_scales()?;
        problem.check_unindexed()?;
        problem.check_single_role()?;
        if !MatmulInputs::PACKED_FLOAT_ELEMENTS.contains(&problem.elements.out) {
            return Err(MATMUL_PACKED_FLOAT_ELEMENT_UNVERIFIED);
        }
        let Some(packing) = problem.inputs.rhs.packing() else {
            return Err(MATMUL_STREAMED_INPUT_FLOAT);
        };
        Ok(Self {
            k: problem.k,
            n: problem.n,
            packing,
            outer_spread: problem.inputs.rhs.outer_spread,
            out_elem: problem.elements.out,
            out_alignment: ElemAlignment::dense_rows(problem.n),
        })
    }
}

impl Composable for MatmulDequantizeProblem {
    fn describe(&self, recorder: &mut CompositionRecorder) {
        recorder.dims(&[(K, self.k), (N, self.n)]);
        let src = recorder.input(&[K, N]);
        let dst = recorder.map(MapOp::Cast, &[src]);
        recorder.output(dst);

        let mut in_spec = OperandBindingSpec::stored(src, self.out_elem, self.packing.scheme);
        in_spec.inner_dim = Some(self.packing.operand.lined());
        in_spec.tile_order = self.packing.operand.tile_order();
        in_spec.outer_scale_spread = self.outer_spread;
        in_spec.placement = Placement {
            elem_alignment: ElemAlignment::ONE,
            start_bytes: 0,
        };
        recorder.bind(in_spec);

        let mut out_spec = OperandBindingSpec::plain(dst, self.out_elem);
        out_spec.inner_dim = Some(N);
        out_spec.placement = Placement {
            elem_alignment: self.out_alignment,
            start_bytes: 0,
        };
        recorder.bind(out_spec);
    }
}

/// Decodes a packed matrix (in rows or tile order) into a dense float tensor via `cubek-compose`'s
/// `PlaneTileCast` stage.
///
/// # Assumptions
///
/// - `hw` describes `client`'s device, and every packed tensor passed to [`launch_on`](Self::launch_on)
///   lives on `client`.
///
/// # Guarantees
///
/// - Preparation is pure and hits the zero-allocation structural cache on repeat shapes.
/// - [`launch_on`](Self::launch_on) decodes packed matrices in both row-major and tile-ordered
///   storage without re-implementing a custom dequantization kernel.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MatmulDequantizer {
    _private: (),
}

impl MatmulDequantizer {
    /// Default settings for decoding a packed matrix.
    pub const SETTINGS: PlaneDequantizeMatmulRoutineSettings =
        PlaneDequantizeMatmulRoutineSettings::DEFAULT;

    /// Target active units per cube when sizing planes for a committed plane width.
    const TARGET_CUBE_UNIT_COUNT: usize = 128;

    /// The settings `hw` decodes a packed matrix at, derived from its committed plane width and
    /// cube limit: at least [`SETTINGS`](Self::SETTINGS)'s plane count and enough planes to reach
    /// 128 units per cube, capped at [`Hardware::full_cube_planes`], or
    /// [`SETTINGS`](Self::SETTINGS) where `hw` commits to no plane width.
    ///
    /// # Guarantees
    ///
    /// - Keeps [`SETTINGS`](Self::SETTINGS)'s microkernel, varying only `planes`.
    /// - On a device with a committed plane width, `planes` never exceeds
    ///   [`Hardware::full_cube_planes`].
    /// - On a device without a committed plane width, returns [`SETTINGS`](Self::SETTINGS).
    pub fn for_hardware(hw: &Hardware) -> PlaneDequantizeMatmulRoutineSettings {
        settings_for_hardware(hw)
    }

    /// Purely prepares a plane tile-cast launch for `problem` on `hw` at `settings`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if `problem` is unserved or `hw` cannot place the tile cast.
    pub fn prepare(
        hw: &Hardware,
        problem: &MatmulDequantizeProblem,
        settings: &PlaneDequantizeMatmulRoutineSettings,
    ) -> Result<PreparedLaunch, Decline> {
        PreparedLaunch::prepare_composable(hw, problem, &settings.scope_settings())
    }

    /// Purely prepares a plane tile-cast launch with its analytical [`KernelEstimate`](cubek_std::microkernel::KernelEstimate).
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if `problem` is unserved or `hw` cannot place the tile cast.
    pub fn prepare_estimated(
        hw: &Hardware,
        problem: &MatmulDequantizeProblem,
        settings: &PlaneDequantizeMatmulRoutineSettings,
    ) -> Result<PreparedLaunch, Decline> {
        PreparedLaunch::prepare_composable_estimated(
            hw,
            problem,
            &settings.scope_settings(),
            WorkspacePolicy::Absent,
            None,
        )
    }

    /// `packed`, a packed matrix over `K` and `N` in rows or in tile order, decoded into a float
    /// matrix of `element` on `client`'s device, prepared for `hw`.
    ///
    /// # Errors
    ///
    /// [`MATMUL_PACKED_FLOAT_ELEMENT_UNVERIFIED`] for an unverified `element`,
    /// [`MATMUL_STREAMED_INPUT_FLOAT`] when `packed` is not packed, why `hw` cannot place the
    /// decode, and [`Decline::Broken`] on binding/grid refusal.
    pub fn launch_on(
        hw: &Hardware,
        client: &Client,
        packed: StoredTensor,
        element: ElemType,
        settings: &PlaneDequantizeMatmulRoutineSettings,
    ) -> Result<TensorHandle, Decline> {
        launch_dequantize(hw, client, packed, element, settings)
    }
}

fn settings_for_hardware(hw: &Hardware) -> PlaneDequantizeMatmulRoutineSettings {
    let Ok(plane_size) = hw.plane_size() else {
        return MatmulDequantizer::SETTINGS;
    };
    let planes = MatmulDequantizer::TARGET_CUBE_UNIT_COUNT
        .div_ceil(plane_size.max(1) as usize)
        .max(MatmulDequantizer::SETTINGS.planes.get())
        .min(hw.full_cube_planes())
        .max(1);
    PlaneDequantizeMatmulRoutineSettings {
        planes: NonZeroUsize::new(planes).expect("clamped plane count is at least 1"),
        ..MatmulDequantizer::SETTINGS
    }
}

fn launch_dequantize(
    hw: &Hardware,
    client: &Client,
    packed: StoredTensor,
    element: ElemType,
    settings: &PlaneDequantizeMatmulRoutineSettings,
) -> Result<TensorHandle, Decline> {
    if !MatmulInputs::PACKED_FLOAT_ELEMENTS.contains(&element) {
        return Err(MATMUL_PACKED_FLOAT_ELEMENT_UNVERIFIED);
    }
    let Some(packing) = packed.packing() else {
        return Err(MATMUL_STREAMED_INPUT_FLOAT);
    };
    let k = packed.matrix_extent(K);
    let n = packed.matrix_extent(N);
    let problem = MatmulDequantizeProblem {
        k,
        n,
        packing,
        outer_spread: packed.outer_spread(),
        out_elem: element,
        out_alignment: ElemAlignment::dense_rows(n),
    };
    let prepared = MatmulDequantizer::prepare(hw, &problem, settings)?;
    let Some([_, rhs_width, _]) = prepared.operand_widths() else {
        return Breakable::broken(DEQUANTIZE_WIDTHS_PRESENT);
    };
    let lined = packing.operand.lined();
    let rows = match lined == K {
        true => [n, k],
        false => [k, n],
    };
    let launcher = prepared.launcher(client)?;
    let (mut into, into_plain) = PlainTensor::empty(client, rows.to_vec().into(), element);
    let MatmulDequantizeBinding {
        launcher,
        packed,
        out,
    } = MatmulDequantizeBinding::new(&packed, &into_plain, launcher, rhs_width)?;
    let output_width_count = out.bound_width();
    prepared.execute::<Buffered>(
        client,
        LaunchOperands {
            partitioning: launcher.partitioning_arg(),
            operands: KernelOperandsLaunch::one_input(packed),
            elements: [element; 4],
            output_width_count,
        },
        (out, Write::Replace),
        None,
    )?;
    if lined == K {
        into.metadata = Box::new(Metadata::new(vec![k, n], vec![1, into.strides()[0]]));
    }
    Ok(into)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{FloatKind, IntKind};
    use cubek_microkernel::matmul::MatmulOperands;
    use cubek_std::devices;
    use cubek_std::layout::stored::Operand;
    use cubek_std::layout::tile_order::nvfp4_scheme;

    #[test]
    fn for_hardware_scales_planes_on_single_unit_planes() {
        let cpu = devices::cpu_12();
        let settings = MatmulDequantizer::for_hardware(&cpu);
        assert_eq!(settings.planes.get(), cpu.full_cube_planes());
        assert_eq!(
            settings.microkernel,
            MatmulDequantizer::SETTINGS.microkernel
        );
    }

    #[test]
    fn for_hardware_keeps_default_planes_on_wide_planes() {
        for hw in [
            devices::strix_halo(),
            devices::cdna_wave64(),
            devices::m2_pro(),
            devices::h100(),
        ] {
            assert_eq!(
                MatmulDequantizer::for_hardware(&hw),
                MatmulDequantizer::SETTINGS,
                "{hw:?}"
            );
        }
    }

    #[test]
    fn for_hardware_keeps_default_planes_without_committed_plane_size() {
        for hw in [devices::wgpu_no_subgroups(), devices::rdna_range()] {
            assert_eq!(
                MatmulDequantizer::for_hardware(&hw),
                MatmulDequantizer::SETTINGS,
                "{hw:?}"
            );
        }
    }

    #[test]
    fn for_hardware_caps_planes_when_cube_limit_is_below_default() {
        let mut hw = devices::cpu_12();
        devices::topology(&mut hw).max_units_per_cube = 2;
        assert_eq!(MatmulDequantizer::for_hardware(&hw).planes.get(), 2);
    }

    fn packed_problem(out_elem: ElemType) -> MatmulRoutineProblem {
        let scheme = nvfp4_scheme();
        let operand = Operand::of_scheme(&scheme, K, [K, N]).expect("NVFP4 blocks K");
        MatmulRoutineProblem::packed(
            4,
            128,
            256,
            out_elem,
            MatmulOperands {
                rhs: Some(Packing { operand, scheme }),
                ..MatmulOperands::all(None)
            },
        )
    }

    #[test]
    fn prepares_on_plane_device_and_declines_without_planes() {
        let problem = MatmulDequantizeProblem::from_matmul_problem(&packed_problem(
            ElemType::Float(FloatKind::F16),
        ))
        .expect("valid packed problem");
        assert!(
            MatmulDequantizer::prepare(
                &devices::h100(),
                &problem,
                &PlaneDequantizeMatmulRoutineSettings::DEFAULT
            )
            .is_ok()
        );
        assert!(
            MatmulDequantizer::prepare(
                &devices::wgpu_no_subgroups(),
                &problem,
                &PlaneDequantizeMatmulRoutineSettings::DEFAULT
            )
            .is_err()
        );
    }

    #[test]
    fn declines_non_float_output_element() {
        let problem = packed_problem(ElemType::Int(IntKind::I32));
        let err = MatmulDequantizeProblem::from_matmul_problem(&problem).unwrap_err();
        assert_eq!(err, MATMUL_PACKED_FLOAT_ELEMENT_UNVERIFIED);
    }

    #[test]
    fn estimate_uses_output_element_size_and_copy_operations() {
        let problem = MatmulDequantizeProblem::from_matmul_problem(&packed_problem(
            ElemType::Float(FloatKind::F16),
        ))
        .expect("valid packed problem");
        let prepared = MatmulDequantizer::prepare_estimated(
            &devices::h100(),
            &problem,
            &PlaneDequantizeMatmulRoutineSettings::DEFAULT,
        )
        .expect("prepares on h100");
        let staging = prepared
            .estimate()
            .and_then(|est| est.staging.as_ref())
            .expect("staging populated");
        assert!(staging.writes[0].bytes > 0);
        assert!(staging.operations > 0.0);
    }
}
