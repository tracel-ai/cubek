//! A float routine of the matmul family at one of its settings ([`MatmulRoutineCandidate`]), as a
//! caller that measures the routines lists, launches and identifies it.

use crate::kernels::plan::MatmulCall;
use crate::kernels::tensor::PlainTensor;
use crate::kernels::{
    ListedFor, MatmulBlueprint, MatmulRoutine, MatmulRoutinePrepared, MatmulRoutineProblem,
    MatmulTensors, MatmulTuneKey,
};
use cubecl::std::tensor::TensorHandle;
use cubek_microkernel::matmul::MatmulMicrokernel;
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::routine::{Routine, RoutineCandidate};

/// A float routine at one of its settings, prepared for the device it was listed for: what a
/// caller that measures the routines races, each problem prepared once by every clone.
///
/// These routines snap no cut to a divisor of the problem (a cube overhanging it is masked), so
/// the prepared launch's cube box is the block a setting asks for
/// ([`MatmulRoutinePrepared::cube_block`]).
#[derive(Debug, Clone)]
pub struct MatmulRoutineCandidate<R: Routine> {
    candidate: RoutineCandidate<R>,
}

impl<R: Routine> MatmulRoutineCandidate<R> {
    /// The setting this candidate launches the routine at, which names it.
    pub fn settings(&self) -> &R::Settings {
        self.candidate.settings()
    }
}

impl<R: Routine + Copy> MatmulRoutineCandidate<R> {
    /// Every setting `routine` lists on `hw`, its default first.
    pub fn list(routine: R, hw: &Hardware) -> Vec<Self> {
        RoutineCandidate::list(routine, hw)
            .into_iter()
            .map(|candidate| Self { candidate })
            .collect()
    }

    /// The routine this candidate launches.
    pub fn routine(&self) -> R {
        self.candidate.routine()
    }

    /// `call`'s product by this candidate's routine at its setting: into its destination or into
    /// an output the launch allocates, on the device the candidate was listed for, each problem
    /// prepared once.
    ///
    /// # Errors
    ///
    /// A packed input, which a float routine's settings are not listed for, what the tensors
    /// decline ([`MatmulTensors::writing_into`], [`MatmulTensors::new`]), and why the routine
    /// cannot run the product at this setting.
    pub fn launch<M: MatmulMicrokernel, SM>(&self, call: MatmulCall) -> Result<TensorHandle, String>
    where
        R: MatmulRoutine<M, SM>,
    {
        ListedFor::Float
            .admits(call.product())
            .map_err(|decline| format!("{decline:?}"))?;
        let settings = self.settings();
        let destination = call.destination;
        let (lhs, rhs) = (call.lhs.tensor, call.rhs.tensor);
        let tensors = match &destination {
            Some(destination) => MatmulTensors::writing_into(
                &call.client,
                lhs,
                rhs,
                PlainTensor::from_handle(destination.clone()),
                R::ROWS_KIND,
            ),
            None => MatmulTensors::new(&call.client, lhs, rhs, R::ROWS_KIND),
        };
        let launched = tensors.and_then(|tensors| {
            let (blueprint, grid) = self.candidate.prepare(&tensors.problem())?;
            self.routine()
                .dispatch_into_buffer(&tensors, blueprint, grid)?;
            Ok(match destination {
                Some(destination) => destination,
                None => tensors
                    .into_out()
                    .expect("a launch allocating its output hands it back"),
            })
        });
        launched.map_err(|why| format!("{settings} does not serve this problem: {why:?}"))
    }
}

impl<R, M: MatmulMicrokernel, SM> MatmulRoutineCandidate<R>
where
    R: Routine<Problem = MatmulRoutineProblem, Microkernel = M, Blueprint = MatmulBlueprint<M, SM>>,
{
    /// The launch this candidate prepares for the problem `key` describes, or `None` where the
    /// key names a packed input, which a float routine does not read, or the routine declines the
    /// problem on the device it was listed for.
    ///
    /// # Guarantees
    ///
    /// Where it is `None`, [`launch`](Self::launch) declines the key's products before compiling
    /// anything.
    pub fn prepared(&self, key: &MatmulTuneKey) -> Option<MatmulRoutinePrepared<M, SM>> {
        if key.is_packed() {
            return None;
        }
        let problem = MatmulRoutineProblem::from(&key.shape());
        let (blueprint, cube_dim) = self.candidate.launch_of(&problem)?;
        Some(MatmulRoutinePrepared::new(blueprint, cube_dim))
    }

    /// The estimate of the launch this candidate prepares for the problem `key` describes, its
    /// demand the problem's, or `None` for a packed key or a problem the routine declines.
    pub fn estimate(&self, key: &MatmulTuneKey) -> Option<KernelEstimate> {
        if key.is_packed() {
            return None;
        }
        let problem = MatmulRoutineProblem::from(&key.shape());
        self.candidate.estimate(&problem)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{
        CubeShuffleMatmulRoutine, CubeStagedMatmulRoutine, MatmulBatching, OperandKey,
        PlaneShuffleMatmulRoutine, UnitRegistersMatmulRoutine,
    };
    use cubecl::features::MmaConfig;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::Dimension;
    use cubek_std::devices;
    use cubek_std::layout::BindingOrder;
    use cubek_std::matmul_dimensions::{K, N};
    use cubek_std::tune_key::LineAlignment;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    /// `hw` offering the `16×16×16` `f16` instruction summed in `f32`.
    fn offering(hw: Hardware) -> Hardware {
        devices::offering_cmma(
            hw,
            [MmaConfig {
                a_type: F16,
                b_type: F16,
                cd_type: F32,
                m: 16,
                n: 16,
                k: 16,
            }],
        )
    }

    /// A key over an `f16` `m × k @ k × n` product of `batch` batches, row-major.
    fn key(batch: usize, m: usize, n: usize, k: usize) -> MatmulTuneKey {
        MatmulTuneKey::new(
            F16,
            k,
            n,
            m,
            batch,
            OperandKey::float(Some(K), MatmulBatching::new(&[batch])),
            OperandKey::float(Some(N), MatmulBatching::new(&[batch])),
            LineAlignment::MAX,
        )
    }

    /// A key over an `f16` product of `batch` batches of `m` rows against a `k × n` rhs whose
    /// buffer runs along `rhs`.
    fn rows_key(batch: usize, m: usize, n: usize, k: usize, rhs: Dimension) -> MatmulTuneKey {
        MatmulTuneKey::new(
            F16,
            k,
            n,
            m,
            batch,
            OperandKey::float(Some(K), MatmulBatching::new(&[batch])),
            OperandKey::float(Some(rhs), MatmulBatching::Shared),
            LineAlignment::MAX,
        )
    }

    #[test]
    fn a_candidate_per_setting_the_default_first() {
        let hw = offering(devices::strix_halo());
        let listed: Vec<_> = MatmulRoutineCandidate::list(CubeStagedMatmulRoutine, &hw)
            .iter()
            .map(|candidate| *candidate.settings())
            .collect();
        assert_eq!(listed, CubeStagedMatmulRoutine::settings(&hw));
        let listed: Vec<_> = MatmulRoutineCandidate::list(PlaneShuffleMatmulRoutine, &hw)
            .iter()
            .map(|candidate| *candidate.settings())
            .collect();
        assert_eq!(listed, PlaneShuffleMatmulRoutine::settings(&hw));
    }

    /// A col rhs is read where it lies, so the key that names one prepares the launch its
    /// tensors will: the cube routine's cmma fragment and the unit routine's register block both
    /// bind it in its buffer's order, in vectors along `K`.
    #[test]
    fn a_col_rhs_key_prepares_the_launch_its_tensors_will() {
        let col = MatmulTuneKey::new(
            F16,
            256,
            256,
            256,
            1,
            OperandKey::float(Some(K), MatmulBatching::Shared),
            OperandKey::float(Some(K), MatmulBatching::Shared),
            LineAlignment::MAX,
        );
        let hw = offering(devices::strix_halo());
        let cube = MatmulRoutineCandidate::list(CubeStagedMatmulRoutine, &hw).swap_remove(0);
        let prepared = cube.prepared(&col).expect("runs here");
        let in_buffer_order = prepared.blueprint();
        assert_eq!(
            in_buffer_order.microkernel.orders().rhs,
            BindingOrder::InBufferOrder
        );
        assert!(in_buffer_order.widths.rhs > 1);

        let unit = MatmulRoutineCandidate::list(UnitRegistersMatmulRoutine, &hw).swap_remove(0);
        let prepared = unit.prepared(&col).expect("runs here");
        let merged = prepared.blueprint();
        assert_eq!(merged.microkernel.orders().rhs, BindingOrder::InBufferOrder);
        assert!(merged.widths.rhs > 1);
    }

    /// On devices a dev machine cannot show: the unit routine, the family's floor, prepares
    /// everywhere. A CPU holds fewer units a cube than one cube routine's cube of planes, so there
    /// the cube routine declines, and planes of no single width hold no fragment.
    #[test]
    fn every_device_keeps_the_floor() {
        let key = key(1, 2048, 2048, 2048);
        for hw in [
            offering(devices::rdna_range()),
            offering(devices::cdna_wave64()),
            devices::wgpu_no_subgroups(),
            devices::cpu_12(),
        ] {
            for unit in MatmulRoutineCandidate::list(UnitRegistersMatmulRoutine, &hw) {
                assert!(unit.prepared(&key).is_some(), "{}", unit.settings());
            }
        }
        let cpu = MatmulRoutineCandidate::list(CubeStagedMatmulRoutine, &devices::cpu_12())
            .swap_remove(0);
        assert!(cpu.prepared(&key).is_none());
        let rdna = offering(devices::rdna_range());
        let lead = MatmulRoutineCandidate::list(CubeStagedMatmulRoutine, &rdna).swap_remove(0);
        assert!(lead.prepared(&key).is_none());
    }

    /// A batched key prepares a batched launch: the batch is distributed to cubes, not dropped.
    #[test]
    fn a_batched_key_distributes_its_batch() {
        let problem = MatmulRoutineProblem::from(&key(8, 256, 256, 256).shape());
        assert_eq!(problem.batches, [8]);
        let hw = offering(devices::strix_halo());
        let lead = MatmulRoutineCandidate::list(CubeStagedMatmulRoutine, &hw).swap_remove(0);
        let single = lead.prepared(&key(1, 256, 256, 256)).expect("runs here");
        let batched = lead.prepared(&key(8, 256, 256, 256)).expect("runs here");
        assert_ne!(
            single.blueprint().partitioning,
            batched.blueprint().partitioning
        );
    }

    /// A key's batches are read as rows against one rhs, as the whole-rows tensors merge an
    /// lhs's leading dims.
    #[test]
    fn a_keys_batches_are_read_as_rows() {
        let plane = MatmulRoutineCandidate::list(PlaneShuffleMatmulRoutine, &devices::strix_halo())
            .swap_remove(0);
        let prepared = plane
            .prepared(&rows_key(2, 4, 2048, 2048, K))
            .expect("eight rows against a col rhs run here");
        assert_eq!(prepared.blueprint().microkernel.rows, 8);
    }

    /// A shuffle routine prepares no launch for a packed rhs, which a float setting does not read,
    /// for more rows than a work item holds, or on a device that commits to no plane width.
    #[test]
    fn a_shuffle_prepares_nothing_it_cannot_run() {
        use crate::kernels::select::problem::OperandKind;
        use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q4S)
            .with_levels([BlockScale::per_block([32, 1], ScaleDtype::F16)])
            .with_store(QuantStore::PackedU32(1));
        let packed = MatmulTuneKey::new(
            F16,
            2048,
            2048,
            1,
            1,
            OperandKey::float(Some(K), MatmulBatching::Shared),
            OperandKey {
                kind: OperandKind::Quantized(scheme),
                ..OperandKey::float(Some(K), MatmulBatching::Shared)
            },
            LineAlignment::MAX,
        );
        let cases = [
            (devices::strix_halo(), packed),
            (devices::strix_halo(), rows_key(1, 16, 2048, 2048, K)),
            (devices::wgpu_no_subgroups(), rows_key(1, 1, 2048, 2048, K)),
        ];
        for (hw, key) in cases {
            for plane in MatmulRoutineCandidate::list(PlaneShuffleMatmulRoutine, &hw) {
                assert!(plane.prepared(&key).is_none(), "{}", plane.settings());
            }
            for cube in MatmulRoutineCandidate::list(CubeShuffleMatmulRoutine, &hw) {
                assert!(cube.prepared(&key).is_none(), "{}", cube.settings());
            }
        }
    }

    /// Calls sharing a float key bind at the same vector widths and admit the same float routines
    /// across target devices, including odd/prime/aligned extents, unit widths, col-major lhs,
    /// pitched strides, and unaligned start offsets.
    #[test]
    fn key_preserves_vector_widths_and_admission_across_float_routines() {
        use crate::kernels::select::problem::OperandKind;
        use crate::kernels::{
            CubeStagedFillerMatmulRoutine, CubeStagedTmaStoredMatmulRoutine,
            HypercubeLastArrivalMatmulRoutine, create_key,
        };
        use cubecl::tile::layout::ElemAlignment;
        use cubecl::zspace::metadata::Metadata;
        use cubek_microkernel::matmul::{MatmulLayout, MatmulOperand, MatmulOperands};

        fn check_routine<R, M, SM>(
            hw: &Hardware,
            key: &MatmulTuneKey,
            actual: &MatmulRoutineProblem,
            label: &str,
        ) where
            R: Routine<
                    Problem = MatmulRoutineProblem,
                    Microkernel = M,
                    Blueprint = MatmulBlueprint<M, SM>,
                > + Copy
                + Default,
            R::Settings: core::fmt::Display,
            M: MatmulMicrokernel,
        {
            for candidate in MatmulRoutineCandidate::list(R::default(), hw) {
                let keyed = candidate.prepared(key);
                let real = R::prepare(hw, actual, candidate.settings()).ok();
                assert_eq!(
                    keyed.is_some(),
                    real.is_some(),
                    "{label} / {} admission mismatch: key={key:?}",
                    candidate.settings()
                );
                if let (Some(keyed), Some((real_bp, _))) = (keyed, real) {
                    assert_eq!(
                        keyed.blueprint().widths,
                        real_bp.widths,
                        "{label} / {} width mismatch: key={key:?}",
                        candidate.settings()
                    );
                }
            }
        }

        let devices_to_check = [
            ("strix_halo", offering(devices::strix_halo())),
            ("h100", devices::h100()),
            ("m2_pro", devices::m2_pro()),
            ("rdna_range", offering(devices::rdna_range())),
            ("cdna_wave64", offering(devices::cdna_wave64())),
            ("wgpu_no_subgroups", devices::wgpu_no_subgroups()),
            ("cpu_12", devices::cpu_12()),
        ];
        // Cases of (m, n, k, lhs_col, rhs_col, lhs_pitch_pad, start_bytes, out_start_bytes).
        let cases = [
            (4, 513, 129, false, true, 0, 0u64, 0u64, "odd n & k"),
            (4, 514, 130, false, true, 0, 0u64, 0u64, "2-aligned n & k"),
            (4, 516, 132, false, true, 0, 0u64, 0u64, "4-aligned n & k"),
            (4, 520, 136, false, true, 0, 0u64, 0u64, "8-aligned n & k"),
            (4, 640, 256, false, true, 0, 0u64, 0u64, "64-aligned n & k"),
            (4, 1, 128, false, false, 0, 0u64, 0u64, "unit n=1"),
            (4, 2, 128, false, false, 0, 0u64, 0u64, "n=2"),
            (
                3,
                256,
                256,
                true,
                false,
                0,
                0u64,
                0u64,
                "col-major lhs odd m=3",
            ),
            (
                64,
                64,
                64,
                false,
                false,
                4,
                0u64,
                0u64,
                "pitched lhs row stride",
            ),
            (
                64,
                256,
                256,
                false,
                true,
                0,
                2u64,
                0u64,
                "unaligned start_bytes=2",
            ),
            (
                64,
                256,
                256,
                false,
                true,
                0,
                16u64,
                0u64,
                "16B-aligned start_bytes=16",
            ),
            (
                64,
                64,
                256,
                false,
                false,
                0,
                0u64,
                2u64,
                "unaligned destination start_bytes=2",
            ),
            (
                256,
                64,
                1,
                true,
                false,
                0,
                2u64,
                0u64,
                "extent-1 col lhs start_bytes=2",
            ),
            (
                64,
                1,
                256,
                false,
                true,
                0,
                2u64,
                0u64,
                "extent-1 col rhs start_bytes=2",
            ),
        ];
        for (m, n, k, lhs_col, rhs_col, lhs_pitch_pad, start_bytes, out_start, case_label) in cases
        {
            let lhs_meta = match lhs_col {
                true => Metadata::new([m, k], vec![1, m + lhs_pitch_pad]),
                false => Metadata::new([m, k], vec![k + lhs_pitch_pad, 1]),
            };
            let rhs_meta = match rhs_col {
                true => Metadata::new([k, n], vec![1, k]),
                false => Metadata::new([k, n], vec![n, 1]),
            };
            let out_alignment = (out_start != 0).then(|| {
                LineAlignment::of(
                    ElemAlignment::dense_rows(n),
                    ElemAlignment::at_start(out_start, F16.size()),
                )
            });
            let key = match (start_bytes, out_alignment) {
                (0, None) => create_key(
                    F16,
                    (&lhs_meta, OperandKind::Float),
                    (&rhs_meta, OperandKind::Float),
                ),
                _ => MatmulTuneKey::of(
                    F16,
                    (&lhs_meta, OperandKind::Float, F16, start_bytes),
                    (&rhs_meta, OperandKind::Float, F16, start_bytes),
                    out_alignment,
                ),
            };
            let lhs_layout = MatmulLayout::new(&lhs_meta, MatmulOperand::Lhs);
            let rhs_layout = MatmulLayout::new(&rhs_meta, MatmulOperand::Rhs);
            let mut actual = MatmulRoutineProblem::dense(m, n, k, F16)
                .laid(MatmulOperand::Lhs, lhs_layout)
                .laid(MatmulOperand::Rhs, rhs_layout);
            actual.elem_alignments = MatmulOperands {
                lhs: ElemAlignment::new(lhs_meta.shape(), lhs_meta.strides()),
                rhs: ElemAlignment::new(rhs_meta.shape(), rhs_meta.strides()),
                out: actual.elem_alignments.out,
            };
            actual.buffer_alignments = MatmulOperands {
                lhs: lhs_layout.buffer_alignment(lhs_meta.shape(), lhs_meta.strides()),
                rhs: rhs_layout.buffer_alignment(rhs_meta.shape(), rhs_meta.strides()),
                out: actual.buffer_alignments.out,
            };
            actual.start_bytes = MatmulOperands {
                lhs: start_bytes,
                rhs: start_bytes,
                out: out_start,
            };
            for (dev_name, hw) in &devices_to_check {
                let label = format!("{dev_name} / {case_label}");
                check_routine::<UnitRegistersMatmulRoutine, _, _>(hw, &key, &actual, &label);
                check_routine::<PlaneShuffleMatmulRoutine, _, _>(hw, &key, &actual, &label);
                check_routine::<CubeShuffleMatmulRoutine, _, _>(hw, &key, &actual, &label);
                check_routine::<CubeStagedMatmulRoutine, _, _>(hw, &key, &actual, &label);
                check_routine::<CubeStagedFillerMatmulRoutine, _, _>(hw, &key, &actual, &label);
                check_routine::<CubeStagedTmaStoredMatmulRoutine, _, _>(hw, &key, &actual, &label);
                check_routine::<HypercubeLastArrivalMatmulRoutine, _, _>(hw, &key, &actual, &label);
            }
        }
    }
}
