//! A routine at one of the settings it lists for a packed input ([`MatmulPackedCandidate`]), as a
//! caller that measures the routines lists and launches it.

use crate::kernels::plan::{Decoded, MatmulCall};
use crate::kernels::tensor::{PlainTensor, StoredRead};
use crate::kernels::{
    CubeShuffleMatmulRoutineSettings, CubeStagedFillerMatmulRoutineSettings,
    CubeStagedMatmulRoutineSettings, HypercubeLastArrivalMatmulRoutineSettings, ListedFor,
    MatmulBlueprint, MatmulRoutine, MatmulRoutinePrepared, MatmulRoutineProblem, MatmulTensors,
    MatmulTuneKey, PlaneShuffleMatmulRoutineSettings,
};
use cubecl::std::tensor::TensorHandle;
use cubek_microkernel::matmul::MatmulMicrokernel;
use cubek_microkernel::matmul::cube::CubeShufflePlaneSettings;
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::routine::{EstimatedProblem, Routine};

/// What a packed setting contracts on: the one thing of it a caller ordering packed candidates
/// for a key reads.
pub trait PackedContraction {
    /// Whether it contracts on matrix instructions, whose fragments take several of the product's
    /// rows at once, rather than in its units' registers a row at a time.
    fn on_matrix_instructions(&self) -> bool;
}

impl PackedContraction for PlaneShuffleMatmulRoutineSettings {
    fn on_matrix_instructions(&self) -> bool {
        false
    }
}

impl PackedContraction for CubeShuffleMatmulRoutineSettings {
    fn on_matrix_instructions(&self) -> bool {
        matches!(
            self.microkernel.plane,
            CubeShufflePlaneSettings::Fragment(_)
        )
    }
}

impl PackedContraction for CubeStagedMatmulRoutineSettings {
    fn on_matrix_instructions(&self) -> bool {
        true
    }
}

impl PackedContraction for CubeStagedFillerMatmulRoutineSettings {
    fn on_matrix_instructions(&self) -> bool {
        true
    }
}

impl PackedContraction for HypercubeLastArrivalMatmulRoutineSettings {
    fn on_matrix_instructions(&self) -> bool {
        true
    }
}

/// One routine at one of the settings it lists for a packed input, reading the packed inputs as
/// stored, on the device it was listed for. A packed routine's launch reads how a packed input is
/// stored and how its device loads it: a key states the first, its scheme, layout, tile words and
/// strips, and the device the second, so a packed key's launch is prepared from the key on the
/// device the candidate was listed for ([`estimate`](Self::estimate)).
#[derive(Debug, Clone)]
pub struct MatmulPackedCandidate<R: Routine> {
    routine: R,
    settings: R::Settings,
    hw: Hardware,
}

impl<R: Routine> MatmulPackedCandidate<R> {
    /// The setting this candidate launches the routine at, which names it.
    pub fn settings(&self) -> &R::Settings {
        &self.settings
    }
}

impl<R: Routine<Problem = MatmulRoutineProblem>> MatmulPackedCandidate<R> {
    /// The estimate of the launch this candidate prepares for the packed problem `key` describes
    /// ([`MatmulTuneKey::packed_problem`]), its demand the problem's: what a caller that measures
    /// the routines places the candidate by before timing it. `None` for a float key, a packed
    /// input no read takes as the key states it, or a problem the routine declines.
    pub fn estimate(&self, key: &MatmulTuneKey) -> Option<KernelEstimate> {
        let problem = key.packed_problem(&self.hw)?;
        let (blueprint, grid) = R::prepare(&self.hw, &problem, &self.settings).ok()?;
        let mut estimate = KernelEstimate::from(&grid);
        R::estimate(&problem, &blueprint, &grid, &mut estimate);
        estimate.demand = Some(problem.demand());
        Some(estimate)
    }

    /// The launch this candidate prepares for the packed problem `key` describes
    /// ([`MatmulTuneKey::packed_problem`]), or `None` for a float key, a packed input no read
    /// takes as the key states it, or a problem the routine declines.
    pub fn prepared<M: MatmulMicrokernel, SM>(
        &self,
        key: &MatmulTuneKey,
    ) -> Option<MatmulRoutinePrepared<M, SM>>
    where
        R: Routine<
                Problem = MatmulRoutineProblem,
                Microkernel = M,
                Blueprint = MatmulBlueprint<M, SM>,
            >,
    {
        let problem = key.packed_problem(&self.hw)?;
        let (blueprint, grid) = R::prepare(&self.hw, &problem, &self.settings).ok()?;
        Some(MatmulRoutinePrepared::new(blueprint, grid.launch.cube_dim))
    }
}

impl<R: Routine + Copy> MatmulPackedCandidate<R> {
    /// `routine` at each of `settings` on `hw`, in their order.
    pub fn of(
        routine: R,
        settings: impl IntoIterator<Item = R::Settings>,
        hw: &Hardware,
    ) -> Vec<Self> {
        settings
            .into_iter()
            .map(|settings| Self {
                routine,
                settings,
                hw: hw.clone(),
            })
            .collect()
    }

    /// The routine this candidate launches.
    pub fn routine(&self) -> R {
        self.routine
    }

    /// `call`'s product by this candidate's routine at its setting, reading the packed inputs as
    /// stored, or the reason it did not run: into its destination
    /// ([`MatmulRoutine::launch_into`]) or into an output the launch allocates, written in the
    /// call's element.
    ///
    /// # Errors
    ///
    /// Two float inputs, which the packed settings are not listed for, before compiling anything,
    /// what [`MatmulTensors::written_in`] declines, and why the routine cannot run the product at
    /// this setting.
    pub fn launch<M: MatmulMicrokernel, SM>(&self, call: MatmulCall) -> Result<TensorHandle, String>
    where
        R: MatmulRoutine<M, SM>,
    {
        ListedFor::Packed
            .admits(call.product())
            .map_err(|decline| format!("{decline:?}"))?;
        let settings = &self.settings;
        let (lhs, rhs) = (call.lhs.tensor, call.rhs.tensor);
        let launched = match call.destination {
            Some(destination) => self
                .routine
                .launch_into(
                    &self.hw,
                    &call.client,
                    lhs,
                    rhs,
                    PlainTensor::of_handle(destination.clone()),
                    settings,
                )
                .map(|()| destination),
            None => {
                MatmulTensors::written_in(&call.client, lhs, rhs, call.out).and_then(|tensors| {
                    let (blueprint, grid) = R::prepare(&self.hw, &tensors.problem(), settings)?;
                    self.routine
                        .dispatch_into_buffer(&tensors, blueprint, grid)?;
                    Ok(tensors
                        .into_out()
                        .expect("a launch allocating its output hands it back"))
                })
            }
        };
        launched.map_err(|why| format!("{settings} does not serve this problem: {why:?}"))
    }

    /// [`launch`](Self::launch) with a packed lhs decoded first, the rhs still read as stored: a
    /// packed activation beside a weight no routine reads it beside (an MXFP8 activation's blocks
    /// of 32 beside an NVFP4 weight's 16), or beside one a routine reads it beside slower than the
    /// weight alone, contracted as fast as the weight alone allows. An activation is a few rows
    /// against the weight's many, so decoding it costs little of a product that streams the
    /// weight; decoding the weight instead, as a floor decoding every packed input does, rewrites
    /// the weight on every call.
    ///
    /// # Errors
    ///
    /// A float lhs, which the candidate as stored serves; and every error of
    /// [`launch`](Self::launch).
    pub fn launch_activation_decoded<M: MatmulMicrokernel, SM>(
        &self,
        call: MatmulCall,
    ) -> Result<TensorHandle, String>
    where
        R: MatmulRoutine<M, SM>,
    {
        if call.lhs.tensor.read() == StoredRead::Float {
            return Err("the lhs is float: the candidate reading it as stored serves it".into());
        }
        let lhs = Decoded
            .input(&call, &call.lhs)
            .map_err(|why| why.to_string())?;
        self.launch(MatmulCall { lhs, ..call })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::select::problem::OperandKind;
    use crate::kernels::{MatmulBatching, OperandKey, OperandLayout, PlaneShuffleMatmulRoutine};
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::quant::scheme::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
    use cubek_std::devices;
    use cubek_std::layout::ColumnRoles;
    use cubek_std::matmul_dimensions::{K, N};

    const F16: ElemType = ElemType::Float(FloatKind::F16);

    fn packed_key() -> MatmulTuneKey {
        let scheme = QuantScheme::default()
            .with_value(QuantValue::E2M1)
            .with_store(QuantStore::PackedU32(1))
            .with_levels([
                BlockScale::per_block([16, 1], ScaleDtype::UE4M3),
                BlockScale::per_tensor(ScaleDtype::F32),
            ]);
        MatmulTuneKey::new(
            F16,
            4096,
            4096,
            1,
            1,
            OperandKey::float(Some(K), MatmulBatching::Shared),
            OperandKey {
                kind: OperandKind::Quantized(scheme),
                layout: OperandLayout::Along(K),
                batching: MatmulBatching::Shared,
                roles: ColumnRoles::Single,
                line_alignment: cubek_std::tune_key::LineAlignment::MAX,
            },
            cubek_std::tune_key::LineAlignment::MAX,
        )
    }

    #[test]
    fn prepared_returns_none_for_float_key() {
        let hw = devices::strix_halo();
        let candidate = MatmulPackedCandidate::of(
            PlaneShuffleMatmulRoutine,
            PlaneShuffleMatmulRoutine::packed_settings(),
            &hw,
        )
        .swap_remove(0);
        let float_key = MatmulTuneKey::new(
            F16,
            4096,
            4096,
            1,
            1,
            OperandKey::float(Some(K), MatmulBatching::Shared),
            OperandKey::float(Some(N), MatmulBatching::Shared),
            cubek_std::tune_key::LineAlignment::MAX,
        );
        assert!(candidate.prepared(&float_key).is_none());
    }

    #[test]
    fn prepared_returns_some_for_supported_packed_key() {
        let hw = devices::strix_halo();
        let candidate = MatmulPackedCandidate::of(
            PlaneShuffleMatmulRoutine,
            PlaneShuffleMatmulRoutine::packed_settings(),
            &hw,
        )
        .swap_remove(0);
        assert!(candidate.prepared(&packed_key()).is_some());
    }

    #[test]
    fn prepared_returns_none_when_routine_declines() {
        let hw = devices::wgpu_no_subgroups();
        let candidate = MatmulPackedCandidate::of(
            PlaneShuffleMatmulRoutine,
            PlaneShuffleMatmulRoutine::packed_settings(),
            &hw,
        )
        .swap_remove(0);
        assert!(candidate.prepared(&packed_key()).is_none());
    }

    /// Packed products keyed through `create_key` preserve routine admission across non-power-of-two
    /// `k` and `n` shapes on every target device.
    #[test]
    fn key_preserves_packed_admission_across_extents() {
        use crate::kernels::{
            CubeShuffleMatmulRoutine, CubeStagedMatmulRoutine, HypercubeLastArrivalMatmulRoutine,
            create_key,
        };
        use cubecl::zspace::metadata::Metadata;
        use cubek_microkernel::matmul::MatmulOperands;

        let scheme = QuantScheme::default()
            .with_value(QuantValue::E2M1)
            .with_store(QuantStore::PackedU32(1))
            .with_levels([
                BlockScale::per_block([16, 1], ScaleDtype::UE4M3),
                BlockScale::per_tensor(ScaleDtype::F32),
            ]);
        let devices_to_check = [
            ("strix_halo", devices::strix_halo()),
            ("h100", devices::h100()),
            ("rtx_pro_6000", devices::rtx_pro_6000()),
            ("cdna_wave64", devices::cdna_wave64()),
            ("m2_pro", devices::m2_pro()),
        ];
        for (m, k, n) in [
            (1, 160, 48),
            (1, 1536, 320),
            (4, 3072, 5120),
            (64, 5120, 5120),
            (64, 5184, 2560),
            (64, 6144, 6144),
        ] {
            let lhs = Metadata::new([m, k], vec![k, 1]);
            let rhs = Metadata::new([k, n], vec![1, k / 8]);
            let key = create_key(
                F16,
                (&lhs, OperandKind::Float),
                (&rhs, OperandKind::Quantized(scheme)),
            );
            for (dev_name, hw) in &devices_to_check {
                let Some(key_problem) = key.packed_problem(hw) else {
                    continue;
                };
                let rhs_packing = key.shape().rhs.packing([K, N], hw).flatten();
                let actual = MatmulRoutineProblem::packed(
                    m,
                    n,
                    k,
                    F16,
                    MatmulOperands {
                        lhs: None,
                        rhs: rhs_packing,
                        out: None,
                    },
                );
                for settings in PlaneShuffleMatmulRoutine::packed_settings() {
                    assert_eq!(
                        PlaneShuffleMatmulRoutine::prepare(hw, &key_problem, &settings).is_ok(),
                        PlaneShuffleMatmulRoutine::prepare(hw, &actual, &settings).is_ok(),
                        "{dev_name} ({m},{k},{n}) plane-shuffle {settings}"
                    );
                }
                for settings in CubeShuffleMatmulRoutine::packed_settings(hw) {
                    assert_eq!(
                        CubeShuffleMatmulRoutine::prepare(hw, &key_problem, &settings).is_ok(),
                        CubeShuffleMatmulRoutine::prepare(hw, &actual, &settings).is_ok(),
                        "{dev_name} ({m},{k},{n}) cube-shuffle {settings}"
                    );
                }
                for settings in CubeStagedMatmulRoutine.packed_settings(hw) {
                    assert_eq!(
                        CubeStagedMatmulRoutine::prepare(hw, &key_problem, &settings).is_ok(),
                        CubeStagedMatmulRoutine::prepare(hw, &actual, &settings).is_ok(),
                        "{dev_name} ({m},{k},{n}) cube-staged {settings}"
                    );
                }
                for settings in HypercubeLastArrivalMatmulRoutine.packed_settings(hw) {
                    assert_eq!(
                        HypercubeLastArrivalMatmulRoutine::prepare(hw, &key_problem, &settings)
                            .is_ok(),
                        HypercubeLastArrivalMatmulRoutine::prepare(hw, &actual, &settings).is_ok(),
                        "{dev_name} ({m},{k},{n}) hypercube {settings}"
                    );
                }
            }
        }
    }
}
