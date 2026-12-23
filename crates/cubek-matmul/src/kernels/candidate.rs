//! Unified non-generic [`MatmulCandidate`] for external autotuners and benchmarks.

use crate::kernels::executor::decode_operand;
use crate::kernels::prepared::MatmulSettingLauncher;
use crate::kernels::tensor::{StoredRead, StoredTensor};
use crate::kernels::{
    CandidateGroup, CubeShuffleMatmulRoutine, CubeStagedFillerMatmulRoutine,
    CubeStagedMatmulRoutine, CubeStagedTmaStoredMatmulRoutine, CubeStagedWgmmaMatmulRoutine,
    HypercubeLastArrivalMatmulRoutine, HypercubeShuffleLastArrivalMatmulRoutine, MatmulKey,
    MatmulPrepared, MatmulRace, MatmulRoutineProblem, MatmulRoutineSettings, MatmulSink,
    MatmulSinkOutput, MatmulTensors, MatmulWorkspace, OperandKey, PlaneShuffleMatmulRoutine,
    TensorDequantizer, UnitRegistersMatmulRoutine, UnitWholeKMatmulRoutine,
};
use cubecl::tile::launch::Decline;
use cubek_microkernel::matmul::MatmulOperand;
use cubek_std::Hardware;
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_std::microkernel::KernelEstimate;
use cubek_std::routine::Routine;

/// Declined by [`MatmulCandidate::launch_activation_decoded`] when `lhs` is already float or `rhs`
/// is float (so decoding `lhs` would leave a float product that a packed candidate cannot run).
const ACTIVATION_DECODE_UNNECESSARY: Decline = Decline::InputUnserved {
    why: "activation-decoded packed launch requires a packed lhs beside a packed rhs",
};

/// Refused by [`MatmulCandidate::admit`] when [`MatmulKey::to_problem`] answers none.
pub const MATMUL_KEY_UNREAD: Decline = Decline::FormatUnserved {
    why: "the device has no reading for this layout or scheme beside a packed input",
};

/// Non-generic candidate unifying float and packed matmul routines for autotuning.
///
/// Every candidate carries its target [`Hardware`], its [`MatmulRoutineSettings`], and the
/// [`CandidateGroup`] (`Float`, `Packed`, or `Either`) it was listed for.
#[derive(Clone, Debug)]
pub struct MatmulCandidate {
    hw: Hardware,
    settings: MatmulRoutineSettings,
    group: CandidateGroup,
}

impl MatmulCandidate {
    /// Constructs a candidate for one routine setting on `hw` serving `group`.
    pub fn from_settings(
        hw: Hardware,
        settings: MatmulRoutineSettings,
        group: CandidateGroup,
    ) -> Self {
        Self {
            hw,
            settings,
            group,
        }
    }

    /// Lists every float and packed matmul candidate worth measuring on `hw`, merging duplicates
    /// that appear in both lists under [`CandidateGroup::Either`].
    pub fn list(hw: &Hardware) -> Vec<Self> {
        let mut float = Vec::new();
        float.extend(
            UnitRegistersMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        float.extend(
            UnitWholeKMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        float.extend(
            PlaneShuffleMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        float.extend(
            CubeShuffleMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        float.extend(
            CubeStagedMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        float.extend(
            CubeStagedFillerMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        float.extend(
            CubeStagedTmaStoredMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        float.extend(
            CubeStagedWgmmaMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        float.extend(
            HypercubeLastArrivalMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );

        let mut packed = Vec::new();
        packed.extend(
            PlaneShuffleMatmulRoutine::packed_settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        packed.extend(
            CubeShuffleMatmulRoutine::packed_settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        packed.extend(
            CubeStagedMatmulRoutine::packed_settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        packed.extend(
            CubeStagedMatmulRoutine::block_scaled_settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        packed.extend(
            CubeStagedFillerMatmulRoutine::packed_settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        packed.extend(
            CubeStagedTmaStoredMatmulRoutine::block_scaled_settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        packed.extend(
            HypercubeLastArrivalMatmulRoutine::packed_settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        packed.extend(
            HypercubeLastArrivalMatmulRoutine::block_scaled_settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        packed.extend(
            HypercubeShuffleLastArrivalMatmulRoutine::packed_settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );

        Self::merge_groups(hw, float, packed)
    }

    /// Lists the candidates competing in `race` on `hw`.
    pub fn list_for(hw: &Hardware, race: MatmulRace) -> Vec<Self> {
        match race {
            MatmulRace::FewRows => Self::list_few_rows(hw),
            MatmulRace::ManyRows => Self::list_many_rows(hw),
            MatmulRace::BlockScaled => Self::list_block_scaled(hw),
            MatmulRace::FewRowsBlockScaled => Self::list_few_rows_block_scaled(hw),
        }
    }

    /// Routine settings this candidate runs.
    pub fn settings(&self) -> MatmulRoutineSettings {
        self.settings
    }

    /// Input kinds this candidate is listed for.
    pub fn group(&self) -> CandidateGroup {
        self.group
    }

    /// Human-readable candidate name (matches `settings.to_string()`).
    pub fn name(&self) -> String {
        self.settings.to_string()
    }

    /// Pure preparation for `key`, or the first reason this candidate refuses it.
    ///
    /// # Guarantees
    ///
    /// - Touches no GPU handle and performs no allocations on the device.
    ///
    /// # Errors
    ///
    /// The [`CandidateGroup`]'s refusal of the key's operand kinds, else
    /// [`MATMUL_KEY_UNREAD`], else the routine's [`Decline`].
    pub fn admit(&self, key: &MatmulKey) -> Result<MatmulPrepared, Decline> {
        self.admit_problem(key).map(|(_, prepared)| prepared)
    }

    /// [`admit`](Self::admit) without its reason.
    pub fn prepare(&self, key: &MatmulKey) -> Option<MatmulPrepared> {
        self.admit(key).ok()
    }

    /// Whether this candidate takes `key` once its packed lhs is decoded to the output's element:
    /// the case [`launch_activation_decoded`](Self::launch_activation_decoded) asks, on the
    /// workspace that launch attaches.
    ///
    /// # Errors
    ///
    /// That launch's refusal unless both inputs are packed under block scales, else
    /// [`admit`](Self::admit)'s of the decoded key.
    pub fn admit_activation_decoded(&self, key: &MatmulKey) -> Result<MatmulPrepared, Decline> {
        let lhs = key.lhs.packing([M, K], &self.hw);
        let rhs = key.rhs.packing([K, N], &self.hw);
        if !matches!((lhs, rhs), (Some(Some(_)), Some(Some(_)))) {
            return Err(ACTIVATION_DECODE_UNNECESSARY);
        }
        let mut decoded = key.clone();
        decoded.elements.lhs = key.elements.out;
        decoded.lhs = OperandKey::float(Some(K), key.lhs.batching);
        decoded.has_workspace = true;
        self.admit(&decoded)
    }

    /// Cost estimate for `key`, returning `None` if this candidate declines `key`.
    pub fn estimate(&self, key: &MatmulKey) -> Option<KernelEstimate> {
        let (problem, prepared) = self.admit_problem(key).ok()?;
        Some(prepared.estimate(&problem))
    }

    /// Prepares and launches this candidate on `tensors`, returning structured [`Decline`] errors.
    ///
    /// # Assumptions
    ///
    /// - `tensors` lives on a client matching this candidate's [`Hardware`].
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if this candidate's [`CandidateGroup`] does not admit the operands'
    /// kind or if the underlying routine declines or fails descriptor binding.
    pub fn launch(&self, tensors: &MatmulTensors) -> Result<(), Decline> {
        self.group.admits(tensors.is_packed())?;
        MatmulSettingLauncher::launch(&self.hw, tensors, self.settings)
    }

    /// Prepares this candidate for a caller-bound sink over `tensors`.
    ///
    /// # Assumptions
    ///
    /// - `tensors` lives on a client matching this candidate's [`Hardware`].
    ///
    /// # Errors
    ///
    /// As [`launch`](Self::launch).
    pub fn prepare_sink(
        &self,
        tensors: MatmulTensors<MatmulSinkOutput>,
    ) -> Result<MatmulSink, Decline> {
        self.group.admits(tensors.is_packed())?;
        MatmulSink::prepare(&self.hw, tensors, self.settings)
    }

    /// Decodes a packed `lhs` first and launches this packed candidate against the remaining
    /// packed `rhs`.
    ///
    /// # Assumptions
    ///
    /// - `tensors` lives on a client matching this candidate's [`Hardware`].
    ///
    /// # Guarantees
    ///
    /// - Checks both operands before decoding so a non-packed `lhs` or `rhs` (including float or
    ///   contraction-constant scaled FP8) declines immediately without launching a wasted GPU
    ///   decode kernel.
    /// - When `tensors` carries no workspace and this candidate's setting is a workspace-backed
    ///   routine that admits the decoded `float × packed` problem, sizes and attaches a
    ///   [`MatmulWorkspace`] against the decoded problem before launching.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if either operand is not packed under block scales, if decoding `lhs`
    /// fails, or if the underlying packed routine declines the decoded tensors.
    pub fn launch_activation_decoded(
        &self,
        tensors: &MatmulTensors,
        dequantizer: &dyn TensorDequantizer,
    ) -> Result<(), Decline> {
        if !matches!(tensors.lhs().read(), StoredRead::Blocks(_))
            || !matches!(tensors.rhs().read(), StoredRead::Blocks(_))
        {
            return Err(ACTIVATION_DECODE_UNNECESSARY);
        }
        self.group.admits(true)?;
        let out_elem = tensors.out().elem();
        let decoded_lhs = decode_operand(
            &self.hw,
            tensors.client(),
            tensors.lhs(),
            out_elem,
            MatmulOperand::Lhs,
            dequantizer,
        )?;
        let rows_kind = MatmulSettingLauncher::rows_kind(self.settings);
        let mut decoded_tensors = tensors.with_lhs(StoredTensor::plain(decoded_lhs), rows_kind)?;
        let decoded_problem = decoded_tensors.problem();
        if let Some(required) =
            MatmulWorkspace::bytes_for_setting(&self.hw, &decoded_problem, self.settings)
        {
            let fits_existing = decoded_tensors
                .workspace()
                .is_some_and(|ws| ws.capacity().fits(required));
            if !fits_existing {
                let workspace = MatmulWorkspace::allocate(tensors.client(), required);
                decoded_tensors = decoded_tensors.with_workspace(workspace);
            }
        }
        MatmulSettingLauncher::launch(&self.hw, &decoded_tensors, self.settings)
    }
}

impl MatmulCandidate {
    fn admit_problem(
        &self,
        key: &MatmulKey,
    ) -> Result<(MatmulRoutineProblem, MatmulPrepared), Decline> {
        self.group.admits(key.is_packed())?;
        let problem = key.to_problem(&self.hw).ok_or(MATMUL_KEY_UNREAD)?;
        let prepared = MatmulSettingLauncher::prepare(&self.hw, &problem, self.settings)?;
        Ok((problem, prepared))
    }

    fn list_few_rows(hw: &Hardware) -> Vec<Self> {
        let mut float = Vec::new();
        float.extend(
            PlaneShuffleMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        float.extend(
            CubeShuffleMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        float.extend(
            UnitWholeKMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        float.extend(
            UnitRegistersMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );

        let mut packed = Vec::new();
        packed.extend(
            PlaneShuffleMatmulRoutine::packed_settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        packed.extend(
            CubeShuffleMatmulRoutine::packed_settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        packed.extend(
            HypercubeShuffleLastArrivalMatmulRoutine::packed_settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        packed.extend(
            CubeStagedMatmulRoutine::packed_one_step_settings()
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        packed.extend(
            HypercubeLastArrivalMatmulRoutine::packed_one_step_settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        Self::merge_groups(hw, float, packed)
    }

    fn list_many_rows(hw: &Hardware) -> Vec<Self> {
        let mut float = Vec::new();
        float.extend(
            CubeStagedMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        float.extend(
            CubeStagedFillerMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        float.extend(
            CubeStagedTmaStoredMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        float.extend(
            CubeStagedWgmmaMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        float.extend(
            HypercubeLastArrivalMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        float.extend(
            UnitRegistersMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );

        let mut packed = Vec::new();
        packed.extend(
            CubeStagedMatmulRoutine::packed_settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        packed.extend(
            CubeStagedFillerMatmulRoutine::packed_settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        packed.extend(
            HypercubeLastArrivalMatmulRoutine::packed_settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        Self::merge_groups(hw, float, packed)
    }

    fn list_block_scaled(hw: &Hardware) -> Vec<Self> {
        let mut packed = Vec::new();
        packed.extend(
            CubeStagedMatmulRoutine::block_scaled_settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        packed.extend(
            CubeStagedTmaStoredMatmulRoutine::block_scaled_settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        packed.extend(
            HypercubeLastArrivalMatmulRoutine::block_scaled_settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        Self::merge_groups(hw, Vec::new(), packed)
    }

    fn list_few_rows_block_scaled(hw: &Hardware) -> Vec<Self> {
        let mut candidates = Self::list_few_rows(hw);
        for candidate in Self::list_block_scaled(hw) {
            if !candidates.iter().any(|c| c.settings == candidate.settings) {
                candidates.push(candidate);
            }
        }
        candidates
    }

    fn merge_groups(
        hw: &Hardware,
        float: Vec<MatmulRoutineSettings>,
        packed: Vec<MatmulRoutineSettings>,
    ) -> Vec<Self> {
        let mut out: Vec<Self> = Vec::new();
        for settings in float {
            let group = match packed.contains(&settings) {
                true => CandidateGroup::Either,
                false => CandidateGroup::Float,
            };
            push_unique(&mut out, hw, settings, group);
        }
        for settings in packed {
            push_unique(&mut out, hw, settings, CandidateGroup::Packed);
        }
        out
    }
}

fn push_unique(
    out: &mut Vec<MatmulCandidate>,
    hw: &Hardware,
    settings: MatmulRoutineSettings,
    group: CandidateGroup,
) {
    if out.iter().any(|candidate| candidate.settings == settings) {
        return;
    }
    out.push(MatmulCandidate::from_settings(hw.clone(), settings, group));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elements::MatmulElements;
    use crate::kernels::{
        MatmulBatching, MatmulReading, OperandKey, OperandKind, OperandLayout, StartAlignment,
    };
    use cubecl::features::MmaConfig;
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_microkernel::matmul::MatmulDestination;
    use cubek_microkernel::matmul::cube::{
        CubeShuffleMatmulMicrokernel, CubeStagedMatmulMicrokernel,
    };
    use cubek_microkernel::matmul::plane::PlaneShuffleMatmulMicrokernel;
    use cubek_std::devices::{self, DescribedCard};
    use cubek_std::layout::ColumnRoles;
    use cubek_std::matmul_dimensions::{K, N};
    use cubek_std::tune_key::LineAlignment;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    fn offering_f16(hw: Hardware) -> Hardware {
        devices::offering_cmma(
            devices::without_matrix_instructions(hw),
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

    #[test]
    fn candidates_list_and_deduplicate_without_repeating_settings() {
        let hw = offering_f16(devices::strix_halo());
        let list = MatmulCandidate::list(&hw);
        assert!(!list.is_empty());
        for (i, candidate) in list.iter().enumerate() {
            assert!(
                !list[..i]
                    .iter()
                    .any(|other| other.settings() == candidate.settings()),
                "duplicate candidate setting: {}",
                candidate.name()
            );
        }
    }

    #[test]
    fn unit_registers_floor_prepares_on_every_device() {
        let key = MatmulKey {
            elements: MatmulElements::uniform(F16),
            m_count: 256,
            n_count: 256,
            k_count: 256,
            batch_count: 1,
            lhs: OperandKey {
                kind: OperandKind::Float,
                layout: OperandLayout::Along(K),
                batching: MatmulBatching::Shared,
                roles: ColumnRoles::Single,
                line_alignment: LineAlignment::MAX,
                start_alignment: StartAlignment::MAX,
            },
            rhs: OperandKey {
                kind: OperandKind::Float,
                layout: OperandLayout::Along(N),
                batching: MatmulBatching::Shared,
                roles: ColumnRoles::Single,
                line_alignment: LineAlignment::MAX,
                start_alignment: StartAlignment::MAX,
            },
            out_layout: OperandLayout::Along(N),
            out_alignment: LineAlignment::MAX,
            out_start_alignment: StartAlignment::MAX,
            destination: MatmulDestination::Buffer,
            reading: MatmulReading::AsStored,
            has_workspace: false,
            index: None,
        };
        for hw in [
            offering_f16(devices::rdna_range()),
            offering_f16(devices::cdna_wave64()),
            devices::wgpu_no_subgroups(),
            devices::cpu_12(),
        ] {
            let floor = MatmulCandidate::from_settings(
                hw,
                MatmulRoutineSettings::UnitRegisters(
                    crate::kernels::UnitRegistersMatmulRoutineSettings::DEFAULT,
                ),
                CandidateGroup::Float,
            );
            let prepared = floor.prepare(&key).expect("unit floor prepares everywhere");
            assert!(prepared.cube_block().m_count > 0);
            assert!(prepared.cube_block().n_count > 0);
            assert!(prepared.cube_block().k_count > 0);
        }
    }

    /// A dense float key of `rows` rows.
    fn float_key(rows: usize) -> MatmulKey {
        let (float_width, single_batch) = (256, 1);
        MatmulKey::dense(
            F16,
            rows,
            float_width,
            float_width,
            single_batch,
            OperandKey::float(Some(K), MatmulBatching::Shared),
            OperandKey::float(Some(N), MatmulBatching::Shared),
        )
    }

    /// An NVFP4 by NVFP4 key of `rows` rows.
    fn nvfp4_key(rows: usize) -> MatmulKey {
        use cubek_std::layout::tile_order::{nvfp4_row_scheme, nvfp4_scheme};

        let (packed_width, single_batch) = (4096, 1);
        MatmulKey::dense(
            F16,
            rows,
            packed_width,
            packed_width,
            single_batch,
            OperandKey {
                kind: OperandKind::Quantized(nvfp4_row_scheme()),
                ..OperandKey::float(Some(K), MatmulBatching::Shared)
            },
            OperandKey {
                kind: OperandKind::Quantized(nvfp4_scheme()),
                ..OperandKey::float(Some(K), MatmulBatching::Shared)
            },
        )
    }

    #[test]
    fn admit_names_a_group_that_reads_other_inputs() {
        let floor = MatmulCandidate::from_settings(
            devices::cpu_12(),
            MatmulRoutineSettings::UnitRegisters(
                crate::kernels::UnitRegistersMatmulRoutineSettings::DEFAULT,
            ),
            CandidateGroup::Packed,
        );

        assert_eq!(
            floor.admit(&float_key(256)),
            Err(crate::kernels::PACKED_SETTING_FLOAT_INPUTS)
        );
    }

    #[test]
    fn admit_names_a_scheme_no_problem_reads() {
        use cubecl::quant::scheme::QuantStore;

        let mut key = nvfp4_key(1024);
        key.rhs.kind = match key.rhs.kind {
            OperandKind::Quantized(scheme) => {
                OperandKind::Quantized(scheme.with_store(QuantStore::Native))
            }
            kind => kind,
        };
        let packed = MatmulCandidate::from_settings(
            devices::rtx_pro_6000(),
            MatmulRoutineSettings::UnitRegisters(
                crate::kernels::UnitRegistersMatmulRoutineSettings::DEFAULT,
            ),
            CandidateGroup::Packed,
        );

        assert_eq!(packed.admit(&key), Err(MATMUL_KEY_UNREAD));
    }

    #[test]
    fn admit_names_the_tile_instruction_a_card_lacks() {
        let bare = devices::without_matrix_instructions(devices::rtx_pro_6000());
        let offering = devices::offering_nvfp4(bare.clone());
        let key = nvfp4_key(1024);
        let admitted = MatmulCandidate::list_for(&offering, MatmulRace::BlockScaled)
            .into_iter()
            .find(|candidate| {
                matches!(candidate.settings(), MatmulRoutineSettings::CubeStaged(_))
                    && candidate.admit(&key).is_ok()
            })
            .expect("a staged setting admits NVFP4 where the card offers its instruction");

        let refused =
            MatmulCandidate::from_settings(bare, admitted.settings(), admitted.group()).admit(&key);

        assert!(
            matches!(refused, Err(Decline::Unserved { why } | Decline::DeviceLacks { why } | Decline::FormatUnserved { why } | Decline::ShapeUnserved { why } | Decline::InputUnserved { why }) if why.contains("matrix instruction")),
            "{refused:?}"
        );
    }

    #[test]
    fn prepare_sink_declines_mismatched_candidate_group() {
        use cubecl::std::tensor::TensorHandle;
        use cubek_microkernel::matmul::MatmulRowsKind;
        use cubek_std::tensor::PlainTensor;
        use cubek_test_utils::client;

        let client = client();
        let hw = Hardware::from_client(&client);
        let candidate = MatmulCandidate::from_settings(
            hw,
            MatmulRoutineSettings::UnitRegisters(
                crate::kernels::UnitRegistersMatmulRoutineSettings::DEFAULT,
            ),
            CandidateGroup::Packed,
        );
        let lhs = StoredTensor::plain(PlainTensor::from_handle(TensorHandle::zeros(
            &client,
            vec![4, 8],
            F32,
        )));
        let rhs = StoredTensor::plain(PlainTensor::from_handle(TensorHandle::zeros(
            &client,
            vec![8, 16],
            F32,
        )));
        let sink = MatmulTensors::sink(&client, lhs, rhs, MatmulRowsKind::Tiled)
            .expect("dense float sink tensors");

        assert!(candidate.prepare_sink(sink).is_err());
    }

    #[test]
    fn prepare_sink_prepares_matching_candidate() {
        use cubecl::std::tensor::TensorHandle;
        use cubecl::tile::launch::SinkLaunch;
        use cubek_microkernel::matmul::MatmulRowsKind;
        use cubek_std::tensor::PlainTensor;
        use cubek_test_utils::client;

        let client = client();
        let hw = Hardware::from_client(&client);
        let candidate = MatmulCandidate::from_settings(
            hw,
            MatmulRoutineSettings::UnitRegisters(
                crate::kernels::UnitRegistersMatmulRoutineSettings::DEFAULT,
            ),
            CandidateGroup::Float,
        );
        let lhs = StoredTensor::plain(PlainTensor::from_handle(TensorHandle::zeros(
            &client,
            vec![4, 8],
            F32,
        )));
        let rhs = StoredTensor::plain(PlainTensor::from_handle(TensorHandle::zeros(
            &client,
            vec![8, 16],
            F32,
        )));
        let sink = MatmulTensors::sink(&client, lhs, rhs, MatmulRowsKind::Tiled)
            .expect("dense float sink tensors");

        let prepared = candidate
            .prepare_sink(sink)
            .expect("matching float candidate prepares sink");
        assert_eq!(prepared.elements(), 4 * 16);
    }

    #[test]
    fn hypercube_shuffle_workspace_sizes_decoded_float_by_packed_not_packed_by_packed() {
        use cubek_std::layout::tile_order::{nvfp4_row_scheme, nvfp4_scheme};

        let hw = devices::offering_mma(
            devices::without_matrix_instructions(devices::rtx_pro_6000()),
            [MmaConfig {
                a_type: F16,
                b_type: F16,
                cd_type: F32,
                m: 16,
                n: 8,
                k: 16,
            }],
        );
        let setting = HypercubeShuffleLastArrivalMatmulRoutine::packed_settings(&hw)
            .into_iter()
            .next()
            .expect("packed settings on RTX PRO 6000");

        let packed_pair = MatmulKey {
            has_workspace: true,
            ..MatmulKey::dense(
                F16,
                16,
                1024,
                4096,
                1,
                OperandKey {
                    kind: OperandKind::Quantized(nvfp4_row_scheme()),
                    ..OperandKey::float(Some(K), MatmulBatching::Shared)
                },
                OperandKey {
                    kind: OperandKind::Quantized(nvfp4_scheme()),
                    ..OperandKey::float(Some(K), MatmulBatching::Shared)
                },
            )
        };
        let raw_problem = packed_pair.to_problem(&hw).expect("packed pair problem");
        assert!(
            HypercubeShuffleLastArrivalMatmulRoutine::workspace_bytes(&hw, &raw_problem, &setting)
                .is_none(),
            "raw packed x packed should decline workspace sizing"
        );

        let decoded_key = MatmulKey {
            lhs: OperandKey::float(Some(K), MatmulBatching::Shared),
            ..packed_pair
        };
        let decoded_problem = decoded_key.to_problem(&hw).expect("decoded problem");
        let bytes = HypercubeShuffleLastArrivalMatmulRoutine::workspace_bytes(
            &hw,
            &decoded_problem,
            &setting,
        )
        .expect("decoded float x packed should size a workspace");
        assert!(bytes.partials_bytes > 0 && bytes.arrivals_bytes > 0);
    }

    /// Every case a candidate takes on a described card says how it computes.
    #[test]
    fn every_accepted_candidate_on_a_described_card_says_its_instruction() {
        let keys = [float_key(1), float_key(1024), nvfp4_key(8), nvfp4_key(1024)];
        for card in DescribedCard::ALL {
            for candidate in MatmulCandidate::list(&card.to_hardware()) {
                for key in &keys {
                    let accepted = candidate.admit(key).is_ok();
                    let says = candidate
                        .estimate(key)
                        .is_some_and(|estimate| estimate.work.is_some());
                    assert_eq!(says, accepted, "{card:?} {}", candidate.name());
                }
            }
        }
    }

    #[test]
    fn a_decoded_activation_is_asked_on_its_decoded_key() {
        let candidates = MatmulCandidate::list(&DescribedCard::RtxPro6000.to_hardware());

        assert!(
            candidates
                .iter()
                .any(|candidate| candidate.admit_activation_decoded(&nvfp4_key(16)).is_ok())
        );
        for candidate in &candidates {
            assert_eq!(
                candidate.admit_activation_decoded(&float_key(16)).err(),
                Some(ACTIVATION_DECODE_UNNECESSARY)
            );
        }
    }

    /// A cube with no matrix instruction says so, and a hypercube of such cubes says the same.
    #[test]
    fn a_hypercube_keeps_its_cubes_refusal() {
        let hw = DescribedCard::RtxPro6000.to_hardware();
        let bare = devices::without_matrix_instructions(hw.clone());
        let key = MatmulKey {
            has_workspace: true,
            ..float_key(1024)
        };
        let staged: fn(&MatmulRoutineSettings) -> bool =
            |settings| matches!(settings, MatmulRoutineSettings::CubeStaged(_));
        let hypercube: fn(&MatmulRoutineSettings) -> bool =
            |settings| matches!(settings, MatmulRoutineSettings::HypercubeLastArrival(_));
        for family in [staged, hypercube] {
            let admitted = MatmulCandidate::list(&hw)
                .into_iter()
                .find(|candidate| family(&candidate.settings()) && candidate.admit(&key).is_ok())
                .expect("the card takes the family");
            let refused =
                MatmulCandidate::from_settings(bare.clone(), admitted.settings(), admitted.group())
                    .admit(&key);
            assert_eq!(
                refused.err(),
                Some(CubeStagedMatmulMicrokernel::NO_MATRIX_INSTRUCTION)
            );
        }
    }

    /// Past the rows its software planes hold, a cube shuffle names the packed lhs that keeps
    /// the fragment planes out, and the packed rhs once the lhs is decoded.
    #[test]
    fn a_cube_shuffle_names_what_blocks_its_packed_rows() {
        let shuffles: Vec<_> = MatmulCandidate::list(&DescribedCard::RtxPro6000.to_hardware())
            .into_iter()
            .filter(|candidate| {
                matches!(candidate.settings(), MatmulRoutineSettings::CubeShuffle(_))
            })
            .collect();
        let key = nvfp4_key(16);

        let as_stored: Vec<_> = shuffles
            .iter()
            .filter_map(|candidate| candidate.admit(&key).err())
            .collect();
        let decoded: Vec<_> = shuffles
            .iter()
            .filter_map(|candidate| candidate.admit_activation_decoded(&key).err())
            .collect();

        assert!(!as_stored.is_empty());
        assert!(!as_stored.contains(&PlaneShuffleMatmulMicrokernel::ROWS_OUT_OF_RANGE));
        assert!(decoded.contains(&CubeShuffleMatmulMicrokernel::PACKED_ROWS_OUT_OF_RANGE));
    }
}
