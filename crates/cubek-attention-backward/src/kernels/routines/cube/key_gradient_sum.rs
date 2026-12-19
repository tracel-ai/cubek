//! [`CubeStagedKeyGradientSumRoutine`]: the cube staged walk owned by the keys, the heads of a
//! group apart.

use super::{CubeStagedKeyWalkBlueprint, CubeStagedKeyWalkSettings, key_walk, key_walk_estimate};
use crate::kernels::routines::heads_apart::cubes_with_heads_apart;
use crate::kernels::{
    ATTENTION_BACKWARD_NO_ATOMIC_ADD, AttentionBackwardProblem, AttentionBackwardTensors,
    KeyGradientElement, KeyGradientSums,
};
use cubecl::features::AtomicUsage;
use cubecl::ir::Type;
use cubecl::prelude::ComptimeOptionArgs;
use cubecl::tile::launch::Decline;
use cubecl::tile::launch::{Buffered, StoredTileOperand};
use cubek_compose::{
    AttentionBackwardMicrokernel, CompositionBlueprint, KernelOperandsLaunch, MicrokernelNode,
    RawOutputsLaunch, cube_composition_kernel,
};
use cubek_microkernel::attention_backward::AttentionBackwardOperand;
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::scope::Scope;

/// [`CubeStagedKeyGradientRoutine`](super::CubeStagedKeyGradientRoutine) with the heads of a
/// group split over cubes: every cube walks one head and adds its part of the keys' and values'
/// gradients into the [`KeyGradientSums`], which every cube of the group adds into. It writes no
/// gradient: a cast routine does, once every cube is done.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CubeStagedKeyGradientSumRoutine;

impl CubeStagedKeyGradientSumRoutine {
    /// The cubes take the keys of every key head and each head of its group.
    ///
    /// # Errors
    ///
    /// [`ATTENTION_BACKWARD_NO_ATOMIC_ADD`] on a device without `f32` atomic adds, a group of one
    /// head, which has no heads to set apart, and what the microkernel or the grid declines.
    pub fn prepare(
        &self,
        hw: &Hardware,
        problem: &AttentionBackwardProblem,
        settings: &CubeStagedKeyWalkSettings,
    ) -> Result<CubeStagedKeyWalkBlueprint, Decline> {
        let atomic_sum = Type::atomic(AttentionBackwardProblem::SUM);
        if !hw
            .properties
            .atomic_type_usage(atomic_sum)
            .contains(AtomicUsage::Add)
        {
            return Err(ATTENTION_BACKWARD_NO_ATOMIC_ADD);
        }
        Ok(key_walk(hw, problem, settings, |tiling| {
            cubes_with_heads_apart(tiling, problem.group)
        })?
        .cap_sum_widths(
            hw,
            &[
                AttentionBackwardOperand::KeyGradient,
                AttentionBackwardOperand::ValueGradient,
            ],
        ))
    }

    /// Its cubes' walk owned by the keys, one head a cube, adding the gradients into their `f32`
    /// sums ([`key_walk_count`](super::key_walk_count)).
    pub fn estimate(
        &self,
        problem: &AttentionBackwardProblem,
        walk: &CubeStagedKeyWalkBlueprint,
    ) -> KernelEstimate {
        key_walk_estimate(problem, walk, KeyGradientElement::Summed)
    }

    /// The cubes of `walk` adding their parts of the keys' and values' gradients into `sums`.
    ///
    /// # Guarantees
    ///
    /// As [`UnitQueryGradientRoutine::dispatch`](crate::kernels::UnitQueryGradientRoutine::dispatch).
    ///
    /// # Errors
    ///
    /// As [`AttentionBackwardLaunch::dispatch`](crate::kernels::AttentionBackwardLaunch::dispatch).
    pub fn dispatch(
        &self,
        tensors: &AttentionBackwardTensors,
        walk: &CubeStagedKeyWalkBlueprint,
        sums: &KeyGradientSums,
    ) -> Result<(), Decline> {
        let problem = tensors.problem();
        let binding = tensors.bind(walk)?;
        let (key_summed, value_summed) = (
            tensors.bind_beside(
                &binding,
                walk,
                &sums.key,
                AttentionBackwardOperand::KeyGradient,
            )?,
            tensors.bind_beside(
                &binding,
                walk,
                &sums.value,
                AttentionBackwardOperand::ValueGradient,
            )?,
        );
        let operands = binding.operands;

        let composed = CompositionBlueprint::single(
            Scope::Cube,
            walk.partitioning.clone().all_dynamic(),
            MicrokernelNode::AttentionBackward(
                AttentionBackwardMicrokernel::CubeStagedKeyGradient {
                    microkernel: walk.microkernel,
                    pipelining: walk.shared_memory,
                    visibility: problem.visibility,
                    atomic_sum: true,
                },
            ),
        );
        let sum = AttentionBackwardProblem::SUM;
        let kb_operands = KernelOperandsLaunch::six_inputs_with_scalars(
            [
                operands.query.arg(),
                operands.key.arg(),
                operands.value.arg(),
                operands.out_gradient.arg(),
                operands.logsumexp.arg(),
                operands.delta.arg(),
            ],
            problem.seq_q as u32,
            problem.seq_kv as u32,
            tensors.scale(),
        );
        let raw_out = RawOutputsLaunch::one_atomic(value_summed.atomic::<f32>());
        // SAFETY: every operand is bound through the launcher, which masks the reads and writes
        // of a tile the problem's edge cuts short, and the kernel indexes no buffer but through
        // its tiles. Each plane only adds into its own keys' and values' sums, atomically, and
        // each cube's shared memory is its own.
        unsafe {
            cube_composition_kernel::launch_unchecked::<Buffered, StoredTileOperand>(
                tensors.client(),
                walk.grid.launch.cube_count.clone(),
                walk.grid.launch.cube_dim,
                1,
                kb_operands,
                ComptimeOptionArgs::None,
                key_summed.atomic(),
                ComptimeOptionArgs::None,
                ComptimeOptionArgs::Some(raw_out),
                binding.launcher.partitioning_arg(),
                composed,
                [sum, problem.element, problem.element, sum],
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::AttentionBackwardKey;
    use cubecl::features::MmaConfig;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::stage::Pipelining;
    use cubek_microkernel::attention::AttentionVisibility;
    use cubek_microkernel::attention_backward::key_gradient::cube::CubeKeyGradientMicrokernelSettings;
    use cubek_std::devices;

    const F16: ElemType = ElemType::Float(FloatKind::F16);

    fn strix_halo_with_cmma() -> Hardware {
        let shape = |(m, n, k)| MmaConfig {
            a_type: F16,
            b_type: F16,
            cd_type: AttentionBackwardProblem::SUM,
            m,
            n,
            k,
        };
        devices::offering_cmma(
            devices::strix_halo(),
            [(16, 16, 16), (32, 8, 16), (8, 32, 16)].map(shape),
        )
    }

    fn gqa_f16_problem() -> AttentionBackwardProblem {
        AttentionBackwardProblem::try_from(&AttentionBackwardKey::new(
            F16,
            8,
            2,
            64,
            64,
            64,
            64,
            1,
            AttentionVisibility::Attended,
        ))
        .expect("valid f16 GQA problem")
    }

    fn default_settings() -> CubeStagedKeyWalkSettings {
        CubeStagedKeyWalkSettings {
            microkernel: CubeKeyGradientMicrokernelSettings::DEFAULT,
            pipelining: Pipelining::SINGLE,
        }
    }

    #[test]
    fn declines_without_f32_atomic_add() {
        let mut hw = strix_halo_with_cmma();
        devices::features(&mut hw)
            .types
            .atomic
            .remove(&Type::atomic(AttentionBackwardProblem::SUM));
        let declined = CubeStagedKeyGradientSumRoutine
            .prepare(&hw, &gqa_f16_problem(), &default_settings())
            .expect_err("device without f32 atomic add must decline");
        assert_eq!(declined, ATTENTION_BACKWARD_NO_ATOMIC_ADD);
    }

    #[test]
    fn caps_key_and_value_gradient_widths_to_f32_ceiling() {
        let hw = strix_halo_with_cmma();
        let f16_ceiling = hw.vector_ceiling(F16);
        let f32_ceiling = hw.vector_ceiling(AttentionBackwardProblem::SUM);
        assert!(f16_ceiling > f32_ceiling);

        let walk = CubeStagedKeyGradientSumRoutine
            .prepare(&hw, &gqa_f16_problem(), &default_settings())
            .expect("Strix Halo serves f16 GQA key gradient sum");
        assert!(walk.widths.get(AttentionBackwardOperand::KeyGradient) <= f32_ceiling);
        assert!(walk.widths.get(AttentionBackwardOperand::ValueGradient) <= f32_ceiling);
    }
}
