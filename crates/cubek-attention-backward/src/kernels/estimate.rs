//! Whole-problem demand for [`AttentionBackwardProblem`] and estimation invariant tests.

use crate::kernels::AttentionBackwardProblem;
use cubecl::ir::ElemType;
use cubecl::tune::Work;
use cubek_compose::settings::DualContractGradOperand;
use cubek_std::routine::EstimatedProblem;

/// The problem's arithmetic is its five products on every pair of a query and a key — the score
/// and the gradient against the probabilities, then the values', the keys' and the query's
/// gradients — and its bytes every operand's, each read or written once.
impl EstimatedProblem for AttentionBackwardProblem {
    fn demand(&self) -> Work {
        let pairs = self.batch * self.num_kv_heads * self.group * self.seq_q * self.seq_kv;
        Work {
            compute_ops: 2 * pairs * (3 * self.head_dim + 2 * self.val_dim),
            bytes: DualContractGradOperand::ALL
                .iter()
                .map(|&operand| self.bytes_of(operand, self.elements().get(operand)))
                .sum(),
        }
    }
}

impl AttentionBackwardProblem {
    /// Bytes `operand` holds over the whole problem, stored at `element`.
    fn bytes_of(&self, operand: DualContractGradOperand, element: ElemType) -> usize {
        let space = self.space();
        let elements: usize = operand
            .dimensions()
            .iter()
            .map(|&dimension| space.extent(dimension))
            .product();
        elements * element.size()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::binder::AttentionBackwardBinder;
    use crate::kernels::schedule_mapper::AttentionBackwardScheduleMapper;
    use crate::kernels::{
        ATTENTION_BACKWARD_NO_ATOMIC_ADD, AttentionBackwardCandidate, AttentionBackwardKey,
        AttentionBackwardLaunch, AttentionBackwardLhsGradProblem, AttentionBackwardRhsGradProblem,
        CubeStagedAttentionBackward, CubeStagedAttentionBackwardSettings,
        HypercubeAttentionBackward, KeyHeads, KeyHeadsBlueprint, PlaneFragmentAttentionBackward,
        UnitAttentionBackward,
    };
    use core::num::NonZeroUsize;
    use cubecl::features::MmaConfig;
    use cubecl::ir::{FloatKind, Type};
    use cubecl::tile::stage::Pipelining;
    use cubek_compose::settings::{CubeColGradMicrokernelSettings, UnitRowGradMicrokernelSettings};
    use cubek_std::band::BandVisibility as AttentionVisibility;
    use cubek_std::microkernel::KernelEstimate;
    use cubek_std::{Hardware, devices};

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    /// An H100 offering the fragment API's three `f16` shapes and the manual `16 × 8 × 16`, summed
    /// in `f32`: every setting's instruction.
    fn h100() -> Hardware {
        let shape = |(m, n, k)| MmaConfig {
            a_type: F16,
            b_type: F16,
            cd_type: F32,
            m,
            n,
            k,
        };
        let hw = devices::offering_cmma(
            devices::bare_h100(),
            [(16, 16, 16), (32, 8, 16), (8, 32, 16)].map(shape),
        );
        devices::offering_mma(hw, [shape((16, 8, 16))])
    }

    fn strix_halo_with_cmma() -> Hardware {
        let shape = |(m, n, k)| MmaConfig {
            a_type: F16,
            b_type: F16,
            cd_type: F32,
            m,
            n,
            k,
        };
        devices::offering_cmma(
            devices::without_matrix_instructions(devices::strix_halo()),
            [(16, 16, 16), (32, 8, 16), (8, 32, 16)].map(shape),
        )
    }

    /// An `f16` key of 8 query heads over 2 key heads of dim 64, 300 queries over 300 keys, in
    /// their buckets.
    fn key() -> AttentionBackwardKey {
        AttentionBackwardKey::new(F16, 8, 2, 64, 64, 300, 300, 1, AttentionVisibility::All)
    }

    fn problem() -> AttentionBackwardProblem {
        AttentionBackwardProblem::try_from(&key()).unwrap()
    }

    /// Every setting of `strategy` that prepares on `hw` states, for each launch, its staging,
    /// its work and its own demand; the settings that prepare launch as many kernels as each of
    /// `launches`, and no other count.
    fn assert_every_launch_estimated<S: AttentionBackwardLaunch + Copy>(
        strategy: S,
        hw: &Hardware,
        launches: &[usize],
    ) {
        let estimated: Vec<_> = AttentionBackwardCandidate::list(strategy, hw)
            .iter()
            .filter_map(|candidate| {
                let estimates = candidate.estimates(&key())?;
                Some((candidate.settings().to_string(), estimates))
            })
            .collect();
        let mut counts: Vec<usize> = estimated
            .iter()
            .map(|(_, estimates)| estimates.len())
            .collect();
        counts.sort_unstable();
        counts.dedup();
        assert_eq!(
            counts, launches,
            "the launch counts of the settings that prepare"
        );
        for (settings, estimates) in estimated {
            for estimate in estimates {
                assert!(estimate.staging.is_some(), "{settings}: no staging");
                assert!(estimate.work.is_some(), "{settings}: no work");
                assert!(estimate.demand.is_some(), "{settings}: no demand");
            }
        }
    }

    #[test]
    fn every_launch_of_the_unit_strategy_is_estimated() {
        assert_every_launch_estimated(UnitAttentionBackward, &devices::h100(), &[2]);
    }

    #[test]
    fn every_launch_of_the_plane_strategy_is_estimated() {
        assert_every_launch_estimated(PlaneFragmentAttentionBackward, &h100(), &[2]);
    }

    /// Two launches with the key walk's heads together, three with them apart.
    #[test]
    fn every_launch_of_the_cube_staged_strategy_is_estimated() {
        assert_every_launch_estimated(CubeStagedAttentionBackward, &h100(), &[2, 3]);
    }

    /// Three launches with the key walk's heads together, four with them apart.
    #[test]
    fn every_launch_of_the_hypercube_strategy_is_estimated() {
        assert_every_launch_estimated(HypercubeAttentionBackward, &h100(), &[3, 4]);
    }

    /// Bytes of operand `read` the launch `estimate` describes reads, over all its cubes.
    fn launch_reads(estimate: &KernelEstimate, read: usize) -> u64 {
        estimate.staging.as_ref().unwrap().reads[read].bytes * estimate.cubes.unwrap()
    }

    /// Every unit of the unit walk owned by the queries reads every key where it lies, so the
    /// launch reads them once for each unit's queries, not once a cube: two queries a unit read
    /// the keys half as many times as one.
    #[test]
    fn a_unit_walk_reads_the_keys_once_a_unit() {
        let (hw, problem) = (devices::h100(), problem());
        let lhs_problem = AttentionBackwardLhsGradProblem::from_problem(&problem);
        let key_reads = |queries| {
            let settings = AttentionBackwardScheduleMapper::map_unit_row(
                UnitRowGradMicrokernelSettings::new(queries, 8),
                NonZeroUsize::new(2).unwrap(),
            );
            let launch =
                AttentionBackwardBinder::prepare_stage(&hw, &lhs_problem, &settings).unwrap();
            launch_reads(&AttentionBackwardBinder::estimate_stage(&launch), 1)
        };
        // A key head's keys, read by each of its group's heads' queries.
        let keys = (problem.seq_kv * problem.head_dim * 2) as u64;
        let query_rows = (problem.num_kv_heads * problem.group * problem.seq_q) as u64;
        assert_eq!(key_reads(1), query_rows * keys, "a query a unit");
        assert_eq!(key_reads(2), query_rows / 2 * keys, "two queries a unit");
    }

    /// Only active key-head rows are cast out of the key sums (omitting `G`), so the cast reads
    /// each sum once, however many heads the summing walk set apart.
    #[test]
    fn the_cast_of_the_key_sums_reads_each_sum_once() {
        let (hw, problem) = (h100(), problem());
        let settings = CubeStagedAttentionBackwardSettings {
            key_heads: KeyHeads::Apart,
            ..CubeStagedAttentionBackwardSettings::DEFAULT
        };
        let blueprint = CubeStagedAttentionBackward
            .prepare(&hw, &problem, &settings)
            .unwrap();
        let KeyHeadsBlueprint::Apart { cast, .. } = blueprint.keys else {
            panic!("heads-apart blueprint must include copy-cast stage");
        };
        let estimate = AttentionBackwardBinder::estimate_stage(&cast);
        let row = |width: usize| (problem.num_kv_heads * problem.seq_kv * width * 4) as u64;
        assert_eq!(
            launch_reads(&estimate, 0),
            row(problem.head_dim),
            "the keys' sum"
        );
        assert_eq!(
            launch_reads(&estimate, 1),
            row(problem.val_dim),
            "the values' sum"
        );
    }

    #[test]
    fn declines_without_f32_atomic_add() {
        let mut hw = strix_halo_with_cmma();
        devices::features(&mut hw)
            .types
            .atomic
            .remove(&Type::atomic(AttentionBackwardProblem::SUM));
        let gqa = AttentionBackwardProblem::try_from(&AttentionBackwardKey::new(
            F16,
            8,
            2,
            64,
            64,
            64,
            64,
            1,
            AttentionVisibility::All,
        ))
        .expect("valid f16 GQA problem");
        let rhs_problem = AttentionBackwardRhsGradProblem::from_problem(&gqa);
        let declined = AttentionBackwardBinder::prepare_stage(
            &hw,
            &rhs_problem,
            &AttentionBackwardScheduleMapper::map_cube_col(
                CubeColGradMicrokernelSettings::DEFAULT,
                Pipelining::SINGLE,
                KeyHeads::Apart,
            ),
        )
        .expect_err("device without f32 atomic add must decline");
        assert_eq!(declined, ATTENTION_BACKWARD_NO_ATOMIC_ADD);
    }

    #[test]
    fn caps_key_and_value_gradient_widths_to_f32_ceiling() {
        let hw = strix_halo_with_cmma();
        let f16_ceiling = hw.vector_ceiling(F16);
        let f32_ceiling = hw.vector_ceiling(AttentionBackwardProblem::SUM);
        assert!(f16_ceiling > f32_ceiling);

        let gqa = AttentionBackwardProblem::try_from(&AttentionBackwardKey::new(
            F16,
            8,
            2,
            64,
            64,
            64,
            64,
            1,
            AttentionVisibility::All,
        ))
        .expect("valid f16 GQA problem");
        let rhs_problem = AttentionBackwardRhsGradProblem::from_problem(&gqa);
        let launch = AttentionBackwardBinder::prepare_stage(
            &hw,
            &rhs_problem,
            &AttentionBackwardScheduleMapper::map_cube_col(
                CubeColGradMicrokernelSettings::DEFAULT,
                Pipelining::SINGLE,
                KeyHeads::Apart,
            ),
        )
        .expect("Strix Halo serves f16 GQA key gradient sum");
        let meta = launch
            .dual_contract_grad_meta()
            .expect("adjoint launch carries binding metadata");
        assert!(meta.widths.get(DualContractGradOperand::Rhs0Grad) <= f32_ceiling);
        assert!(meta.widths.get(DualContractGradOperand::Rhs1Grad) <= f32_ceiling);
    }
}
