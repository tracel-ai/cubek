//! Execution-time predictor ([`TimePredictor`]) converting a [`KernelEstimate`] and device peak
//! rates into a [`PredictedTime`].

use cubecl::tile::launch::MoveFill;
use cubek_std::Hardware;
use cubek_std::microkernel::{ArithmeticInstruction, CubeStaging, KernelEstimate, PredictedTime};

use super::coefficients::{CostModelCoefficients, HardwareRates};

const NANOS_PER_SECOND: f64 = 1.0e9;

/// Predicts kernel execution time strictly from [`KernelEstimate`] counts and reported peak rates.
#[derive(Debug, Clone, Copy)]
pub struct TimePredictor {
    coefficients: CostModelCoefficients,
}

impl TimePredictor {
    /// Creates a predictor using `coefficients`.
    pub const fn new(coefficients: CostModelCoefficients) -> Self {
        Self { coefficients }
    }

    /// Predicts execution time on `hw`, returning `None` when `estimate` is incomplete or `hw`
    /// omits any required peak throughput rate.
    pub fn predict(&self, hw: &Hardware, estimate: &KernelEstimate) -> Option<PredictedTime> {
        let rates = HardwareRates::from_hardware(hw);
        self.predict_with_rates(estimate, &rates)
    }

    /// Predicts execution time using explicit `rates`, returning `None` when `estimate` is
    /// incomplete or any required rate is absent, non-finite, or non-positive. Packed dot products
    /// are timed as vector arithmetic where their own rate is none of the reported ones.
    pub fn predict_with_rates(
        &self,
        estimate: &KernelEstimate,
        rates: &HardwareRates,
    ) -> Option<PredictedTime> {
        let cubes = estimate.cubes? as f64;
        let staging = estimate.staging.as_ref()?;
        let work = estimate.work.as_ref()?;
        let compute_rate = positive_rate(compute_rate(work.instruction, rates))?;
        let memory_rate = positive_rate(rates.memory_bytes_per_s)?;
        let compute_ns = (staging.operations * cubes) / compute_rate * NANOS_PER_SECOND;
        let memory_bytes = total_global_bytes(staging) as f64;
        let memory_ns = (memory_bytes * cubes) / memory_rate * NANOS_PER_SECOND;
        let shared_memory_ns = predict_shared_ns(staging, cubes, rates.shared_memory_bytes_per_s)?;
        let overlap = overlap_ratio(staging, &self.coefficients).clamp(0.0, 1.0);
        let peak = compute_ns.max(memory_ns).max(shared_memory_ns);
        let serial = compute_ns + memory_ns + shared_memory_ns;
        let total_ns = serial - overlap * (serial - peak);
        Some(PredictedTime {
            total_ns,
            compute_ns,
            memory_ns,
            shared_memory_ns,
        })
    }
}

/// The operations a second `instruction` runs at.
fn compute_rate(instruction: ArithmeticInstruction, rates: &HardwareRates) -> Option<f64> {
    let packed_dot = positive_rate(rates.packed_dot_ops_per_s).or(rates.vector_ops_per_s);
    match instruction {
        ArithmeticInstruction::Vector => rates.vector_ops_per_s,
        ArithmeticInstruction::PackedDot => packed_dot,
        ArithmeticInstruction::PackedDotAndVector {
            packed_dot_count,
            vector_count,
        } => mean_rate([
            (packed_dot_count, packed_dot?),
            (vector_count, rates.vector_ops_per_s?),
        ]),
        ArithmeticInstruction::Matrix => rates.matrix_ops_per_s,
    }
}

/// The rate of operations run one after another, each count of them at its own rate.
fn mean_rate(parts: [(u32, f64); 2]) -> Option<f64> {
    let count: f64 = parts.iter().map(|(count, _)| f64::from(*count)).sum();
    let seconds: f64 = parts
        .iter()
        .map(|(count, rate)| f64::from(*count) / rate)
        .sum();
    Some(count / seconds)
}

fn positive_rate(rate: Option<f64>) -> Option<f64> {
    rate.filter(|value| value.is_finite() && *value > 0.0)
}

fn total_global_bytes(staging: &CubeStaging) -> u64 {
    staging
        .reads
        .iter()
        .chain(staging.writes.iter())
        .fold(0u64, |acc, stream| acc.saturating_add(stream.bytes))
}

fn predict_shared_ns(staging: &CubeStaging, cubes: f64, rate: Option<f64>) -> Option<f64> {
    let shared_bytes = staging.shared_reads.saturating_add(staging.shared_writes);
    if shared_bytes == 0 {
        return Some(0.0);
    }
    let shared_rate = positive_rate(rate)?;
    Some((shared_bytes as f64 * cubes) / shared_rate * NANOS_PER_SECOND)
}

fn overlap_ratio(staging: &CubeStaging, coefficients: &CostModelCoefficients) -> f64 {
    match (
        staging.filled_by_units(),
        staging.fill,
        staging.pipelining.stage_count(),
    ) {
        (false, _, _) => coefficients.engine_overlap_ratio,
        (true, MoveFill::Decoded { .. }, _) => coefficients.unit_decoded_overlap_ratio,
        (true, _, 1) => coefficients.unit_single_stage_overlap_ratio,
        (true, _, _) => coefficients.unit_multi_stage_overlap_ratio,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::tile::launch::CopyEngine;
    use cubecl::tile::stage::Pipelining;
    use cubek_std::devices;
    use cubek_std::microkernel::{CubeFootprint, GlobalStream, UnitWork};

    fn coefficients() -> CostModelCoefficients {
        CostModelCoefficients {
            unit_single_stage_overlap_ratio: 0.25,
            unit_multi_stage_overlap_ratio: 0.75,
            unit_decoded_overlap_ratio: 0.25,
            engine_overlap_ratio: 1.0,
        }
    }

    fn estimate(cubes: u64, ops: f64, bytes: u64) -> KernelEstimate {
        KernelEstimate {
            cubes: Some(cubes),
            cube: CubeFootprint {
                units: 32,
                shared_memory: 0,
            },
            demand: None,
            staging: Some(CubeStaging {
                operations: ops,
                reads: vec![GlobalStream::new(bytes, 128)],
                writes: vec![],
                stages: 1,
                slot_count: 1,
                drain_atomics: 0,
                shared_reads: 0,
                shared_writes: 0,
                pipelining: Pipelining::SINGLE,
                engine: CopyEngine::Units,
                fill: MoveFill::AsStored,
            }),
            work: Some(UnitWork {
                instruction: ArithmeticInstruction::Vector,
                registers: 16,
            }),
        }
    }

    #[test]
    fn returns_none_when_hardware_omits_rates() {
        let predictor = TimePredictor::new(coefficients());
        assert_eq!(
            predictor.predict(&devices::h100(), &estimate(1, 1024.0, 1024)),
            None
        );
    }

    #[test]
    fn returns_none_when_estimate_or_rate_is_missing() {
        let predictor = TimePredictor::new(coefficients());
        let rates = HardwareRates {
            vector_ops_per_s: Some(1.0e12),
            packed_dot_ops_per_s: None,
            matrix_ops_per_s: None,
            memory_bytes_per_s: Some(1.0e12),
            shared_memory_bytes_per_s: Some(1.0e13),
        };
        let mut missing_cubes = estimate(1, 1024.0, 1024);
        missing_cubes.cubes = None;
        assert_eq!(predictor.predict_with_rates(&missing_cubes, &rates), None);

        let missing_mem = HardwareRates {
            memory_bytes_per_s: None,
            ..rates
        };
        assert_eq!(
            predictor.predict_with_rates(&estimate(1, 1024.0, 1024), &missing_mem),
            None
        );
    }

    #[test]
    fn packed_dots_are_timed_at_their_own_rate_where_it_is_reported() {
        let predictor = TimePredictor::new(coefficients());
        let mut estimate = estimate(4, 4.0e6, 512);
        estimate.work = Some(UnitWork {
            instruction: ArithmeticInstruction::PackedDot,
            registers: 16,
        });
        let unmeasured = HardwareRates {
            vector_ops_per_s: Some(1.0e12),
            memory_bytes_per_s: Some(1.0e12),
            ..HardwareRates::default()
        };
        let measured = HardwareRates {
            packed_dot_ops_per_s: Some(4.0e12),
            ..unmeasured
        };
        let compute_ns = |rates| {
            predictor
                .predict_with_rates(&estimate, rates)
                .expect("complete estimate and rates")
                .compute_ns
        };
        assert_eq!(compute_ns(&unmeasured), 16_000.0);
        assert_eq!(compute_ns(&measured), 4_000.0);
    }

    /// Operations run on two instructions take the time each takes at its own rate, one after the
    /// other.
    #[test]
    fn packed_dots_beside_vector_arithmetic_are_each_timed_at_their_own_rate() {
        let predictor = TimePredictor::new(coefficients());
        let mut estimate = estimate(4, 4.0e6, 512);
        estimate.work = Some(UnitWork {
            instruction: ArithmeticInstruction::PackedDotAndVector {
                packed_dot_count: 3,
                vector_count: 1,
            },
            registers: 16,
        });
        let rates = HardwareRates {
            vector_ops_per_s: Some(1.0e12),
            packed_dot_ops_per_s: Some(4.0e12),
            memory_bytes_per_s: Some(1.0e12),
            ..HardwareRates::default()
        };

        let predicted = predictor
            .predict_with_rates(&estimate, &rates)
            .expect("complete estimate and rates");

        assert_eq!(predicted.compute_ns, 3_000.0 + 4_000.0);
    }

    #[test]
    fn predicted_time_is_monotone_in_work() {
        let predictor = TimePredictor::new(coefficients());
        let rates = HardwareRates {
            vector_ops_per_s: Some(1.0e12),
            packed_dot_ops_per_s: Some(4.0e12),
            matrix_ops_per_s: Some(1.0e13),
            memory_bytes_per_s: Some(1.0e12),
            shared_memory_bytes_per_s: Some(1.0e13),
        };
        let small = predictor
            .predict_with_rates(&estimate(4, 1024.0, 512), &rates)
            .expect("complete estimate and rates");
        let large = predictor
            .predict_with_rates(&estimate(4, 4096.0, 2048), &rates)
            .expect("complete estimate and rates");
        assert!(small.total_ns < large.total_ns);
    }
}
