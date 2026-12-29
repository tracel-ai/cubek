use cubecl::{
    client::Client,
    features::Features,
    ir::{ElemType, IntKind},
    std::throughput::{device_peak_key, faster_peak_key, measure_peak_throughput},
    throughput::{CmmaDims, ThroughputKey, ThroughputMode},
    tune::Work,
};

use crate::definition::{MatmulElems, MatmulGlobalElems, MatmulProblem};

/// Unconstrained tile selection matches what the hardware can do rather than what a
/// problem's own padding limits allow, so a small `m` is still judged against peak.
const UNCONSTRAINED: CmmaDims = CmmaDims {
    m: usize::MAX,
    n: usize::MAX,
    k: usize::MAX,
};

fn compute_key(client: &Client, elems: &MatmulElems) -> ThroughputKey {
    let features = &client.properties().features;
    let key = compute_key_for_features(features, elems);
    match packed_dot_key_for_features(features, elems) {
        Some(packed_dot) => faster_peak_key(client, key, packed_dot),
        None => device_peak_key(client, key),
    }
}

/// The key of the packed dot products two 8-bit integer inputs can contract in beside plain
/// arithmetic, where no matrix instruction serves them.
fn packed_dot_key_for_features(features: &Features, elems: &MatmulElems) -> Option<ThroughputKey> {
    const INTEGER: ElemType = ElemType::Int(IntKind::I8);
    let integers = [elems.lhs_register, elems.rhs_register] == [INTEGER; 2];
    let matrix = CmmaDims::largest_supported(
        features,
        INTEGER,
        INTEGER,
        elems.acc_register,
        UNCONSTRAINED,
    );
    (integers && matrix.is_none()).then_some(ThroughputKey {
        mode: ThroughputMode::ComputePackedDot,
    })
}

fn compute_key_for_features(features: &Features, elems: &MatmulElems) -> ThroughputKey {
    let Some(dims) = CmmaDims::largest_supported(
        features,
        elems.lhs_register,
        elems.rhs_register,
        elems.acc_register,
        UNCONSTRAINED,
    ) else {
        return ThroughputKey::compute(None, elems.lhs_register, elems.acc_register);
    };
    if elems.lhs_register == elems.rhs_register {
        return ThroughputKey::compute(Some(dims), elems.lhs_register, elems.acc_register);
    }
    let peak_dtype = wider_operand(elems.lhs_register, elems.rhs_register);
    let symmetric_dims = CmmaDims::largest_supported(
        features,
        peak_dtype,
        peak_dtype,
        elems.acc_register,
        UNCONSTRAINED,
    );
    ThroughputKey::compute(symmetric_dims, peak_dtype, elems.acc_register)
}

/// The slower/wider of two matrix register operands (commutatively tie-broken), so mixed-precision
/// matmuls never claim a narrower operand's symmetric peak.
fn wider_operand(lhs: cubecl::ir::ElemType, rhs: cubecl::ir::ElemType) -> cubecl::ir::ElemType {
    let elem_bits = |elem: cubecl::ir::ElemType| match elem {
        cubecl::ir::ElemType::Float(
            cubecl::ir::FloatKind::E2M1 | cubecl::ir::FloatKind::E2M1x2,
        ) => 4,
        cubecl::ir::ElemType::Float(cubecl::ir::FloatKind::E2M3 | cubecl::ir::FloatKind::E3M2) => 6,
        other => other.size_bits(),
    };
    match elem_bits(lhs).cmp(&elem_bits(rhs)) {
        core::cmp::Ordering::Greater => lhs,
        core::cmp::Ordering::Less => rhs,
        core::cmp::Ordering::Equal => lhs.min(rhs),
    }
}

/// Minimal representation of matmul cost dependencies, including dimensions and element types.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatmulCost {
    /// Number of independent matmuls in the batch.
    pub batches: usize,
    /// Number of output rows (M).
    pub m: usize,
    /// Number of output columns (N).
    pub n: usize,
    /// Contracted dimension (K).
    pub k: usize,
    /// Global element types of the operands.
    pub elems: MatmulGlobalElems,
    /// How many bytes the inputs are stored in.
    pub inputs: MatmulInputBytes,
}

/// How many bytes a matmul's inputs are stored in, which [`MatmulCost::traffic`] reads them as.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatmulInputBytes {
    /// Every element at its global type's size.
    Dense,
    /// The bytes each input's buffers hold, a packed input's codes and scales together. The
    /// element types still name what the product computes in.
    Stored { lhs_bytes: usize, rhs_bytes: usize },
}

impl MatmulCost {
    /// Compute operations, `2 * k - 1` per output element: `k` multiplies and
    /// the `k - 1` adds that join them.
    pub fn compute_ops(&self) -> usize {
        self.batches * self.m * self.n * (2 * self.k).saturating_sub(1)
    }

    /// Compulsory global traffic in bytes, split by direction, which
    /// [`work`](Self::work) sums.
    pub fn traffic(&self) -> (usize, usize) {
        let elements = |rows: usize, cols: usize| self.batches * rows * cols;

        let read = match self.inputs {
            MatmulInputBytes::Dense => {
                elements(self.m, self.k) * self.elems.lhs.size()
                    + elements(self.k, self.n) * self.elems.rhs.size()
            }
            MatmulInputBytes::Stored {
                lhs_bytes,
                rhs_bytes,
            } => lhs_bytes + rhs_bytes,
        };
        let written = elements(self.m, self.n) * self.elems.out.size();

        (read, written)
    }

    /// Calculates the compute operations and compulsory memory traffic for the matmul.
    pub fn work(&self) -> Work {
        let (read, written) = self.traffic();

        Work {
            compute_ops: self.compute_ops(),
            bytes: read + written,
        }
    }

    /// Generates a throughput key for compute probes representing peak hardware instruction throughput.
    ///
    /// # Guarantees
    ///
    /// - Two 8-bit integer inputs that no matrix instruction serves are priced at packed dot
    ///   products only where the device measured them faster than plain arithmetic.
    pub fn compute_key(&self, client: &Client) -> ThroughputKey {
        compute_key(client, &MatmulElems::from_globals(&self.elems))
    }

    /// Returns the device's measured arithmetic peak in ops/s for this matmul's element types.
    ///
    /// Returns `None` if measurement fails or produces a non-finite or non-positive peak.
    pub fn compute_peak_ops_per_s(&self, client: &Client) -> Option<f64> {
        let key = self.compute_key(client);
        let peak = measure_peak_throughput(client, key).ok()?.ops_per_s();

        (peak.is_finite() && peak > 0.0).then_some(peak)
    }
}

impl From<&MatmulProblem> for MatmulCost {
    fn from(problem: &MatmulProblem) -> Self {
        Self {
            batches: problem.out_batches.iter().product(),
            m: problem.m,
            n: problem.n,
            k: problem.k,
            elems: problem.global_dtypes,
            inputs: MatmulInputBytes::Dense,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::FloatKind;

    fn f32_elems() -> MatmulGlobalElems {
        let f32 = ElemType::Float(FloatKind::F32);

        MatmulGlobalElems {
            lhs: f32,
            rhs: f32,
            out: f32,
        }
    }

    fn cost() -> MatmulCost {
        MatmulCost {
            batches: 1,
            m: 2,
            n: 3,
            k: 4,
            elems: f32_elems(),
            inputs: MatmulInputBytes::Dense,
        }
    }

    #[test]
    fn counts_a_multiply_and_an_add_per_contracted_element() {
        // 2x3 outputs with length-4 dot product: 4 multiplies and 3 adds per element.
        assert_eq!(cost().work().compute_ops, 6 * 7);
    }

    #[test]
    fn scales_the_op_count_with_the_batch() {
        let batched = MatmulCost {
            batches: 8,
            ..cost()
        };

        assert_eq!(batched.work().compute_ops, 8 * cost().work().compute_ops);
    }

    #[test]
    fn a_contraction_of_one_costs_one_op_per_output() {
        // k = 1 evaluates to 1 operation per output element.
        let dot = MatmulCost { k: 1, ..cost() };

        assert_eq!(dot.work().compute_ops, 6);
    }

    #[test]
    fn counts_every_operand_once_in_the_byte_total() {
        // (m*k + k*n + m*n) elements * 4 bytes
        assert_eq!(cost().work().bytes, 26 * 4);
    }

    #[test]
    fn counts_the_batch_in_every_operand() {
        let batched = MatmulCost {
            batches: 8,
            ..cost()
        };

        assert_eq!(batched.work().bytes, 8 * cost().work().bytes);
    }

    #[test]
    fn stored_inputs_count_their_bytes_and_the_output_its_elements() {
        let stored = MatmulCost {
            inputs: MatmulInputBytes::Stored {
                lhs_bytes: 5,
                rhs_bytes: 7,
            },
            ..cost()
        };

        assert_eq!(stored.traffic(), (12, 6 * 4));
    }

    fn e4m3_elems() -> MatmulElems {
        MatmulElems::from_globals(&MatmulGlobalElems {
            lhs: ElemType::Float(FloatKind::E4M3),
            rhs: ElemType::Float(FloatKind::E4M3),
            out: ElemType::Float(FloatKind::BF16),
        })
    }

    #[test]
    fn compute_key_falls_back_to_direct_without_matrix_support() {
        assert_eq!(
            compute_key_for_features(&Features::default(), &e4m3_elems()),
            ThroughputKey {
                mode: ThroughputMode::ComputeDirect {
                    dtype: ElemType::Float(FloatKind::F32),
                },
            }
        );
    }

    fn i8_elems() -> MatmulElems {
        MatmulElems::from_globals(&MatmulGlobalElems {
            lhs: ElemType::Int(IntKind::I8),
            rhs: ElemType::Int(IntKind::I8),
            out: ElemType::Float(FloatKind::BF16),
        })
    }

    #[test]
    fn integers_without_a_matrix_instruction_may_contract_in_packed_dots() {
        assert_eq!(
            packed_dot_key_for_features(&Features::default(), &i8_elems()),
            Some(ThroughputKey {
                mode: ThroughputMode::ComputePackedDot,
            })
        );
    }

    #[test]
    fn floats_contract_in_no_packed_dots() {
        let mixed = MatmulElems {
            rhs_register: ElemType::Float(FloatKind::BF16),
            ..i8_elems()
        };
        for elems in [e4m3_elems(), mixed] {
            assert_eq!(
                packed_dot_key_for_features(&Features::default(), &elems),
                None
            );
        }
    }

    #[test]
    fn integers_a_matrix_instruction_serves_contract_in_it() {
        use cubecl::features::MmaConfig;
        use cubecl::throughput::ComputeCmmaConfig;

        let elems = i8_elems();
        let mut features = Features::default();
        features.matmul.cmma.insert(MmaConfig {
            a_type: elems.lhs_register,
            b_type: elems.rhs_register,
            cd_type: elems.acc_register,
            m: 16,
            n: 16,
            k: 16,
        });

        assert_eq!(packed_dot_key_for_features(&features, &elems), None);
        assert_eq!(
            compute_key_for_features(&features, &elems).mode,
            ThroughputMode::ComputeCmma {
                dtype: elems.lhs_register,
                config: ComputeCmmaConfig {
                    accumulator_type: elems.acc_register,
                    cmma_dims: CmmaDims {
                        m: 16,
                        n: 16,
                        k: 16,
                    },
                },
            }
        );
    }

    #[test]
    fn compute_key_selects_mma_for_e4m3() {
        use cubecl::features::MmaConfig;
        use cubecl::throughput::ComputeCmmaConfig;

        let e4m3 = ElemType::Float(FloatKind::E4M3);
        let f32_elem = ElemType::Float(FloatKind::F32);
        let mut features = Features::default();
        features.matmul.mma.insert(MmaConfig {
            a_type: e4m3,
            b_type: e4m3,
            cd_type: f32_elem,
            m: 16,
            n: 8,
            k: 32,
        });

        assert_eq!(
            compute_key_for_features(&features, &e4m3_elems()),
            ThroughputKey {
                mode: ThroughputMode::ComputeCmma {
                    dtype: e4m3,
                    config: ComputeCmmaConfig {
                        accumulator_type: f32_elem,
                        cmma_dims: CmmaDims { m: 16, n: 8, k: 32 },
                    },
                },
            }
        );
    }

    #[test]
    fn compute_key_maps_asymmetric_mma_commutatively_to_wider_operand() {
        use cubecl::features::MmaConfig;
        use cubecl::throughput::ComputeCmmaConfig;

        let e2m1 = ElemType::Float(FloatKind::E2M1);
        let e4m3 = ElemType::Float(FloatKind::E4M3);
        let bf16 = ElemType::Float(FloatKind::BF16);
        let f32_elem = ElemType::Float(FloatKind::F32);

        let mut features = Features::default();
        for (a_type, b_type) in [(e2m1, e4m3), (e4m3, e2m1), (e4m3, e4m3)] {
            features.matmul.mma.insert(MmaConfig {
                a_type,
                b_type,
                cd_type: f32_elem,
                m: 16,
                n: 8,
                k: 32,
            });
        }
        features.matmul.mma.insert(MmaConfig {
            a_type: e2m1,
            b_type: e2m1,
            cd_type: f32_elem,
            m: 16,
            n: 8,
            k: 64,
        });

        let lhs_narrow = MatmulElems::from_globals(&MatmulGlobalElems {
            lhs: e2m1,
            rhs: e4m3,
            out: bf16,
        });
        let lhs_wide = MatmulElems::from_globals(&MatmulGlobalElems {
            lhs: e4m3,
            rhs: e2m1,
            out: bf16,
        });
        let expected = ThroughputKey {
            mode: ThroughputMode::ComputeCmma {
                dtype: e4m3,
                config: ComputeCmmaConfig {
                    accumulator_type: f32_elem,
                    cmma_dims: CmmaDims { m: 16, n: 8, k: 32 },
                },
            },
        };

        assert_eq!(compute_key_for_features(&features, &lhs_narrow), expected);
        assert_eq!(compute_key_for_features(&features, &lhs_wide), expected);
    }

    #[test]
    fn compute_key_falls_back_to_direct_for_asymmetric_only_mma() {
        use cubecl::features::MmaConfig;

        let f16 = ElemType::Float(FloatKind::F16);
        let bf16 = ElemType::Float(FloatKind::BF16);
        let f32_elem = ElemType::Float(FloatKind::F32);
        let mut features = Features::default();
        features.matmul.mma.insert(MmaConfig {
            a_type: f16,
            b_type: bf16,
            cd_type: f32_elem,
            m: 16,
            n: 16,
            k: 16,
        });
        let elems = MatmulElems::from_globals(&MatmulGlobalElems {
            lhs: f16,
            rhs: bf16,
            out: bf16,
        });

        assert_eq!(
            compute_key_for_features(&features, &elems),
            ThroughputKey {
                mode: ThroughputMode::ComputeDirect { dtype: f32_elem },
            }
        );
    }

    #[test]
    fn compute_key_selects_scaled_mma_for_e2m1_and_e2m1x2() {
        use cubecl::features::ScaledMmaConfig;
        use cubecl::throughput::ComputeCmmaConfig;

        let e2m1 = ElemType::Float(FloatKind::E2M1);
        let e2m1x2 = ElemType::Float(FloatKind::E2M1x2);
        let bf16 = ElemType::Float(FloatKind::BF16);
        let f32_elem = ElemType::Float(FloatKind::F32);
        let mut features = Features::default();
        features.matmul.scaled_mma.insert(ScaledMmaConfig {
            a_type: e2m1x2,
            b_type: e2m1x2,
            cd_type: f32_elem,
            scales_type: ElemType::Float(FloatKind::E4M3),
            m: 16,
            n: 8,
            k: 64,
            scales_factor: 4,
        });

        for input in [e2m1, e2m1x2] {
            let elems = MatmulElems::from_globals(&MatmulGlobalElems {
                lhs: input,
                rhs: input,
                out: bf16,
            });
            assert_eq!(
                compute_key_for_features(&features, &elems),
                ThroughputKey {
                    mode: ThroughputMode::ComputeCmma {
                        dtype: input,
                        config: ComputeCmmaConfig {
                            accumulator_type: f32_elem,
                            cmma_dims: CmmaDims { m: 16, n: 8, k: 64 },
                        },
                    },
                }
            );
        }
    }
}
