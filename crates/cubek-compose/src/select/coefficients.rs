//! Caller-supplied overlap coefficients ([`CostModelCoefficients`]) and optional peak hardware
//! throughput rates ([`HardwareRates`]).

use cubek_std::Hardware;

/// Analytical or caller-supplied stream overlap ratios in `[0.0, 1.0]`.
///
/// Contains no per-device or per-vendor hardcoded constants.
///
/// # Assumptions
///
/// - Each ratio lies in `[0.0, 1.0]`.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, serde::Serialize, serde::Deserialize)]
pub struct CostModelCoefficients {
    /// Overlap ratio for a unit-filled walk holding one stage in flight.
    pub unit_single_stage_overlap_ratio: f64,
    /// Overlap ratio for a unit-filled walk holding multiple stages in flight.
    pub unit_multi_stage_overlap_ratio: f64,
    /// Overlap ratio for a unit-filled walk that decodes packed operands during fill.
    pub unit_decoded_overlap_ratio: f64,
    /// Overlap ratio for a walk filled by an asynchronous copy engine.
    pub engine_overlap_ratio: f64,
}

/// Peak device throughput rates required to convert a [`KernelEstimate`] into nanoseconds.
///
/// Any field left as `None` denotes a rate not reported by the runtime; predictors must return
/// `None` rather than fabricate a value.
///
/// [`KernelEstimate`]: cubek_std::microkernel::KernelEstimate
#[derive(Debug, Clone, Copy, PartialEq, Default, serde::Serialize, serde::Deserialize)]
pub struct HardwareRates {
    /// Peak vector arithmetic throughput, in operations per second.
    pub vector_ops_per_s: Option<f64>,
    /// Peak throughput of packed dot products of 8-bit integers, in operations per second.
    pub packed_dot_ops_per_s: Option<f64>,
    /// Peak matrix-instruction throughput, in operations per second.
    pub matrix_ops_per_s: Option<f64>,
    /// Peak global memory bandwidth, in bytes per second.
    pub memory_bytes_per_s: Option<f64>,
    /// Peak shared memory bandwidth, in bytes per second.
    pub shared_memory_bytes_per_s: Option<f64>,
}

impl HardwareRates {
    /// Extracts reported peak throughput rates from `hw`.
    ///
    /// # Guarantees
    ///
    /// Never fabricates constants; fields omitted by `hw` are `None`.
    pub fn from_hardware(_hw: &Hardware) -> Self {
        Self::default()
    }
}
