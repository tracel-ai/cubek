//! What a prepared attention costs, launch by launch ([`AttentionEstimate`]).

use cubek_std::microkernel::KernelEstimate;

/// The estimate of every launch one prepared attention makes: the query's conversion where it
/// runs, the attention, and the split-keys merge where a partial routine leaves one to it.
///
/// # Guarantees
///
/// Every launch the prepared attention makes is estimated: the conversion is present exactly
/// where the query is converted, and the merge exactly where a partial routine runs.
#[derive(Clone, Debug)]
pub struct AttentionEstimate {
    /// The conversion of the query to the element its microkernel reads, where it runs.
    pub query: Option<KernelEstimate>,
    /// The attention's launch, its demand the problem's.
    pub attention: KernelEstimate,
    /// The split-keys merge after a partial routine.
    pub merge: Option<KernelEstimate>,
}
