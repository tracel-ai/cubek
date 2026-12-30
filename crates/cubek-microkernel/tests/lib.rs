//! Every microkernel launched alone on the test device, against a reference written for what it
//! computes alone: a folder per problem, laid out as its source, a file per microkernel.

mod launch;

#[cfg(feature = "dual-contract")]
mod dual_contract;
#[cfg(feature = "dual-contract-grad")]
mod dual_contract_grad;
#[cfg(feature = "map")]
mod map;
#[cfg(feature = "matmul")]
mod matmul;
#[cfg(feature = "online-softmax-merge")]
mod online_softmax_merge;
#[cfg(feature = "row-reduce")]
mod row_reduce;
#[cfg(feature = "window-reduce")]
mod window_reduce;
