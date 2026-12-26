//! Every microkernel launched alone on the test device, against a reference written for what it
//! computes alone: a folder per problem, laid out as its source, a file per microkernel.

mod launch;

#[cfg(feature = "attention")]
mod attention;
#[cfg(feature = "attention-backward")]
mod attention_backward;
#[cfg(feature = "interpolate")]
mod interpolate;
#[cfg(feature = "map")]
mod map;
#[cfg(feature = "matmul")]
mod matmul;
#[cfg(feature = "random")]
mod random;
#[cfg(feature = "row-reduce")]
mod row_reduce;
#[cfg(feature = "split-keys-merge")]
mod split_keys_merge;
#[cfg(feature = "swiglu")]
mod swiglu;
#[cfg(feature = "window-reduce")]
mod window_reduce;
