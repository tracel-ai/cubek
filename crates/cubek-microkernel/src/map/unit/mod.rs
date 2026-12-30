//! Unit-scope pointwise map microkernels: [`UnitMapMicrokernel`] for coordinate-seeded
//! pseudorandom generation and symmetric quantization codecs, [`UnitStridedCastMicrokernel`] for
//! strided floating-point casts, and [`UnitIndexComposeMicrokernel`] for page-index composition.

mod base;
pub mod index_compose;
mod microkernel;
mod settings;
pub mod strided_cast;
mod work_item;

pub use base::UnitMapMicrokernel;
pub use index_compose::{
    UnitIndexComposeMicrokernel, UnitIndexComposeMicrokernelSettings, UnitIndexComposeOperand,
};
pub use settings::UnitMapMicrokernelSettings;
pub use strided_cast::{
    UnitStridedCastMicrokernel, UnitStridedCastMicrokernelSettings, UnitStridedCastOperand,
};
pub use work_item::{UnitMapMode, UnitMapWorkItem};
