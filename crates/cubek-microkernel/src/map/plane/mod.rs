//! Feature-free plane-scope pointwise map microkernels: [`PlaneMapMicrokernel`] for coalesced
//! pseudorandom generation and [`PlaneCopyCastMicrokernel`] for 1- or 2-buffer plane tile casts.

mod base;
pub mod copy_cast;
mod microkernel;
mod settings;
mod work_item;

pub use base::PlaneMapMicrokernel;
pub use copy_cast::{
    COPY_CAST_NO_EXTENT, PlaneCopyCastMicrokernel, PlaneCopyCastMicrokernelSettings,
    PlaneCopyCastOperand, PlaneCopyCastWorkItem,
};
pub use settings::PlaneMapMicrokernelSettings;
pub use work_item::PlaneMapWorkItem;
