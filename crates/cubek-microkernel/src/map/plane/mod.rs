//! Feature-free plane-scope pointwise map microkernel ([`PlaneMapMicrokernel`]) for coalesced
//! pseudorandom generation using `Hardware::dispatch_plane_size`.

mod base;
mod microkernel;
mod settings;
mod work_item;

pub use base::PlaneMapMicrokernel;
pub use settings::PlaneMapMicrokernelSettings;
pub use work_item::PlaneMapWorkItem;
