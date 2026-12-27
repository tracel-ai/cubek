//! Convolution settings, candidate listers, and tests over `cubek-compose`.

mod cube;
mod kind;
#[cfg(test)]
mod plane;
mod settings;

pub use cube::*;
pub use kind::*;
pub use settings::*;

#[cfg(test)]
pub(crate) mod test_support;
