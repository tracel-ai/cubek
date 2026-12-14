//! The random microkernels, one folder per scope ([`unit`](mod@unit), [`plane`]), and what every
//! one of them shares: the generator a unit advances, the distributions a draw turns its values
//! into, and how those draws evaluate their transcendentals.
//!
//! A unit owns one generator, seeded for its position in the launch, and draws a fixed number of
//! lines from it. What tells the scopes apart is only which lines of the output a unit's draws
//! land on: a run of its own, or lines interleaved with the other lanes of its plane.

mod bernoulli;
mod distribution;
mod interval;
mod normal;
pub mod plane;
mod polynomial;
mod state;
mod transcendental_form;
mod uniform;
pub mod unit;

pub use bernoulli::{Bernoulli, BernoulliArgs, BernoulliArgsLaunch, BernoulliParams};
pub use distribution::Distribution;
pub use normal::{Normal, NormalArgs, NormalArgsLaunch, NormalParams};
pub use state::{PrngState, Seeds, SeedsLaunch};
pub use transcendental_form::TranscendentalForm;
pub use uniform::{Uniform, UniformArgs, UniformArgsLaunch, UniformParams};
