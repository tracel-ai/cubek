//! Problem composition, compilation into staged plans, scope settings, compile-time blueprints,
//! cost-model prediction, and output-sink validation.
//!
//! Public facade: [`ExecutionPlan`], which compiles a [`problem::ProblemComposition`] and
//! [`cubek_std::operand::OperandBindingSpec`] slice into one or more [`StagePlan`]s.

pub mod blueprint;
pub mod plan;
pub mod problem;
pub mod settings;

mod compile;
mod launch;
mod select;

pub use compile::{MicrokernelComposition, MicrokernelNode, Pattern, StagePlan, StageProblem};
pub use launch::SinkValidationInput;
pub use plan::ExecutionPlan;
pub use select::{CostModelCoefficients, HardwareRates};
