pub mod depthwise;
pub mod direct;

pub use depthwise::{DepthwiseStrategy, DepthwiseTensors, DepthwiseTiling, launch_depthwise};
pub use direct::{DirectTensors, launch_direct};
