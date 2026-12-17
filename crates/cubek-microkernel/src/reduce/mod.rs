//! Single-task elementary reduction microkernels (`Unit`, `Plane`, `Cube`) parameterized by
//! [`ReductionAlgebra`](cubek_std::expr::ReductionAlgebra), plus the `KV`-streaming
//! [`CubeFlashAttentionMicrokernel`].

mod cooperative;
mod elementary;
mod flash_attention;

pub use elementary::{
    ReduceMicrokernel, cube_online_softmax_product_microkernel, cube_reduce_microkernel,
    plane_online_softmax_product_microkernel, plane_reduce_microkernel,
    unit_online_softmax_product_microkernel, unit_reduce_microkernel,
};
pub use flash_attention::{
    AttentionFastScore, CubeFlashAttentionMicrokernel, FlashAttentionMode,
    cube_flash_attention_microkernel,
};
