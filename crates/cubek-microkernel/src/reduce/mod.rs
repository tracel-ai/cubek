//! Single-task elementary reduction microkernels (`Unit`, `Plane`, `Cube`) parameterized by
//! [`ReductionAlgebra`](cubek_std::expr::ReductionAlgebra).

pub mod elementary;

pub use elementary::{
    cube_online_softmax_product_microkernel, cube_reduce_microkernel,
    plane_online_softmax_product_microkernel, plane_reduce_microkernel,
    unit_online_softmax_product_microkernel, unit_reduce_microkernel,
};
