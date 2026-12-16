//! Single-task pointwise map microkernels (`Unit`, `Plane`, `Cube`) evaluating [`ExprTree`]s
//! at compile time over [`Tile`](cubecl::tile::Tile)s.

pub(crate) mod base;
pub mod cube;
pub mod eval;
pub mod plane;
pub mod unit;

pub use cube::cube_map_microkernel;
pub use eval::eval_expr_f32;
pub use plane::plane_map_microkernel;
pub use unit::unit_map_microkernel;
