use cubek_test_utils::CatalogEntry;

use crate::strategy::Strategy;

pub fn strategies() -> Vec<CatalogEntry<Strategy>> {
    crate::tiled::eval::gemm::strategies()
}
