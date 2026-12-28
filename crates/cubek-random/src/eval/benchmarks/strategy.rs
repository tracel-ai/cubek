use cubek_test_utils::CatalogEntry;

use crate::kernels::{RandomKernel, RandomStrategy};
use cubek_std::Hardware;

/// The selected kernel, then each scope at its default on the test device.
pub fn strategies() -> Vec<CatalogEntry<RandomStrategy>> {
    let hw = &Hardware::from_client(&cubecl::test_device().client());
    vec![
        CatalogEntry::new("auto", "Auto", RandomStrategy::Selected),
        CatalogEntry::new(
            "plane",
            "Plane",
            RandomStrategy::Specific(RandomKernel::default_plane(hw)),
        ),
        CatalogEntry::new(
            "unit",
            "Unit",
            RandomStrategy::Specific(RandomKernel::default_unit(hw)),
        ),
    ]
}
