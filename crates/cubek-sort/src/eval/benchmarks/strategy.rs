use cubek_test_utils::CatalogEntry;

use crate::kernels::{SortKernel, SortStrategy, UnitSortRoutine};
use cubek_std::Hardware;
use cubek_std::routine::Routine;

/// The selected kernel, then each routine at its default on the test device.
pub fn strategies() -> Vec<CatalogEntry<SortStrategy>> {
    let hw = &Hardware::from_client(&cubecl::test_device().client());
    vec![
        CatalogEntry::new("auto", "Auto", SortStrategy::Selected),
        CatalogEntry::new(
            "unit",
            "Unit",
            SortStrategy::Specific(SortKernel::Unit(UnitSortRoutine::settings(hw)[0])),
        ),
    ]
}
