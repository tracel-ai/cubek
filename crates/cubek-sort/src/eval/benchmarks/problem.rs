use cubecl::ir::{ElemType, FloatKind, IntKind, UIntKind};
use cubek_test_utils::CatalogEntry;

/// Rows of `shape` sorted along the last axis, the values in `element` and, where `index` names
/// one, the indices in it.
pub struct SortProblem {
    pub shape: Vec<usize>,
    pub element: ElemType,
    pub index: Option<ElemType>,
}

pub fn problems() -> Vec<CatalogEntry<SortProblem>> {
    let f32 = ElemType::Float(FloatKind::F32);
    let i32 = ElemType::Int(IntKind::I32);
    let u32 = ElemType::UInt(UIntKind::U32);
    let shapes = [
        (f32, "f32", [1, 1 << 20]),
        (f32, "f32", [1, 1 << 16]),
        (f32, "f32", [4096, 256]),
        (f32, "f32", [256, 4096]),
        (f32, "f32", [16, 65536]),
        (i32, "i32", [1, 1 << 20]),
    ];
    shapes
        .into_iter()
        .flat_map(|(element, name, [rows, row_len])| {
            [(None, ""), (Some(u32), "_indices")].map(|(index, suffix)| {
                CatalogEntry::new(
                    format!("{name}_{rows}x{row_len}{suffix}"),
                    format!("{name} {rows}x{row_len}{suffix}"),
                    SortProblem {
                        shape: vec![rows, row_len],
                        element,
                        index,
                    },
                )
            })
        })
        .collect()
}
