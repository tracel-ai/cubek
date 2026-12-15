use cubecl::ir::ElemType;

/// What every sort microkernel is handed: the element the rows are stored in, the element their
/// indices are written in where the caller asks for them, and the direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SortWorkItem {
    pub element: ElemType,
    /// `None` where only the values are written.
    pub index: Option<ElemType>,
    pub descending: bool,
}
