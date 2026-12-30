/// Which memory a cube's units look the codes of a packed cache up in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CodebookResidency {
    /// Where the codebooks are bound.
    Global,
    /// Copies in shared memory, which the cube's units fill together before their walk.
    Shared,
}
