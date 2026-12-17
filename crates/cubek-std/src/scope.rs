//! Execution scopes ([`Scope`]) naming which part of a device owns one task.

/// The part of a device that owns one task within a launch.
///
/// # Guarantees
///
/// Each group variant holds the positive count of members cooperating on one task.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Scope {
    /// A single thread of execution.
    Unit,
    /// A fixed number of threads cooperating on one task.
    UnitGroup(u32),
    /// The threads of a cube that execute in lockstep.
    Plane,
    /// A fixed number of planes cooperating on one task.
    PlaneGroup(u32),
    /// All threads sharing one shared memory and one cube barrier.
    Cube,
    /// A fixed number of cubes cooperating on one task.
    CubeGroup(u32),
    /// All cubes declared by the launch.
    Hypercube,
}

#[cfg(test)]
mod tests {
    use super::Scope;

    #[test]
    fn scope_variants_are_distinct() {
        let scopes = [
            Scope::Unit,
            Scope::UnitGroup(4),
            Scope::Plane,
            Scope::PlaneGroup(2),
            Scope::Cube,
            Scope::CubeGroup(2),
            Scope::Hypercube,
        ];
        for (left_index, left) in scopes.iter().enumerate() {
            for (right_index, right) in scopes.iter().enumerate() {
                assert_eq!(left == right, left_index == right_index);
            }
        }
    }
}
