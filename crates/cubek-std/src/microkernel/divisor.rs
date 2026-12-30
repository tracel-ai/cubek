use core::num::NonZeroUsize;

/// The largest count that divides both: what a setting's split of an extent narrows to.
pub fn greatest_common_divisor(left: NonZeroUsize, right: NonZeroUsize) -> NonZeroUsize {
    match NonZeroUsize::new(left.get() % right) {
        None => right,
        Some(rest) => greatest_common_divisor(right, rest),
    }
}
