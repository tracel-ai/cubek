//! The strategies of attention's backward pass: routines launched in order, each one kernel,
//! which together write the three gradients. What autotune races.
//!
//! The unit, plane and cube staged strategies walk the tiles twice: once owned by the queries, for
//! their gradient and their dot products of the output with its gradient, then owned by the keys,
//! for theirs and their values'. The hypercube strategy walks them once, owned by the keys, after
//! the delta routine wrote the dot products, and casts the query's gradient out of the sum its
//! cubes added into. Where the key walk's heads are apart, a cast of the keys' sums follows it.

mod base;
mod cube;
mod hypercube;
mod key_heads;
mod plane;
mod unit;

pub use base::*;
pub use cube::*;
pub use hypercube::*;
pub use key_heads::*;
pub use plane::*;
pub use unit::*;

#[cfg(test)]
mod tests {
    use super::*;
    use cubek_std::{Hardware, devices};

    fn assert_listed_once<L: AttentionBackwardLaunch>(launch: L, hw: &Hardware)
    where
        L::Settings: PartialEq + core::fmt::Display,
    {
        let listed = launch.settings(hw);
        for (index, settings) in listed.iter().enumerate() {
            assert!(
                !listed[..index].contains(settings),
                "{settings} is listed twice on {hw:?}"
            );
        }
    }

    /// Each staged strategy lists each setting once on every device stub: a race never measures
    /// the same candidate twice, which merging the rings that differed only in where a waiting
    /// stage sat would otherwise do.
    #[test]
    fn the_staged_strategies_list_each_setting_once() {
        for hw in [
            devices::strix_halo(),
            devices::rdna_range(),
            devices::h100(),
            devices::rtx_pro_6000(),
            devices::m2_pro(),
        ] {
            assert_listed_once(PlaneFragmentAttentionBackward, &hw);
            assert_listed_once(CubeStagedAttentionBackward, &hw);
            assert_listed_once(HypercubeAttentionBackward, &hw);
        }
    }
}
