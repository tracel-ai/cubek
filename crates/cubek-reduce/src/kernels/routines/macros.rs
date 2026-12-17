//! What the reduce routines' launches and choices of microkernel share.

/// Reorders `[input, accumulator, out, index]` from
/// [`ReduceRoutineProblem::compiled_elements`](crate::kernels::ReduceRoutineProblem::compiled_elements)
/// into the `[EA, EL, ER, E]` (`[accumulator, input, index, out]`) slot order expected by
/// `cubek_compose` composition kernels.
pub fn compose_elements(elements: [cubecl::ir::ElemType; 4]) -> [cubecl::ir::ElemType; 4] {
    [elements[1], elements[0], elements[3], elements[2]]
}

/// Launches a 1-to-1 composition scope kernel (`unit`, `plane`, or `cube`) for a reduction routine
/// over the bound or unbound operands in `$binding`.
macro_rules! launch_reduce_kernel {
    (
        $kernel:ident,
        $composed:expr,
        $input:ident,
        $problem:expr,
        $client:expr,
        $launcher:expr,
        $binding:expr,
        $blueprint:expr,
        $grid:expr
    ) => {{
        use cubecl::prelude::ComptimeOptionArgs;
        use cubecl::tile::kind::Write;
        use cubecl::tile::launch::{Bound, Buffered, DestinationLaunch};
        use cubek_compose::KernelOperandsLaunch;

        let elements = $crate::kernels::compose_elements($problem.compiled_elements());
        // SAFETY: every tensor is bound through the launcher, which masks the reads and writes of a
        // tile the problem's edge cuts short, and the kernel indexes no buffer but through its
        // tiles. The shared memory it holds is the slots its microkernel declares, which the grid
        // counted.
        unsafe {
            $kernel::launch_unchecked::<Buffered, $input>(
                $client,
                $grid.launch.cube_count,
                $grid.launch.cube_dim,
                $blueprint.lane_count,
                KernelOperandsLaunch::empty(),
                ComptimeOptionArgs::Some($binding.input),
                Buffered::arg(($binding.out, Write::Replace)),
                $binding.indices.map(Bound::arg).into(),
                ComptimeOptionArgs::None,
                $launcher.partitioning_arg(),
                $composed,
                elements,
            );
        }
    }};
}

/// The best `$microkernel` for `$problem` on `$hw` at `$settings`, and the lanes it binds the
/// input at.
macro_rules! best_microkernel {
    ($microkernel:ty, $hw:expr, $problem:expr, $settings:expr) => {{
        let microkernel = <$microkernel>::best($hw, &$problem.work_item(), &$settings.microkernel)?;
        let lane_count = Self::lane_count(
            $hw,
            $problem,
            &microkernel,
            $crate::kernels::LaneCountLimits {
                widest_line: $problem.work_item().widest_line($hw),
                ..Default::default()
            },
        )?;
        (microkernel, lane_count)
    }};
}
