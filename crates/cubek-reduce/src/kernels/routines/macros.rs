//! What the reduce routines' launches and choices of microkernel share.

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
        use cubecl::tile::launch::{Buffered, DestinationLaunch};
        use cubek_compose::KernelOperandsLaunch;

        let elements = $crate::kernels::composition::ReducePreparer::compose_elements($problem);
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
                $binding.indices.map(|i| Box::new(i.arg())).into(),
                ComptimeOptionArgs::None,
                $launcher.partitioning_arg(),
                $composed,
                elements,
            );
        }
    }};
}
