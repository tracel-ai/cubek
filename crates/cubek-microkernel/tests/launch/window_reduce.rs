//! The generic cube window-reduce microkernel launched alone across `Monoid` choices.

use cubecl::prelude::*;
use cubecl::tile::launch::{Decline, Vectorization};
use cubecl::tile::{Monoid, Partitioning, TileTensor};
use cubecl::{self as cubecl, cube};
use cubek_microkernel::window_reduce::cube::{
    CubeWindowReduceMicrokernel, CubeWindowReduceMicrokernelSettings,
};
use cubek_microkernel::window_reduce::{
    WindowReduceCubeSpace, WindowReduceOperand, WindowReduceWorkItem,
};
use cubek_std::Hardware;
use cubek_std::microkernel::Microkernel;

use super::window::{Channels, WindowDimension, WindowedLaunch};

/// A cube window-reduce microkernel ready to launch.
#[derive(Debug, Clone, Copy)]
pub struct WindowReduceLaunch {
    pub microkernel: CubeWindowReduceMicrokernel,
    pub windowed: WindowedLaunch,
}

impl WindowReduceLaunch {
    /// Prepares a `CubeWindowReduceMicrokernel` for `monoid` over `windows`, `input`, `channels`.
    pub fn new(
        hw: &Hardware,
        monoid: Monoid,
        windows: [WindowDimension; 2],
        input: [usize; 2],
        channels: Channels,
        widest: usize,
    ) -> Result<Self, Decline> {
        let item = WindowReduceWorkItem {
            monoid,
            output_count: channels.per_unit,
        };
        let microkernel =
            CubeWindowReduceMicrokernel::best(hw, &item, &CubeWindowReduceMicrokernelSettings)?;
        let mut vectorization = Vectorization::new();
        let cube_space = WindowReduceCubeSpace {
            channel_count: channels.per_unit,
        };
        microkernel.vectorize(&cube_space, &mut vectorization);
        let width = vectorization.width(WindowReduceOperand::Input, |_| widest);
        let windowed = WindowedLaunch::new(hw, windows, input, channels, width)?;
        Ok(Self {
            microkernel,
            windowed,
        })
    }

    /// Launches `cube_window_reduce_kernel` over NHWC `input` -> `output`.
    pub fn launch(
        &self,
        client: &Client,
        input: TensorArg,
        output: TensorArg,
        element: ElemType,
    ) -> Result<(), Decline> {
        let launcher = self.windowed.launcher(client)?;
        // SAFETY: both operands are bound through the launcher at the problem's own extents.
        unsafe {
            cube_window_reduce_kernel::launch_unchecked(
                client,
                launcher.cube_count(),
                launcher.cube_dim(),
                self.windowed.gathered(input, element),
                self.windowed.output(output, element),
                launcher.partitioning_arg(),
                self.microkernel,
                element,
            );
        }
        Ok(())
    }
}

/// Component-test launch kernel for [`CubeWindowReduceMicrokernel`].
///
/// - `input`: gathered NHWC input window tensor.
/// - `output`: NHWC reduced output tensor.
/// - `partitioning`: cubes, plane rows, and unit cells.
#[allow(
    clippy::extra_unused_type_parameters,
    reason = "each element is defined from its operand at launch, which the kernel is compiled for"
)]
#[cube(launch_unchecked)]
fn cube_window_reduce_kernel<E: Numeric>(
    input: &TileTensor<'_>,
    output: &mut TileTensor<'_>,
    partitioning: Partitioning,
    #[comptime] microkernel: CubeWindowReduceMicrokernel,
    #[define(E)] _element: ElemType,
) {
    let input = input.tile(&partitioning);
    let output = output.tile_mut(&partitioning);
    for cube in partitioning {
        for block in cube.walk() {
            microkernel
                .runtime()
                .window_reduce(&block, &output.at(&block), &input.at(&block));
        }
    }
}
