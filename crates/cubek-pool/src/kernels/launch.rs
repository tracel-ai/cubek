//! Operands ([`PoolTensors`], [`PoolBinding`]) and composable launch for 2-D max pooling.

use crate::definition::{MaxPoolOptions, PoolWindow};
use crate::kernels::PoolRoutineProblem;
use crate::kernels::space::{self, BATCH, CHANNEL, OUTPUT_H, OUTPUT_W, WindowDimension};
use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::prelude::TensorBinding;
use cubecl::tile::Launcher;
use cubecl::tile::kind::{Boundary, Write};
use cubecl::tile::launch::{Bound, BoundaryPolicy, Buffered, Decline};
use cubecl::tile::layout::ElemAlignment;
use cubek_compose::settings::{CubeCompositionSettings, ScopeSettings};
use cubek_compose::{KernelOperandsLaunch, LaunchOperands, PreparedLaunch};
use cubek_std::Hardware;
use cubek_std::routine::{ADMITTED_PLAN_RUNS, Breakable};

/// Default cube-scope settings for 2-D max pooling: four planes of two rows per cube, one column
/// per unit.
pub const DEFAULT_MAX_POOL2D_SETTINGS: CubeCompositionSettings = CubeCompositionSettings {
    planes_per_cube_count: 4,
    rows_per_plane_count: Some(2),
    cols_per_unit_count: Some(1),
    ..CubeCompositionSettings::DEFAULT
};

/// The NHWC input and output of one max pooling, and the problem they state.
#[derive(Clone)]
pub struct PoolTensors {
    client: Client,
    input: TensorBinding,
    output: TensorBinding,
    problem: PoolRoutineProblem,
}

impl PoolTensors {
    /// `input` max pooled into `output`, both NHWC in `element`, as `options` say.
    pub fn new(
        client: &Client,
        input: TensorBinding,
        output: TensorBinding,
        options: MaxPoolOptions<2>,
        element: ElemType,
    ) -> Self {
        let problem = PoolRoutineProblem {
            batch: input.shape[0],
            input: [input.shape[1], input.shape[2]],
            output: [output.shape[1], output.shape[2]],
            channels: input.shape[3],
            windows: window_dimensions(&options.window, options.dilation),
            element,
            elem_alignments: [&input, &output]
                .map(|binding| ElemAlignment::new(&binding.shape, &binding.strides)),
            start_bytes: [&input, &output].map(|binding| binding.handle.offset_start.unwrap_or(0)),
        };
        Self {
            client: client.clone(),
            input,
            output,
            problem,
        }
    }

    pub fn problem(&self) -> &PoolRoutineProblem {
        &self.problem
    }

    pub fn client(&self) -> &Client {
        &self.client
    }

    /// Both operands bound on `prepared`: the input gathered over every output position's window,
    /// its reads masked when any tap reaches past the input edge, past which the reduce reads the
    /// max's identity.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the tile engine refuses what preparation admitted.
    pub fn bind(&self, prepared: &PreparedLaunch) -> Result<PoolBinding, Decline> {
        let launcher = prepared.launcher(&self.client)?;
        let width = prepared.width();
        let problem = &self.problem;
        let boundary = match problem.taps_in_bounds() {
            true => BoundaryPolicy::Unchecked,
            false => BoundaryPolicy::Every(Boundary::Zero),
        };
        let [rows, cols] = problem.windows;
        let input = launcher
            .arg(self.input.clone(), problem.element)
            .gathered(space::input_projection(rows, cols))
            .boundary(boundary)
            .vectorize(width)
            .build()
            .or_broken(ADMITTED_PLAN_RUNS)?;
        let output = launcher
            .arg(self.output.clone(), problem.element)
            .dimensions(&[BATCH, OUTPUT_H, OUTPUT_W, CHANNEL])
            .vectorize(width)
            .build()
            .or_broken(ADMITTED_PLAN_RUNS)?;
        Ok(PoolBinding {
            launcher,
            input,
            output,
        })
    }

    /// Prepares, binds, and launches 2-D max pooling on this tensor bundle's client through
    /// `cubek-compose`'s cube-scope routine.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when the composition cannot prepare on the client's hardware or the
    /// tile engine refuses the prepared operands.
    pub fn launch_max_pool2d(self, settings: &CubeCompositionSettings) -> Result<(), Decline> {
        let hw = Hardware::from_client(&self.client);
        let prepared = PreparedLaunch::prepare_composable(
            &hw,
            self.problem(),
            &ScopeSettings::Cube(*settings),
        )?;
        let binding = self.bind(&prepared)?;
        let elem = self.problem().element;
        prepared.execute::<Buffered>(
            &self.client,
            LaunchOperands {
                operands: KernelOperandsLaunch::one_input(binding.input.arg()),
                partitioning: binding.launcher.partitioning_arg(),
                elements: [elem, elem, elem, elem],
                output_width_count: prepared.width(),
            },
            (binding.output, Write::Replace),
            None,
        )
    }
}

/// The window along the rows, then the columns.
fn window_dimensions(window: &PoolWindow<2>, dilation: [usize; 2]) -> [WindowDimension; 2] {
    [0, 1].map(|axis| WindowDimension {
        taps: window.kernel_size[axis],
        stride: window.stride[axis],
        dilation: dilation[axis],
        padding: window.padding[axis],
    })
}

/// The operands of one launch, bound, and the launcher they were bound through.
pub struct PoolBinding {
    pub launcher: Launcher,
    pub input: Bound,
    pub output: Bound,
}
