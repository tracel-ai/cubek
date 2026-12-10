//! The interpolate routine trait, the tensors a launch binds, and the launch of one routine.

use crate::definition::{
    InterpolateForwardProblem, InterpolateMode, InterpolateOptions, mode_properties,
};
use crate::kernels::InterpolateRoutineProblem;
use crate::kernels::filter::{
    BicubicFilter, BilinearFilter, Lanczos3Filter, NearestFilter, SeparableFilterFamily,
};
use crate::kernels::space::{self, BATCH, CHANNEL, OUTPUT_H, OUTPUT_W};
use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::prelude::TensorBinding;
use cubecl::tile::kind::Write;
use cubecl::tile::launch::{Bound, BoundaryPolicy, Buffered, Decline, DestinationLaunch, Unbound};
use cubecl::tile::layout::ElemAlignment;
use cubecl::tile::{Geometry, Launcher, Partitioning};
use cubek_std::Hardware;
use cubek_std::routine::{ADMITTED_PLAN_RUNS, Breakable, Grid, Routine};

/// A routine of this kind: it prepares a launch of any filter and launches it on tensors, its
/// kernel compiled for filter `F`.
///
/// # Assumptions
///
/// [`dispatch`](Self::dispatch) is handed the binding [`bind`](Self::bind) returned for the same
/// tensors, blueprint and grid.
///
/// # Guarantees
///
/// [`dispatch`](Self::dispatch) launches whatever it is handed: every refusal of a launch is met
/// while binding, before its kernel launches.
pub trait InterpolateRoutine: Routine<Problem = InterpolateRoutineProblem> {
    /// `tensors`' operands bound as `blueprint` states them, on `grid`.
    ///
    /// # Errors
    ///
    /// As [`InterpolateTensors::bind`].
    fn bind(
        &self,
        tensors: &InterpolateTensors,
        blueprint: &Self::Blueprint,
        grid: &Grid,
    ) -> Result<InterpolateBinding, Decline>;

    /// `tensors`' input bound on `grid`, leaving the output unbound for a caller-chosen
    /// [`DestinationLaunch`].
    ///
    /// # Errors
    ///
    /// As [`InterpolateTensors::bind_for_sink`].
    fn bind_for_sink(
        &self,
        tensors: &InterpolateTensors<Geometry>,
        blueprint: &Self::Blueprint,
        grid: &Grid,
    ) -> Result<InterpolateBinding<Unbound>, Decline>;

    /// Output vector width selected by `blueprint`.
    fn output_width(blueprint: &Self::Blueprint) -> usize;

    /// Partitioning settled by `blueprint`.
    fn blueprint_partitioning(blueprint: &Self::Blueprint) -> &Partitioning;

    /// Launch the kernel `blueprint` compiles for `F` into destination `O`.
    fn dispatch_into<F: SeparableFilterFamily, O: DestinationLaunch, Out>(
        &self,
        tensors: &InterpolateTensors<Out>,
        binding: InterpolateBinding<O::Operand>,
        blueprint: Self::Blueprint,
        grid: Grid,
    );

    /// Launch the kernel `blueprint` compiles for `F`, on `grid`, over `binding`, `tensors`'
    /// operands as [`bind`](Self::bind) bound them.
    fn dispatch<F: SeparableFilterFamily>(
        &self,
        tensors: &InterpolateTensors,
        binding: InterpolateBinding,
        blueprint: Self::Blueprint,
        grid: Grid,
    ) {
        self.dispatch_into::<F, Buffered, _>(
            tensors,
            InterpolateBinding {
                launcher: binding.launcher,
                input: binding.input,
                output: (binding.output, Write::Replace),
            },
            blueprint,
            grid,
        );
    }
}

/// Dispatch `routine` for `tensors`' interpolation mode into destination `O`.
pub(crate) fn dispatch_mode_into<R: InterpolateRoutine, O: DestinationLaunch, Out>(
    routine: &R,
    tensors: &InterpolateTensors<Out>,
    binding: InterpolateBinding<O::Operand>,
    blueprint: R::Blueprint,
    grid: Grid,
) {
    match tensors.problem().forward.options.mode {
        InterpolateMode::Nearest(_) => {
            routine.dispatch_into::<NearestFilter, O, Out>(tensors, binding, blueprint, grid)
        }
        InterpolateMode::Bilinear => {
            routine.dispatch_into::<BilinearFilter, O, Out>(tensors, binding, blueprint, grid)
        }
        InterpolateMode::Bicubic => {
            routine.dispatch_into::<BicubicFilter, O, Out>(tensors, binding, blueprint, grid)
        }
        InterpolateMode::Lanczos3 => {
            routine.dispatch_into::<Lanczos3Filter, O, Out>(tensors, binding, blueprint, grid)
        }
    }
}

/// `tensors` resampled by `routine` at `settings` on `hw`.
///
/// # Errors
///
/// Why the routine cannot run the problem here.
pub fn launch_interpolate_routine<R: InterpolateRoutine>(
    routine: &R,
    hw: &Hardware,
    tensors: &InterpolateTensors,
    settings: &R::Settings,
) -> Result<(), Decline> {
    let (blueprint, grid) = R::prepare(hw, tensors.problem(), settings)?;
    let binding = routine.bind(tensors, &blueprint, &grid)?;
    match tensors.problem().forward.options.mode {
        InterpolateMode::Nearest(_) => {
            routine.dispatch::<NearestFilter>(tensors, binding, blueprint, grid)
        }
        InterpolateMode::Bilinear => {
            routine.dispatch::<BilinearFilter>(tensors, binding, blueprint, grid)
        }
        InterpolateMode::Bicubic => {
            routine.dispatch::<BicubicFilter>(tensors, binding, blueprint, grid)
        }
        InterpolateMode::Lanczos3 => {
            routine.dispatch::<Lanczos3Filter>(tensors, binding, blueprint, grid)
        }
    }
    Ok(())
}

/// The NHWC input and output of one interpolation, and the problem they state.
#[derive(Clone)]
pub struct InterpolateTensors<Out = TensorBinding> {
    client: Client,
    input: TensorBinding,
    output: Out,
    problem: InterpolateRoutineProblem,
}

impl<Out> InterpolateTensors<Out> {
    pub fn problem(&self) -> &InterpolateRoutineProblem {
        &self.problem
    }

    pub fn client(&self) -> &Client {
        &self.client
    }
}

impl InterpolateTensors {
    /// `input` resampled into `output`, both NHWC in `element`, as `options` say.
    ///
    /// # Assumptions
    ///
    /// As [`interpolate`](crate::interpolate) checks: `input` and `output` are both of rank four,
    /// `output` holds the input's batches and channels, both are stored in `element`, and both
    /// live on `client`'s device.
    ///
    /// # Panics
    ///
    /// On an `input` or an `output` of another rank, against its Assumption.
    pub fn new(
        client: &Client,
        input: TensorBinding,
        output: TensorBinding,
        options: InterpolateOptions,
        element: ElemType,
    ) -> Self {
        assert!(
            input.shape.len() == 4 && output.shape.len() == 4,
            "the input and the output are NHWC, of rank four"
        );
        let problem = InterpolateRoutineProblem {
            forward: InterpolateForwardProblem::from_input_output_shapes(
                &input.shape,
                &[output.shape[1], output.shape[2]],
                options,
            ),
            element,
            elem_alignments: [&input, &output]
                .map(|binding| ElemAlignment::new(&binding.shape, &binding.strides)),
        };
        Self {
            client: client.clone(),
            input,
            output,
            problem,
        }
    }

    /// Both operands bound on `grid` at `width`, placed by `partitioning`: the input gathered over
    /// every output position's taps, its reads masked where `checked`.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the tile engine refuses what the routine prepared.
    pub fn bind(
        &self,
        partitioning: &Partitioning,
        width: usize,
        checked: bool,
        grid: &Grid,
    ) -> Result<InterpolateBinding, Decline> {
        let launcher = grid.launcher(&self.client, || {
            (partitioning.clone(), partitioning.space().clone())
        })?;
        let problem = &self.problem;
        let boundary = match checked {
            true => BoundaryPolicy::Every(mode_properties(problem.forward.options.mode).boundary),
            false => BoundaryPolicy::Unchecked,
        };
        let input = launcher
            .arg(self.input.clone(), problem.element)
            .gathered(space::input_projection(
                problem.row(),
                problem.col(),
                problem.radius(),
            ))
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
        Ok(InterpolateBinding {
            launcher,
            input,
            output,
        })
    }
}

impl InterpolateTensors<Geometry> {
    /// `input` resampled into a destination of `output` geometry, both NHWC in `element`.
    ///
    /// # Panics
    ///
    /// On an `input` or `output` of rank other than four.
    pub fn for_sink(
        client: &Client,
        input: TensorBinding,
        output: Geometry,
        options: InterpolateOptions,
        element: ElemType,
    ) -> Self {
        assert!(
            input.shape.len() == 4 && output.rank() == 4,
            "the input and the output are NHWC, of rank four"
        );
        let problem = InterpolateRoutineProblem {
            forward: InterpolateForwardProblem::from_input_output_shapes(
                &input.shape,
                &[output.shape()[1], output.shape()[2]],
                options,
            ),
            element,
            elem_alignments: [
                ElemAlignment::new(&input.shape, &input.strides),
                ElemAlignment::new(output.shape(), output.strides()),
            ],
        };
        Self {
            client: client.clone(),
            input,
            output,
            problem,
        }
    }

    /// Input bound on `grid` at `width`, leaving the output unbound for a caller-chosen
    /// [`DestinationLaunch`].
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the tile engine refuses what the routine prepared.
    pub fn bind_for_sink(
        &self,
        partitioning: &Partitioning,
        width: usize,
        checked: bool,
        grid: &Grid,
    ) -> Result<InterpolateBinding<Unbound>, Decline> {
        let launcher = grid.launcher(&self.client, || {
            (partitioning.clone(), partitioning.space().clone())
        })?;
        let problem = &self.problem;
        let boundary = match checked {
            true => BoundaryPolicy::Every(mode_properties(problem.forward.options.mode).boundary),
            false => BoundaryPolicy::Unchecked,
        };
        let input = launcher
            .arg(self.input.clone(), problem.element)
            .gathered(space::input_projection(
                problem.row(),
                problem.col(),
                problem.radius(),
            ))
            .boundary(boundary)
            .vectorize(width)
            .build()
            .or_broken(ADMITTED_PLAN_RUNS)?;
        let output = launcher
            .unbound(&self.output)
            .dimensions(&[BATCH, OUTPUT_H, OUTPUT_W, CHANNEL])
            .vectorize(width)
            .build_spec()
            .or_broken(ADMITTED_PLAN_RUNS)?;
        Ok(InterpolateBinding {
            launcher,
            input,
            output,
        })
    }
}

/// The operands of one launch, bound, and the launcher they were bound through.
pub struct InterpolateBinding<Out = Bound> {
    pub launcher: Launcher,
    pub input: Bound,
    pub output: Out,
}
