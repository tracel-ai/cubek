//! Launchable [`ComposedCandidate`] binding one [`PreparedPlan`] to a [`MicrokernelSet`].

use core::marker::PhantomData;
use std::collections::HashMap;

use cubecl::client::Client;
use cubecl::prelude::SequenceArg;
use cubecl::tile::TileTensor;
use cubecl::tile::launch::Decline;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::tensor::PlainTensor;
use cubek_std::workspace::WorkspaceSpec;

use crate::execute::GraphInputs;
use crate::expand::{MicrokernelSet, StandardMicrokernelSet};
use crate::plan::{CutEnumerator, LaunchBlueprint, PreparedLaunch, PreparedPlan, ProblemFormats};
use crate::problem::{ProblemComposition, ValueId};
use crate::routines::{cube_kernel, plane_kernel, unit_kernel};

/// Prepared, launchable candidate for one [`ProblemComposition`] under [`MicrokernelSet`] `M`.
///
/// # Assumptions
///
/// `plan` was prepared for `problem` and `formats` on the target device's `Hardware`.
///
/// # Guarantees
///
/// Launches every stage of `plan` sequentially without re-running host planning, returning
/// `Decline::Unserved` on mismatched tensor counts or `Decline::Broken` if a previously admitted
/// binding fails.
#[derive(Debug, Clone)]
pub struct ComposedCandidate<E = (), M = StandardMicrokernelSet> {
    problem: ProblemComposition<E>,
    formats: ProblemFormats,
    plan: PreparedPlan<E>,
    _microkernels: PhantomData<M>,
}

impl<E, M> ComposedCandidate<E, M> {
    /// Wrap a prepared `plan` for `problem` and `formats`.
    pub fn new(
        problem: ProblemComposition<E>,
        formats: ProblemFormats,
        plan: PreparedPlan<E>,
    ) -> Self {
        Self {
            problem,
            formats,
            plan,
            _microkernels: PhantomData,
        }
    }

    /// Borrow the bound [`ProblemFormats`] this candidate was prepared for.
    pub fn formats(&self) -> &ProblemFormats {
        &self.formats
    }

    /// Borrow the underlying [`PreparedPlan`].
    pub fn plan(&self) -> &PreparedPlan<E> {
        &self.plan
    }

    /// Borrow the normalized [`ProblemComposition`] this candidate implements.
    pub fn problem(&self) -> &ProblemComposition<E> {
        &self.problem
    }

    /// Borrow the leading launch's analytical estimate (the sole launch for single-launch plans).
    pub fn estimate(&self) -> Option<&KernelEstimate> {
        self.plan.launches.first().map(|stage| &stage.estimate)
    }

    /// Total workspace required across all launches in this plan.
    pub fn workspace_spec(&self) -> WorkspaceSpec {
        self.plan.workspace
    }
}

impl<
    E: Clone + PartialEq + Eq + core::hash::Hash + core::fmt::Debug + Send + Sync + 'static,
    M: MicrokernelSet<E>,
> ComposedCandidate<E, M>
{
    /// Execute every launch of this candidate on `client` over `inputs`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline::Unserved`] if tensor or scalar counts do not match the composition, or
    /// [`Decline::Broken`] if the runtime rejects a previously admitted binding.
    pub fn launch(&self, client: &Client, inputs: &GraphInputs) -> Result<(), Decline> {
        PlanLauncher::launch::<E, M>(client, &self.problem, &self.formats, &self.plan, inputs)
    }
}

struct PlanLauncher;

impl PlanLauncher {
    fn launch<
        E: Clone + PartialEq + Eq + core::hash::Hash + core::fmt::Debug + Send + Sync + 'static,
        M: MicrokernelSet<E>,
    >(
        client: &Client,
        problem: &ProblemComposition<E>,
        formats: &ProblemFormats,
        plan: &PreparedPlan<E>,
        inputs: &GraphInputs,
    ) -> Result<(), Decline> {
        validate_input_counts(problem, formats, inputs)?;
        if plan.launches.len() == 1 {
            return launch_stage::<E, M>(
                client,
                problem,
                formats,
                &plan.launches[0],
                &inputs.inputs,
                &inputs.outputs,
                &inputs.scalars,
            );
        }
        launch_multi_stage::<E, M>(client, problem, formats, plan, inputs)
    }
}

fn validate_input_counts<E>(
    problem: &ProblemComposition<E>,
    formats: &ProblemFormats,
    inputs: &GraphInputs,
) -> Result<(), Decline> {
    if inputs.inputs.len() != problem.inputs().len() {
        return Err(Decline::Unserved {
            why: "input tensor count does not match ProblemComposition inputs",
        });
    }
    if inputs.outputs.len() != problem.outputs().len() {
        return Err(Decline::Unserved {
            why: "output tensor count does not match ProblemComposition outputs",
        });
    }
    if inputs.scalars.len() < usize::from(problem.scalar_count) {
        return Err(Decline::Unserved {
            why: "runtime scalar count is smaller than composition scalar_count",
        });
    }
    for (idx, (&vid, tensor)) in problem.inputs().iter().zip(&inputs.inputs).enumerate() {
        let expected_elem = formats.inputs.get(idx).copied().unwrap_or(formats.accum);
        validate_tensor_matches_spec(problem, vid, expected_elem, tensor)?;
    }
    for (idx, (&vid, tensor)) in problem.outputs().iter().zip(&inputs.outputs).enumerate() {
        let expected_elem = formats.outputs.get(idx).copied().unwrap_or(formats.accum);
        validate_tensor_matches_spec(problem, vid, expected_elem, tensor)?;
    }
    Ok(())
}

fn validate_tensor_matches_spec<E>(
    problem: &ProblemComposition<E>,
    vid: ValueId,
    expected_elem: cubecl::ir::ElemType,
    tensor: &PlainTensor,
) -> Result<(), Decline> {
    let spec = problem.value(vid);
    if tensor.elem() != expected_elem {
        return Err(Decline::Unserved {
            why: "runtime tensor element type does not match prepared ProblemFormats",
        });
    }
    let shape = tensor.shape();
    if shape.len() != spec.dimensions.len() {
        return Err(Decline::Unserved {
            why: "runtime tensor rank does not match ProblemComposition ValueSpec",
        });
    }
    for (&actual, &dim) in shape.iter().zip(&spec.dimensions) {
        if actual != problem.space.extent(dim) {
            return Err(Decline::Unserved {
                why: "runtime tensor shape does not match ProblemComposition Space",
            });
        }
    }
    Ok(())
}

fn launch_multi_stage<
    E: Clone + PartialEq + Eq + core::hash::Hash + core::fmt::Debug + Send + Sync + 'static,
    M: MicrokernelSet<E>,
>(
    client: &Client,
    problem: &ProblemComposition<E>,
    formats: &ProblemFormats,
    plan: &PreparedPlan<E>,
    inputs: &GraphInputs,
) -> Result<(), Decline> {
    let cut = CutEnumerator::resolve(problem, formats, plan.settings.cut).ok_or(Decline::Broken {
        condition: "prepared plan cut resolves inside CutEnumerator",
        cause: None,
    })?;

    let mut live_tensors: HashMap<ValueId, PlainTensor> = HashMap::new();
    for (&vid, tensor) in problem.inputs().iter().zip(&inputs.inputs) {
        live_tensors.insert(vid, tensor.clone());
    }
    for (&vid, tensor) in problem.outputs().iter().zip(&inputs.outputs) {
        live_tensors.insert(vid, tensor.clone());
    }

    let mut scratch_handles = Vec::new();
    for &vid in &cut.scratch_values {
        live_tensors.entry(vid).or_insert_with(|| {
            let spec = problem.value(vid);
            let elem = formats.elem_for_value(problem, vid);
            let shape: Vec<usize> = spec
                .dimensions
                .iter()
                .map(|&d| problem.space.extent(d))
                .collect();
            let (handle, plain) = PlainTensor::empty_contiguous(client, shape.into(), elem);
            scratch_handles.push(handle);
            plain
        });
    }

    for ((stage_problem, value_map), prepared) in cut
        .launches
        .iter()
        .zip(&cut.value_maps)
        .zip(&plan.launches)
    {
        let stage_formats = formats.project_for_stage(problem, stage_problem, value_map);
        let stage_inputs: Vec<PlainTensor> = stage_problem
            .inputs()
            .iter()
            .map(|&lid| live_tensors[&value_map[usize::from(lid.0)]].clone())
            .collect();
        let stage_outputs: Vec<PlainTensor> = stage_problem
            .outputs()
            .iter()
            .map(|&lid| live_tensors[&value_map[usize::from(lid.0)]].clone())
            .collect();
        launch_stage::<E, M>(
            client,
            stage_problem,
            &stage_formats,
            prepared,
            &stage_inputs,
            &stage_outputs,
            &inputs.scalars,
        )?;
    }

    drop(scratch_handles);
    Ok(())
}

fn launch_stage<
    E: Clone + PartialEq + Eq + core::hash::Hash + core::fmt::Debug + Send + Sync + 'static,
    M: MicrokernelSet<E>,
>(
    client: &Client,
    problem: &ProblemComposition<E>,
    formats: &ProblemFormats,
    prepared: &PreparedLaunch<E>,
    stage_inputs: &[PlainTensor],
    stage_outputs: &[PlainTensor],
    scalars: &[f32],
) -> Result<(), Decline> {
    let launcher = prepared.grid.launcher(client, || {
        (prepared.partitioning.clone(), problem.space.clone())
    })?;

    let mut in_seq: SequenceArg<TileTensor<'static>> = SequenceArg::new();
    for (idx, (&vid, tensor)) in problem.inputs().iter().zip(stage_inputs).enumerate() {
        let spec = problem.value(vid);
        let elem = formats.inputs.get(idx).copied().unwrap_or(tensor.elem());
        let width = prepared.widths[usize::from(vid.0)];
        let bound = launcher
            .arg(tensor.binding().clone(), elem)
            .dimensions(&spec.dimensions)
            .vectorize(width)
            .build()?;
        in_seq.push(bound.arg());
    }

    let mut out_seq: SequenceArg<TileTensor<'static>> = SequenceArg::new();
    for (idx, (&vid, tensor)) in problem.outputs().iter().zip(stage_outputs).enumerate() {
        let spec = problem.value(vid);
        let elem = formats.outputs.get(idx).copied().unwrap_or(tensor.elem());
        let width = prepared.widths[usize::from(vid.0)];
        let bound = launcher
            .arg(tensor.binding().clone(), elem)
            .dimensions(&spec.dimensions)
            .vectorize(width)
            .build()?;
        out_seq.push(bound.arg());
    }

    let mut scalar_seq: SequenceArg<f32> = SequenceArg::new();
    for &s in scalars {
        scalar_seq.push(s);
    }

    let cube_count = prepared.grid.launch.cube_count.clone();
    let cube_dim = prepared.grid.launch.cube_dim;
    let part_arg = launcher.partitioning_arg();

    unsafe {
        match &prepared.blueprint {
            LaunchBlueprint::Unit(bp) => {
                unit_kernel::launch_unchecked::<E, M>(
                    client,
                    cube_count,
                    cube_dim,
                    in_seq,
                    out_seq,
                    scalar_seq,
                    part_arg,
                    bp.clone(),
                );
            }
            LaunchBlueprint::Plane(bp) => {
                plane_kernel::launch_unchecked::<E, M>(
                    client,
                    cube_count,
                    cube_dim,
                    in_seq,
                    out_seq,
                    scalar_seq,
                    part_arg,
                    bp.clone(),
                );
            }
            LaunchBlueprint::Cube(bp) => {
                cube_kernel::launch_unchecked::<E, M>(
                    client,
                    cube_count,
                    cube_dim,
                    in_seq,
                    out_seq,
                    scalar_seq,
                    part_arg,
                    bp.clone(),
                );
            }
        }
    }
    Ok(())
}
