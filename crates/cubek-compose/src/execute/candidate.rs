//! Launchable [`ComposedCandidate`] binding one [`PreparedPlan`] to a [`MicrokernelSet`].

use core::marker::PhantomData;
use std::collections::HashMap;

use cubecl::client::Client;
use cubecl::prelude::{ComptimeOptionArgs, SequenceArg};
use cubecl::tile::TileTensor;
use cubecl::tile::launch::Decline;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::routine::{ADMITTED_PLAN_RUNS, Breakable};
use cubek_std::scope::Scope;
use cubek_std::tensor::PlainTensor;
use cubek_std::workspace::WorkspaceSpec;

use crate::execute::GraphInputs;
use crate::expand::{MicrokernelSet, StandardMicrokernelSet};
use crate::plan::{PreparedLaunch, PreparedPlan, legal_cuts};
use crate::problem::{ProblemComposition, ValueId};
use crate::routines::{cube_kernel, hypercube_kernel, plane_kernel, unit_kernel};

/// A prepared, launchable candidate for one [`ProblemComposition`] under [`MicrokernelSet`] `M`.
///
/// Holds all host-prepared launches (one for a single-kernel fusion, multiple for a cut plan),
/// ready for direct dispatch or autotune racing without re-running host planning.
#[derive(Debug, Clone)]
pub struct ComposedCandidate<E = (), M = StandardMicrokernelSet> {
    problem: ProblemComposition<E>,
    plan: PreparedPlan<E>,
    _microkernels: PhantomData<M>,
}

impl<E, M> ComposedCandidate<E, M> {
    /// Wrap a prepared `plan` for `problem`.
    pub fn new(problem: ProblemComposition<E>, plan: PreparedPlan<E>) -> Self {
        Self {
            problem,
            plan,
            _microkernels: PhantomData,
        }
    }

    /// Borrow the underlying [`PreparedPlan`].
    pub fn plan(&self) -> &PreparedPlan<E> {
        &self.plan
    }

    /// Borrow the normalized [`ProblemComposition`] this candidate implements.
    pub fn problem(&self) -> &ProblemComposition<E> {
        &self.problem
    }

    /// Aggregate hardware estimate across all launches in this plan (leading launch estimate for
    /// single-launch plans).
    pub fn estimate(&self) -> Option<&KernelEstimate> {
        self.plan.launches.first().map(|s| &s.estimate)
    }

    /// Total workspace requirement across all launches in this plan.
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
    /// Returns [`Decline::Unserved`] if tensor counts do not match the composition, or
    /// [`Decline::Broken`] if the runtime rejects a previously admitted binding.
    pub fn launch(&self, client: &Client, inputs: &GraphInputs) -> Result<(), Decline> {
        let expected_inputs = self.problem.inputs();
        let expected_outputs = self.problem.outputs();
        if inputs.inputs.len() != expected_inputs.len() {
            return Err(Decline::Unserved {
                why: "input tensor count does not match ProblemComposition inputs",
            });
        }
        if inputs.outputs.len() != expected_outputs.len() {
            return Err(Decline::Unserved {
                why: "output tensor count does not match ProblemComposition outputs",
            });
        }

        // Single-launch fast path (zero intermediate allocations).
        if self.plan.launches.len() == 1 {
            return launch_stage::<E, M>(
                client,
                &self.problem,
                &self.plan.launches[0],
                &inputs.inputs,
                &inputs.outputs,
                &inputs.scalars,
            );
        }

        // Multi-launch cut path: materialize cut-edge scratch buffers and dispatch sequentially.
        let cuts = legal_cuts(&self.problem);
        let cut = cuts
            .get(usize::from(self.plan.settings.cut_index))
            .ok_or(Decline::Broken {
                condition: "prepared plan cut_index is inside legal_cuts",
                cause: None,
            })?;

        let mut live_tensors: HashMap<ValueId, PlainTensor> = HashMap::new();
        for (&vid, tensor) in expected_inputs.iter().zip(&inputs.inputs) {
            live_tensors.insert(vid, tensor.clone());
        }
        for (&vid, tensor) in expected_outputs.iter().zip(&inputs.outputs) {
            live_tensors.insert(vid, tensor.clone());
        }

        let mut scratch_handles = Vec::new();
        for &vid in &cut.scratch_values {
            live_tensors.entry(vid).or_insert_with(|| {
                let spec = self.problem.value(vid);
                let shape: Vec<usize> = spec
                    .dimensions
                    .iter()
                    .map(|&d| self.problem.space.extent(d))
                    .collect();
                let (handle, plain) =
                    PlainTensor::empty_contiguous(client, shape.into(), spec.elem);
                scratch_handles.push(handle);
                plain
            });
        }

        for ((stage_problem, value_map), prepared) in cut
            .launches
            .iter()
            .zip(&cut.value_maps)
            .zip(&self.plan.launches)
        {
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
                prepared,
                &stage_inputs,
                &stage_outputs,
                &inputs.scalars,
            )?;
        }

        drop(scratch_handles);
        Ok(())
    }
}

/// Bind every input/output tensor of one prepared stage through `Grid::launcher` and invoke its
/// scope's Launch Function.
fn launch_stage<
    E: Clone + PartialEq + Eq + core::hash::Hash + core::fmt::Debug + Send + Sync + 'static,
    M: MicrokernelSet<E>,
>(
    client: &Client,
    problem: &ProblemComposition<E>,
    prepared: &PreparedLaunch<E>,
    stage_inputs: &[PlainTensor],
    stage_outputs: &[PlainTensor],
    scalars: &[f32],
) -> Result<(), Decline> {
    let blueprint = &prepared.blueprint;
    let launcher = prepared
        .grid
        .launcher(client, || (blueprint.partitioning.clone(), problem.space.clone()))?;

    let mut in_seq: SequenceArg<TileTensor<'static>> = SequenceArg::new();
    for (&vid, tensor) in problem.inputs().iter().zip(stage_inputs) {
        let spec = problem.value(vid);
        let width = blueprint.widths[usize::from(vid.0)];
        let bound = launcher
            .arg(tensor.binding().clone(), spec.elem)
            .dimensions(&spec.dimensions)
            .vectorize(width)
            .build()
            .or_broken(ADMITTED_PLAN_RUNS)?;
        in_seq.push(bound.arg());
    }

    let mut out_seq: SequenceArg<TileTensor<'static>> = SequenceArg::new();
    for (&vid, tensor) in problem.outputs().iter().zip(stage_outputs) {
        let spec = problem.value(vid);
        let width = blueprint.widths[usize::from(vid.0)];
        let bound = launcher
            .arg(tensor.binding().clone(), spec.elem)
            .dimensions(&spec.dimensions)
            .vectorize(width)
            .build()
            .or_broken(ADMITTED_PLAN_RUNS)?;
        out_seq.push(bound.arg());
    }

    let mut scalar_seq: SequenceArg<f32> = SequenceArg::new();
    for &s in scalars {
        scalar_seq.push(s);
    }

    let cube_count = prepared.grid.launch.cube_count.clone();
    let cube_dim = prepared.grid.launch.cube_dim;
    let part_arg = launcher.partitioning_arg();

    // SAFETY: every input and output is bound through `launcher.arg(...).build()`, which validates
    // shapes, alignments, and vector widths and masks overhangs; `prepared.grid` was admitted by
    // `Grid::new` against the device's hardware limits.
    unsafe {
        match prepared.scope {
            Scope::Unit | Scope::UnitGroup(_) => {
                unit_kernel::launch_unchecked::<E, M>(
                    client,
                    cube_count,
                    cube_dim,
                    in_seq,
                    out_seq,
                    scalar_seq,
                    part_arg,
                    blueprint.clone(),
                );
            }
            Scope::Plane | Scope::PlaneGroup(_) => {
                plane_kernel::launch_unchecked::<E, M>(
                    client,
                    cube_count,
                    cube_dim,
                    in_seq,
                    out_seq,
                    scalar_seq,
                    part_arg,
                    blueprint.clone(),
                );
            }
            Scope::Cube | Scope::CubeGroup(_) => {
                cube_kernel::launch_unchecked::<E, M>(
                    client,
                    cube_count,
                    cube_dim,
                    in_seq,
                    out_seq,
                    scalar_seq,
                    part_arg,
                    blueprint.clone(),
                );
            }
            Scope::Hypercube => {
                let partials: SequenceArg<TileTensor<'static>> = SequenceArg::new();
                hypercube_kernel::launch_unchecked::<E, M>(
                    client,
                    cube_count,
                    cube_dim,
                    in_seq,
                    out_seq,
                    scalar_seq,
                    partials,
                    ComptimeOptionArgs::None,
                    part_arg,
                    blueprint.clone(),
                );
            }
        }
    }

    Ok(())
}
