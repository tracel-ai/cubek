//! The sort routine trait, the tensors a launch binds, and the launch of one routine.

use crate::kernels::SortRoutineProblem;
use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::TensorBinding;
use cubecl::tile::launch::{Bound, Decline};
use cubecl::tile::{Launcher, Partitioning};
use cubek_microkernel::sort::SortWorkItem;
use cubek_std::Hardware;
use cubek_std::routine::{ADMITTED_PLAN_RUNS, Breakable, Grid, Routine};

/// A routine of this kind: it prepares a launch and launches it on the tensors of one sort.
///
/// # Assumptions
///
/// [`dispatch`](Self::dispatch) is handed the binding [`bind`](Self::bind) returned for the same
/// tensors, blueprint and grid.
///
/// # Guarantees
///
/// [`dispatch`](Self::dispatch) launches whatever it is handed: every refusal of a launch is met
/// while preparing or binding, before its kernel launches.
pub trait SortRoutine: Routine<Problem = SortRoutineProblem> {
    /// `tensors` bound as `blueprint` states them, on `grid`.
    ///
    /// # Errors
    ///
    /// As [`SortTensors::bind`].
    fn bind(
        &self,
        tensors: &SortTensors,
        blueprint: &Self::Blueprint,
        grid: &Grid,
    ) -> Result<SortBinding, Decline>;

    /// Launch the kernel `blueprint` compiles, on `grid`, sorting `binding`, `tensors` as
    /// [`bind`](Self::bind) bound them.
    fn dispatch(
        &self,
        tensors: &SortTensors,
        binding: SortBinding,
        blueprint: Self::Blueprint,
        grid: Grid,
    );
}

/// `tensors` sorted by `routine` at `settings` on `hw`.
///
/// # Errors
///
/// Why the routine cannot run the problem here.
pub fn launch_sort_routine<R: SortRoutine>(
    routine: &R,
    hw: &Hardware,
    tensors: &SortTensors,
    settings: &R::Settings,
) -> Result<(), Decline> {
    let (blueprint, grid) = R::prepare(hw, tensors.problem(), settings)?;
    let binding = routine.bind(tensors, &blueprint, &grid)?;
    routine.dispatch(tensors, binding, blueprint, grid);
    Ok(())
}

/// The input and outputs of one sort, and the problem they state.
#[derive(Clone)]
pub struct SortTensors {
    client: Client,
    input: TensorBinding,
    values: TensorBinding,
    indices: Option<TensorBinding>,
    problem: SortRoutineProblem,
}

impl SortTensors {
    /// `input`, stored in `element`, sorted along `axis` into `values` and, where given, the
    /// positions the values came from into `indices`, stored in the element beside it.
    pub fn new(
        client: &Client,
        input: TensorBinding,
        values: TensorBinding,
        indices: Option<(TensorBinding, ElemType)>,
        axis: usize,
        descending: bool,
        element: ElemType,
    ) -> Self {
        // A flex32 is stored as an f32 and a sort computes nothing in it, so it is sorted as one:
        // the CUDA compiler builds no flex32 constant.
        let element = match element {
            ElemType::Float(FloatKind::Flex32) => ElemType::Float(FloatKind::F32),
            element => element,
        };
        let item = SortWorkItem {
            element,
            index: indices.as_ref().map(|&(_, index)| index),
            descending,
        };
        let problem = SortRoutineProblem::new(&input.shape, axis, item);
        Self {
            client: client.clone(),
            input,
            values,
            indices: indices.map(|(indices, _)| indices),
            problem,
        }
    }

    pub fn problem(&self) -> &SortRoutineProblem {
        &self.problem
    }

    pub fn client(&self) -> &Client {
        &self.client
    }

    /// Every tensor bound on `grid` one value wide, each dim labelled by
    /// [`SortRoutineProblem::labelled`] and placed by `partitioning`, which the kernel compiles
    /// with every extent left to the launch.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the tile engine refuses what the routine prepared.
    pub fn bind(&self, partitioning: &Partitioning, grid: &Grid) -> Result<SortBinding, Decline> {
        let launcher = grid.launcher(&self.client, || {
            (
                partitioning.clone().all_dynamic(),
                partitioning.space().clone(),
            )
        })?;
        let bound = |binding: &TensorBinding, element: ElemType| {
            let (binding, dimensions) = self.problem.labelled(binding.clone());
            launcher
                .arg(binding, element)
                .dimensions(&dimensions)
                .vectorize(1)
                .build()
                .or_broken(ADMITTED_PLAN_RUNS)
        };
        let item = self.problem.item;
        let input = bound(&self.input, item.element)?;
        let values = bound(&self.values, item.element)?;
        let indices = match (&self.indices, item.index) {
            (Some(indices), Some(index)) => Some(bound(indices, index)?),
            _ => None,
        };
        Ok(SortBinding {
            launcher,
            input,
            values,
            indices,
        })
    }
}

/// The tensors of one launch, bound, and the launcher they were bound through.
pub struct SortBinding {
    pub launcher: Launcher,
    pub input: Bound,
    pub values: Bound,
    pub indices: Option<Bound>,
}
