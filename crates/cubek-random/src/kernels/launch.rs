//! Operands ([`RandomTensor`], [`RandomBinding`]) and composable launch for coordinate-seeded
//! pseudorandom draws.

use crate::kernels::{RandomProblem, VALUES};
use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::prelude::TensorBinding;
use cubecl::tile::Launcher;
use cubecl::tile::kind::Write;
use cubecl::tile::launch::{Bound, Buffered, Decline};
use cubecl::tile::layout::ElemAlignment;
use cubecl::zspace::{Shape, Strides, Tiling};
use cubek_compose::settings::ScopeSettings;
use cubek_compose::{KernelOperandsLaunch, LaunchOperands, PreparedLaunch};
use cubek_std::Hardware;
use cubek_std::operand::PrngDistribution;
use cubek_std::routine::{ADMITTED_PLAN_RUNS, Breakable};

/// The output of pseudorandom draws and the [`RandomProblem`] it states.
#[derive(Clone)]
pub struct RandomTensor {
    client: Client,
    output: TensorBinding,
    problem: RandomProblem,
}

impl RandomTensor {
    /// `output`, stored in `element`, filled with draws from `distribution`.
    pub fn new(
        client: &Client,
        output: TensorBinding,
        element: ElemType,
        distribution: PrngDistribution,
    ) -> Self {
        let output = flattened(output);
        let start_bytes = output.handle.offset_start.unwrap_or(0);
        let problem = RandomProblem {
            values: output.shape.iter().product(),
            element,
            distribution,
            alignment: ElemAlignment::new(&output.shape, &output.strides),
            start_bytes,
        };
        Self {
            client: client.clone(),
            output,
            problem,
        }
    }

    pub fn problem(&self) -> &RandomProblem {
        &self.problem
    }

    pub fn client(&self) -> &Client {
        &self.client
    }

    /// The output bound on `prepared`, every dim of it projected onto `VALUES`.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the tile engine refuses what preparation admitted.
    pub fn bind(&self, prepared: &PreparedLaunch) -> Result<RandomBinding, Decline> {
        let launcher = prepared.launcher(&self.client)?;
        let width = prepared.width();
        let output = launcher
            .arg(self.output.clone(), self.problem.element)
            .dimensions(&vec![VALUES; self.output.shape.len()])
            .vectorize(width)
            .build()
            .or_broken(ADMITTED_PLAN_RUNS)?;
        Ok(RandomBinding { launcher, output })
    }

    /// Prepares, binds, and launches pseudorandom generation on `hw` at `settings` through
    /// `cubek-compose`.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] when preparation declines on `hw` or the tile engine refuses the bound
    /// output.
    pub fn launch(
        &self,
        hw: &Hardware,
        settings: &ScopeSettings,
        params: [f32; 2],
        seeds: [u32; 4],
    ) -> Result<(), Decline> {
        let prepared = PreparedLaunch::prepare_composable(hw, &self.problem, settings)?;
        let binding = self.bind(&prepared)?;
        let elem = self.problem.element;
        prepared.execute::<Buffered>(
            &self.client,
            LaunchOperands {
                partitioning: binding.launcher.partitioning_arg(),
                operands: KernelOperandsLaunch::scalars_only(&params, &seeds),
                elements: [elem, elem, elem, elem],
                output_width_count: prepared.width(),
            },
            (binding.output, Write::Replace),
            None,
        )
    }
}

/// `output` as one dim when its values fill a run of the buffer with no gap, in any order of its
/// dims: a draw does not care where a value lies, and one dim is addressed as it is counted, with
/// no division per write to recover the coordinates of every dim. Any other output keeps its dims.
fn flattened(output: TensorBinding) -> TensorBinding {
    let mut dims: Vec<(usize, usize)> = output
        .shape
        .iter()
        .zip(output.strides.iter())
        .map(|(&size, &stride)| (stride, size))
        .filter(|&(_, size)| size != 1)
        .collect();
    dims.sort_unstable();
    let mut run = 1;
    for &(stride, size) in &dims {
        if stride != run {
            return output;
        }
        run *= size;
    }
    if output.tiling != Tiling::UNTILED || output.shape.len() == 1 {
        return output;
    }
    let values = output.shape.iter().product();
    TensorBinding {
        shape: Shape::new([values]),
        strides: Strides::new(&[1]),
        ..output
    }
}

/// The output of one launch, bound, and the launcher it was bound through.
pub struct RandomBinding {
    pub launcher: Launcher,
    pub output: Bound,
}
