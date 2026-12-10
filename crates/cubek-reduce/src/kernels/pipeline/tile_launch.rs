//! Prepared co-partitioned row-pipeline launch implementing [`TileLauncher`]:
//! [`RowPipelineTileLaunch`].

use crate::kernels::REDUCED;
use crate::kernels::pipeline::cube_row_pipeline::{
    CubeRowPipelineBlueprint, CubeRowPipelineRoutine,
};
use crate::kernels::pipeline::helpers::{
    build_bound_operand, build_unbound_operand, make_launcher,
};
use crate::kernels::pipeline::plane_row_pipeline::{
    PlaneRowPipelineBlueprint, PlaneRowPipelineRoutine,
};
use crate::kernels::pipeline::unit_row_pipeline::{
    UnitRowPipelineBlueprint, UnitRowPipelineRoutine,
};
use crate::kernels::pipeline::{RowPipelineProblem, RowStageProgramLaunch};
use cubecl::client::Client;
use cubecl::prelude::{LaunchArg, TensorBinding};
use cubecl::tile::launch::{
    Bound, Decline, DestinationLaunch, InputSlot, OperandPort, OwnerContract, StoredTileOperand,
    TileLaunchSpec, TileLauncher, TileOperand, Unbound,
};
use cubecl::tile::space::ComputeScope;
use cubecl::tile::{Geometry, Launcher};
use cubek_std::routine::Grid;

const INPUT_REQUIRES_OPERAND: Decline = Decline::Unserved {
    why: "this row pipeline launch has an unbound input and must be dispatched with launch_with_input",
};

const INPUT_SLOT_UNSERVED: Decline = Decline::Unserved {
    why: "this row pipeline launch accepts no caller-bound operand at that input slot",
};

/// Which fixed-kernel routine was prepared for a [`RowPipelineTileLaunch`].
pub(crate) enum PreparedRowPipeline {
    Unit(UnitRowPipelineBlueprint),
    Plane(PlaneRowPipelineBlueprint),
    Cube(CubeRowPipelineBlueprint),
}

impl PreparedRowPipeline {
    fn partitioning(&self) -> &cubecl::tile::Partitioning {
        match self {
            Self::Unit(bp) => &bp.partitioning,
            Self::Plane(bp) => &bp.partitioning,
            Self::Cube(bp) => &bp.partitioning,
        }
    }

    fn owner_scope(&self) -> ComputeScope {
        match self {
            Self::Unit(_) => UnitRowPipelineRoutine::OWNER_SCOPE,
            Self::Plane(_) => PlaneRowPipelineRoutine::OWNER_SCOPE,
            Self::Cube(_) => CubeRowPipelineRoutine::OWNER_SCOPE,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch<P: RowStageProgramLaunch, I: TileOperand, O: DestinationLaunch>(
        self,
        client: &Client,
        launcher: &Launcher,
        grid: &Grid,
        problem: &RowPipelineProblem,
        input: <I::Arg as LaunchArg>::RuntimeArg,
        out: O::Operand,
        program: P::Operand,
    ) {
        match self {
            Self::Unit(bp) => {
                UnitRowPipelineRoutine::launch::<P, I, O>(
                    client, launcher, grid, problem, &bp, input, out, program,
                );
            }
            Self::Plane(bp) => {
                PlaneRowPipelineRoutine::launch::<P, I, O>(
                    client, launcher, grid, problem, &bp, input, out, program,
                );
            }
            Self::Cube(bp) => {
                CubeRowPipelineRoutine::launch::<P, I, O>(
                    client, launcher, grid, problem, &bp, input, out, program,
                );
            }
        }
    }
}

enum RowPipelineInput {
    Bound(Box<Bound>),
    Unbound(Box<Unbound>),
}

/// Prepared co-partitioned row-pipeline launch implementing [`TileLauncher`], writing each row's
/// final elements through a caller-chosen [`DestinationLaunch`] with either a pre-bound input
/// buffer or a caller-bound [`TileOperand`] input at slot 0.
pub struct RowPipelineTileLaunch<P: RowStageProgramLaunch> {
    spec: TileLaunchSpec,
    client: Client,
    launcher: Launcher,
    grid: Grid,
    problem: RowPipelineProblem,
    prepared: PreparedRowPipeline,
    input: RowPipelineInput,
    out: Unbound,
    program: P::Operand,
}

impl<P: RowStageProgramLaunch> RowPipelineTileLaunch<P> {
    pub(crate) fn for_sink(
        client: &Client,
        problem: RowPipelineProblem,
        prepared: PreparedRowPipeline,
        grid: &Grid,
        input: TensorBinding,
        out_geometry: &Geometry,
        program: P::Operand,
    ) -> Result<Self, Decline> {
        let launcher = make_launcher(client, prepared.partitioning(), grid)?;
        let bound_in = build_bound_operand(&launcher, input, problem.elements.input, problem.axis)?;
        let out_unbound = build_unbound_operand(&launcher, out_geometry, problem.axis)?;
        let out_port = OperandPort {
            width_count: 1,
            element_count: out_unbound.geometry.shape().iter().product(),
            unbound: out_unbound.clone(),
        };
        let spec = TileLaunchSpec {
            inputs: vec![None],
            output: Some(out_port),
            owner_contract: OwnerContract {
                scope: prepared.owner_scope(),
                covered_axes: vec![REDUCED],
                uniform_consume: true,
            },
        };
        Ok(Self {
            spec,
            client: client.clone(),
            launcher,
            grid: grid.clone(),
            problem,
            prepared,
            input: RowPipelineInput::Bound(Box::new(bound_in)),
            out: out_unbound,
            program,
        })
    }

    pub(crate) fn unbound_io(
        client: &Client,
        problem: RowPipelineProblem,
        prepared: PreparedRowPipeline,
        grid: &Grid,
        in_geometry: &Geometry,
        out_geometry: &Geometry,
        program: P::Operand,
    ) -> Result<Self, Decline> {
        let launcher = make_launcher(client, prepared.partitioning(), grid)?;
        let in_unbound = build_unbound_operand(&launcher, in_geometry, problem.axis)?;
        let out_unbound = build_unbound_operand(&launcher, out_geometry, problem.axis)?;
        let in_port = OperandPort {
            width_count: 1,
            element_count: in_unbound.geometry.shape().iter().product(),
            unbound: in_unbound.clone(),
        };
        let out_port = OperandPort {
            width_count: 1,
            element_count: out_unbound.geometry.shape().iter().product(),
            unbound: out_unbound.clone(),
        };
        let spec = TileLaunchSpec {
            inputs: vec![Some(in_port)],
            output: Some(out_port),
            owner_contract: OwnerContract {
                scope: prepared.owner_scope(),
                covered_axes: vec![REDUCED],
                uniform_consume: true,
            },
        };
        Ok(Self {
            spec,
            client: client.clone(),
            launcher,
            grid: grid.clone(),
            problem,
            prepared,
            input: RowPipelineInput::Unbound(Box::new(in_unbound)),
            out: out_unbound,
            program,
        })
    }
}

impl<P: RowStageProgramLaunch> TileLauncher for RowPipelineTileLaunch<P> {
    fn spec(&self) -> &TileLaunchSpec {
        &self.spec
    }

    fn launch_into<O: DestinationLaunch>(
        self,
        sink: impl FnOnce(Unbound) -> O::Operand,
    ) -> Result<(), Decline> {
        let RowPipelineInput::Bound(bound_in) = self.input else {
            return Err(INPUT_REQUIRES_OPERAND);
        };
        let out_operand = sink(self.out);
        self.prepared.launch::<P, StoredTileOperand, O>(
            &self.client,
            &self.launcher,
            &self.grid,
            &self.problem,
            (*bound_in).arg(),
            out_operand,
            self.program,
        );
        Ok(())
    }

    fn launch_with_input<I: TileOperand, O: DestinationLaunch>(
        self,
        slot: InputSlot,
        input: impl FnOnce(Unbound) -> <I::Arg as LaunchArg>::RuntimeArg,
        sink: impl FnOnce(Unbound) -> O::Operand,
    ) -> Result<(), Decline> {
        if slot.index != 0 {
            return Err(INPUT_SLOT_UNSERVED);
        }
        let RowPipelineInput::Unbound(in_unbound) = self.input else {
            return Err(INPUT_SLOT_UNSERVED);
        };
        let in_arg = input(*in_unbound);
        let out_operand = sink(self.out);
        self.prepared.launch::<P, I, O>(
            &self.client,
            &self.launcher,
            &self.grid,
            &self.problem,
            in_arg,
            out_operand,
            self.program,
        );
        Ok(())
    }
}
