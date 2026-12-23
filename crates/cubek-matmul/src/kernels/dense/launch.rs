use crate::kernels::MatmulBinding;
use crate::kernels::tensor::{PlainTensor, StoredTensor};
use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubek_microkernel::matmul::cube::MatmulCubeWrite;
use cubek_microkernel::matmul::{MatmulMicrokernel, MatmulRowsKind};
use cubek_std::Hardware;

use crate::kernels::{
    MATMUL_TENSORS_READ_FOR_OTHER_ROWS, MatmulBlueprint, MatmulIndexTable, MatmulOutput,
    MatmulRoutineProblem, MatmulSinkLaunch, MatmulTensors,
};
use cubecl::tile::{
    Launcher, TileTensorLaunch,
    kind::Write,
    launch::{Buffered, DestinationLaunch},
};
use cubek_std::routine::{Grid, Routine};

/// What a launch that allocated its output hands back.
const ALLOCATED: &str = "a launch allocating its output hands it back";

/// A routine around microkernel `M`, laying out shared memory as `SM`: it prepares a
/// [`MatmulBlueprint`] and launches it on tensors, each as it is stored ([`StoredTensor`]).
///
/// Every method is an associated function on the routine's marker type (no `&self` state).
///
/// # Assumptions
///
/// - Every method taking `hw` and `client` is handed `hw` describing `client`'s device, with all
///   operand tensors living on `client`.
/// - [`bind_extras`](Self::bind_extras) is handed tensors a launch holding its rows as
///   [`ROWS_KIND`](Self::ROWS_KIND) says reads ([`MatmulTensors::is_read_for`]).
/// - [`dispatch`](Self::dispatch) is handed the binding [`MatmulTensors::bind`] and the extras
///   [`bind_extras`](Self::bind_extras) returned for the same tensors, blueprint and grid.
///
/// # Guarantees
///
/// - [`dispatch`](Self::dispatch) launches whatever it is handed: every refusal of a launch is
///   met while binding, before its kernel launches.
pub trait MatmulRoutine<M: MatmulMicrokernel, SM = ()>:
    Routine<Problem = MatmulRoutineProblem, Microkernel = M, Blueprint = MatmulBlueprint<M, SM>>
{
    /// How its launches hold a product's rows: every row whole, compiled into the kernel, or a
    /// tile of them a box.
    const ROWS_KIND: MatmulRowsKind;

    /// How the routine's cubes reach the output.
    const WRITE: MatmulCubeWrite = MatmulCubeWrite::Replace;

    /// Whether every byte of `rhs` is read strictly once per launch, so `rhs` (and any attached
    /// non-scalar scale buffers) should use evict-first streaming global loads while `lhs` stays
    /// cached across cubes.
    const STREAMING_RHS: bool = false;

    /// What its kernel reads beside the three operands its tensors bind, bound with them before
    /// its kernel launches: `()` for a kernel that reads nothing more.
    type Extras;

    /// What its kernel reads beside `tensors`' operands, bound under `launcher` as `blueprint`
    /// states it: what [`dispatch`](Self::dispatch) launches beside them.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where binding finds false what `prepare` claimed of the launch.
    fn bind_extras<Out: MatmulOutput>(
        tensors: &MatmulTensors<Out>,
        launcher: &Launcher,
        blueprint: &MatmulBlueprint<M, SM>,
    ) -> Result<Self::Extras, Decline>;

    /// Launch the kernel `blueprint` compiles, on `grid`, over `binding` and `extras`, its kernel
    /// reaching the output through the destination `O`, whatever `tensors`' output is.
    fn dispatch<O: DestinationLaunch, Out: MatmulOutput>(
        tensors: &MatmulTensors<Out>,
        binding: MatmulBinding<O::Operand, TileTensorLaunch, TileTensorLaunch>,
        extras: Self::Extras,
        blueprint: MatmulBlueprint<M, SM>,
        grid: Grid,
    );

    /// Launch the kernel `blueprint` compiles, on `grid`, replacing `tensors`' output buffer.
    ///
    /// # Errors
    ///
    /// [`MATMUL_TENSORS_READ_FOR_OTHER_ROWS`], and as [`MatmulTensors::bind`] and
    /// [`bind_extras`](Self::bind_extras).
    fn dispatch_into_buffer(
        tensors: &MatmulTensors,
        blueprint: MatmulBlueprint<M, SM>,
        grid: Grid,
    ) -> Result<(), Decline> {
        if !tensors.is_read_for(Self::ROWS_KIND) {
            return Err(MATMUL_TENSORS_READ_FOR_OTHER_ROWS);
        }
        let binding = tensors
            .bind(&blueprint, &grid)?
            .with_streaming_rhs(Self::STREAMING_RHS)
            .map_out(|out| (out, Write::Replace));
        let extras = Self::bind_extras(tensors, &binding.launcher, &blueprint)?;
        Self::dispatch::<Buffered, _>(tensors, binding, extras, blueprint, grid);
        Ok(())
    }

    /// `lhs · rhs` on `client`'s device, prepared for `hw` at `settings`.
    fn launch_on(
        hw: &Hardware,
        client: &Client,
        lhs: StoredTensor,
        rhs: StoredTensor,
        settings: &Self::Settings,
    ) -> Result<TensorHandle, Decline> {
        let tensors = MatmulTensors::new(client, lhs, rhs, Self::ROWS_KIND)?;
        let (blueprint, grid) = Self::prepare(hw, &tensors.problem(), settings)?;
        Self::dispatch_into_buffer(&tensors, blueprint, grid)?;
        Ok(tensors.into_out().expect(ALLOCATED))
    }

    /// `lhs · rhs` prepared at `settings` for a caller-bound sink.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if [`MatmulTensors::sink`], [`Routine::prepare`], or
    /// [`MatmulSinkLaunch::new`] declines the launch.
    fn sink_launch_on(
        hw: &Hardware,
        client: &Client,
        lhs: StoredTensor,
        rhs: StoredTensor,
        settings: &Self::Settings,
    ) -> Result<MatmulSinkLaunch<Self, M, SM>, Decline>
    where
        Self: Sized,
    {
        let tensors = MatmulTensors::sink(client, lhs, rhs, Self::ROWS_KIND)?;
        let (blueprint, grid) = Self::prepare(hw, &tensors.problem(), settings)?;
        MatmulSinkLaunch::new(tensors, blueprint, grid)
    }

    /// [`sink_launch_on`](Self::sink_launch_on) whose sink writes in `out` rather than the
    /// element inferred from the inputs.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if [`MatmulTensors::sink_written_in`], [`Routine::prepare`], or
    /// [`MatmulSinkLaunch::new`] declines the launch.
    fn sink_launch_written_in_on(
        hw: &Hardware,
        client: &Client,
        lhs: StoredTensor,
        rhs: StoredTensor,
        out: ElemType,
        settings: &Self::Settings,
    ) -> Result<MatmulSinkLaunch<Self, M, SM>, Decline>
    where
        Self: Sized,
    {
        let tensors = MatmulTensors::sink_written_in(client, lhs, rhs, out, Self::ROWS_KIND)?;
        let (blueprint, grid) = Self::prepare(hw, &tensors.problem(), settings)?;
        MatmulSinkLaunch::new(tensors, blueprint, grid)
    }

    /// `lhs · rhs` on `client`'s device written into caller-allocated `out`.
    fn launch_into(
        hw: &Hardware,
        client: &Client,
        lhs: StoredTensor,
        rhs: StoredTensor,
        out: PlainTensor,
        settings: &Self::Settings,
    ) -> Result<(), Decline> {
        let tensors = MatmulTensors::writing_into(client, lhs, rhs, out, Self::ROWS_KIND)?;
        let (blueprint, grid) = Self::prepare(hw, &tensors.problem(), settings)?;
        Self::dispatch_into_buffer(&tensors, blueprint, grid)
    }

    /// `lhs · rhs` on `client`'s device with per-batch index `table`, written into `out`.
    #[allow(clippy::too_many_arguments)]
    fn launch_indexed_into(
        hw: &Hardware,
        client: &Client,
        lhs: StoredTensor,
        rhs: StoredTensor,
        table: MatmulIndexTable,
        out: PlainTensor,
        settings: &Self::Settings,
    ) -> Result<(), Decline> {
        let tensors = MatmulTensors::indexed(client, lhs, rhs, table, out, Self::ROWS_KIND)?;
        let (blueprint, grid) = Self::prepare(hw, &tensors.problem(), settings)?;
        Self::dispatch_into_buffer(&tensors, blueprint, grid)
    }

    /// `lhs · rhs` at the first of the routine's own settings that prepares a launch on `hw`.
    fn launch_first_served_on(
        hw: &Hardware,
        client: &Client,
        lhs: StoredTensor,
        rhs: StoredTensor,
    ) -> Result<TensorHandle, Decline> {
        let tensors = MatmulTensors::new(client, lhs, rhs, Self::ROWS_KIND)?;
        let (blueprint, grid) = Self::prepare_first_served(hw, &tensors.problem())?;
        Self::dispatch_into_buffer(&tensors, blueprint, grid)?;
        Ok(tensors.into_out().expect(ALLOCATED))
    }

    /// [`launch_first_served_on`](Self::launch_first_served_on) into an output of `out`.
    fn launch_first_served_in_on(
        hw: &Hardware,
        client: &Client,
        lhs: StoredTensor,
        rhs: StoredTensor,
        out: ElemType,
    ) -> Result<TensorHandle, Decline> {
        let tensors = MatmulTensors::written_in(client, lhs, rhs, out)?;
        let (blueprint, grid) = Self::prepare_first_served(hw, &tensors.problem())?;
        Self::dispatch_into_buffer(&tensors, blueprint, grid)?;
        Ok(tensors.into_out().expect(ALLOCATED))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{UnitRegistersMatmulRoutine, UnitRegistersMatmulRoutineSettings};
    use cubecl::ir::FloatKind;
    use cubecl::tile::launch::SinkLaunch;
    use cubek_test_utils::client;

    fn zeros(shape: &[usize]) -> StoredTensor {
        let element = ElemType::Float(FloatKind::F32);
        StoredTensor::plain(PlainTensor::from_handle(TensorHandle::zeros(
            &client(),
            shape.to_vec(),
            element,
        )))
    }

    #[test]
    fn tensors_read_for_other_rows_decline() {
        let (client, hw) = (client(), Hardware::from_client(&client()));
        let tensors = |rows_kind| {
            MatmulTensors::new(&client, zeros(&[4, 8]), zeros(&[8, 16]), rows_kind)
                .expect("dense float operands")
        };
        let (blueprint, grid) = UnitRegistersMatmulRoutine::prepare_first_served(
            &hw,
            &tensors(MatmulRowsKind::Tiled).problem(),
        )
        .expect("the unit routine serves a small product");

        let declined = UnitRegistersMatmulRoutine::dispatch_into_buffer(
            &tensors(MatmulRowsKind::Whole),
            blueprint,
            grid,
        )
        .err();

        assert_eq!(declined, Some(MATMUL_TENSORS_READ_FOR_OTHER_ROWS));
    }

    #[test]
    fn sink_launch_written_in_on_prepares_sink() {
        let (client, hw) = (client(), Hardware::from_client(&client()));
        let f32 = ElemType::Float(FloatKind::F32);
        let out_elem = [
            ElemType::Float(FloatKind::F64),
            ElemType::Float(FloatKind::F16),
            ElemType::Float(FloatKind::BF16),
            f32,
        ]
        .into_iter()
        .find(|&elem| PlainTensor::elem_runs_on(&client, elem))
        .expect("at least f32 runs on the test device");

        let sink = UnitRegistersMatmulRoutine::sink_launch_written_in_on(
            &hw,
            &client,
            zeros(&[4, 8]),
            zeros(&[8, 16]),
            out_elem,
            &UnitRegistersMatmulRoutineSettings::DEFAULT,
        )
        .expect("unit registers routine prepares a sink with explicit output element");

        assert_eq!(sink.elements(), 4 * 16);
    }

    #[test]
    fn sink_launch_written_in_on_declines_when_prepare_declines() {
        use crate::kernels::{
            CubeStagedTmaStoredMatmulRoutine, CubeStagedTmaStoredMatmulRoutineSettings,
        };
        use cubecl::tile::space::CubeOrder;
        use cubek_microkernel::matmul::cube::CubeStagedMatmulMicrokernelSettings;

        let (client, hw) = (client(), Hardware::from_client(&client()));
        let settings = CubeStagedTmaStoredMatmulRoutineSettings {
            microkernel: CubeStagedMatmulMicrokernelSettings::DEFAULT,
            filling_planes: 0,
            cube_order: CubeOrder::RowMajor,
        };
        let declined = CubeStagedTmaStoredMatmulRoutine::sink_launch_written_in_on(
            &hw,
            &client,
            zeros(&[4, 8]),
            zeros(&[8, 16]),
            ElemType::Float(FloatKind::F32),
            &settings,
        )
        .err();

        assert!(matches!(
            declined,
            Some(
                Decline::Unserved { .. }
                    | Decline::DeviceLacks { .. }
                    | Decline::FormatUnserved { .. }
                    | Decline::ShapeUnserved { .. }
                    | Decline::InputUnserved { .. }
            )
        ));
    }
}
