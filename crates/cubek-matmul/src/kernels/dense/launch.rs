use crate::kernels::MatmulBinding;
use crate::kernels::tensor::{PlainTensor, StoredTensor};
use core::marker::PhantomData;
use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubek_microkernel::matmul::cube::MatmulCubeWrite;
use cubek_microkernel::matmul::{MatmulMicrokernel, MatmulRowsKind};
use cubek_std::Hardware;

use crate::kernels::{
    MATMUL_TENSORS_READ_FOR_OTHER_ROWS, MatmulBlueprint, MatmulIndexTable, MatmulOutput,
    MatmulRoutineProblem, MatmulSinkOutput, MatmulTensors,
};
use cubecl::tile::{
    Launcher, TileTensorLaunch,
    kind::Write,
    launch::{Buffered, DestinationLaunch, SinkLaunch, Unbound},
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
/// [`bind_extras`](Self::bind_extras) is handed tensors a launch holding its rows as
/// [`ROWS_KIND`](Self::ROWS_KIND) says reads ([`MatmulTensors::is_read_for`]), and
/// [`dispatch`](Self::dispatch) the binding [`MatmulTensors::bind`] and the extras
/// [`bind_extras`](Self::bind_extras) returned for the same tensors, blueprint and grid.
///
/// # Guarantees
///
/// [`dispatch`](Self::dispatch) launches whatever it is handed: every refusal of a launch is met
/// while binding, before its kernel launches.
pub trait MatmulRoutine<M: MatmulMicrokernel, SM = ()>:
    Routine<Problem = MatmulRoutineProblem, Microkernel = M, Blueprint = MatmulBlueprint<M, SM>>
{
    /// How its launches hold a product's rows: every row whole, compiled into the kernel, or a
    /// tile of them a box.
    const ROWS_KIND: MatmulRowsKind;

    /// How the routine's cubes reach the output.
    const WRITE: MatmulCubeWrite = MatmulCubeWrite::Replace;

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

    /// `lhs · rhs` on `client`'s device, prepared for `hw` at `settings` for a caller-bound sink.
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
        lhs: PlainTensor,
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

/// A product prepared for a sink the caller builds afterwards.
pub struct MatmulSinkLaunch<R: MatmulRoutine<M, SM>, M: MatmulMicrokernel, SM = ()> {
    tensors: MatmulTensors<MatmulSinkOutput>,
    blueprint: MatmulBlueprint<M, SM>,
    grid: Grid,
    binding: MatmulBinding<Unbound, TileTensorLaunch, TileTensorLaunch>,
    extras: R::Extras,
    _routine: PhantomData<R>,
}

impl<R: MatmulRoutine<M, SM>, M: MatmulMicrokernel, SM> MatmulSinkLaunch<R, M, SM> {
    /// `tensors`' product on routine `R`, launched as `blueprint` and `grid` state it, its
    /// operands bound now.
    ///
    /// # Errors
    ///
    /// [`MATMUL_TENSORS_READ_FOR_OTHER_ROWS`], and as [`MatmulTensors::bind`] and
    /// [`MatmulRoutine::bind_extras`].
    pub fn new(
        tensors: MatmulTensors<MatmulSinkOutput>,
        blueprint: MatmulBlueprint<M, SM>,
        grid: Grid,
    ) -> Result<Self, Decline> {
        if !tensors.is_read_for(R::ROWS_KIND) {
            return Err(MATMUL_TENSORS_READ_FOR_OTHER_ROWS);
        }
        let binding = tensors.bind(&blueprint, &grid)?;
        let extras = R::bind_extras(&tensors, &binding.launcher, &blueprint)?;
        Ok(Self {
            tensors,
            blueprint,
            grid,
            binding,
            extras,
            _routine: PhantomData,
        })
    }
}

impl<R, M, SM> core::fmt::Debug for MatmulSinkLaunch<R, M, SM>
where
    R: MatmulRoutine<M, SM>,
    M: MatmulMicrokernel + core::fmt::Debug,
    SM: core::fmt::Debug,
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("MatmulSinkLaunch")
            .field("tensors", &self.tensors)
            .field("blueprint", &self.blueprint)
            .field("grid", &self.grid)
            .finish_non_exhaustive()
    }
}

impl<R: MatmulRoutine<M, SM>, M: MatmulMicrokernel, SM> SinkLaunch for MatmulSinkLaunch<R, M, SM> {
    fn width(&self) -> usize {
        self.blueprint.widths.out
    }

    fn elements(&self) -> usize {
        self.tensors.out().shape().iter().product()
    }

    fn launch<O: DestinationLaunch>(self, sink: impl FnOnce(Unbound) -> O::Operand) {
        let binding = self.binding.map_out(sink);
        R::dispatch::<O, _>(
            &self.tensors,
            binding,
            self.extras,
            self.blueprint,
            self.grid,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::UnitRegistersMatmulRoutine;
    use cubecl::ir::FloatKind;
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
    fn a_sink_read_for_other_rows_declines() {
        let (client, hw) = (client(), Hardware::from_client(&client()));
        let tiled = MatmulTensors::new(
            &client,
            zeros(&[4, 8]),
            zeros(&[8, 16]),
            MatmulRowsKind::Tiled,
        )
        .expect("dense float operands");
        let (blueprint, grid) =
            UnitRegistersMatmulRoutine::prepare_first_served(&hw, &tiled.problem())
                .expect("the unit routine serves a small product");
        let sink = MatmulTensors::sink(
            &client,
            zeros(&[4, 8]),
            zeros(&[8, 16]),
            MatmulRowsKind::Whole,
        )
        .expect("dense float operands");

        let declined =
            MatmulSinkLaunch::<UnitRegistersMatmulRoutine, _>::new(sink, blueprint, grid).err();

        assert_eq!(declined, Some(MATMUL_TENSORS_READ_FOR_OTHER_ROWS));
    }

    #[test]
    fn sink_written_in_overrides_output_element_and_preserves_it_across_rows_kind() {
        let client = client();
        let bf16 = ElemType::Float(FloatKind::BF16);
        let sink = MatmulTensors::sink_written_in(
            &client,
            zeros(&[4, 8]),
            zeros(&[8, 16]),
            bf16,
            MatmulRowsKind::Tiled,
        )
        .expect("verified float output element");
        assert_eq!(sink.problem().elements.out, bf16);
        let whole = sink
            .into_rows_kind(MatmulRowsKind::Whole)
            .expect("converting rows kind preserves explicit output element");
        assert_eq!(whole.problem().elements.out, bf16);
    }
}
