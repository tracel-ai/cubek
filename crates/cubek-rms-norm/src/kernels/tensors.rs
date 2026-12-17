//! How an RMS-norm launch reads its operands and binds them.

use crate::kernels::{RmsNormBlueprint, RmsNormRoutineProblem};
use cubecl::client::Client;
use cubecl::ir::ElemType;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::TileTensorLaunch;
use cubecl::tile::launch::Decline;
use cubecl::tile::{
    Dimension, Geometry, Launcher,
    launch::{Bound, Unbound},
};
use cubecl::zspace::metadata::Metadata;
use cubek_compose::Relayout;
use cubek_matmul::kernels::tensor::{
    ELEMENT_NOT_ON_DEVICE, EncodedRows, Placement, PlainTensor, StoredTensor, TiledRows,
};
use cubek_microkernel::rms_norm::{B, D, R, RmsNormOperands};
use cubek_microkernel::row_store::RowStore;
use cubek_std::Hardware;
use cubek_std::layout::is_dense;
use cubek_std::routine::Grid;
use cubek_std::routine::{ADMITTED_PLAN_RUNS, Breakable};

/// What a launch of this kind declines before preparing anything: rows that are not floats.
pub const RMS_NORM_ELEMENT_UNVERIFIED: Decline = Decline::Unserved {
    why: "the microkernel RMS norm normalizes float rows",
};

/// The tensors of one norm, its output among them, and the problem they state.
///
/// Every operand is read as dense rows starting on a whole read of the device: the rows as
/// `[b, r, d]` over the input, read where they lie wherever they come in batch entries
/// ([`PlainTensor::as_batched_rows`]), and copied into dense ones ([`PlainTensor::make_dense_aligned`])
/// otherwise; the weight as `[d]`, whatever leading dims of one it carries, or as `[r, d]`, a row
/// for each row of an entry; the output allocated dense in the input's shape and written through
/// the same `[b, r, d]` view. So every operand
/// binds at the one width a dense row does ([`RmsNormWorkItem::lane_count`]), which is the width a
/// tuning key prepares its candidates at.
///
/// The output is `Out`: a [`RmsNormOutputBuffer`] the launch allocates, a [`Geometry`] the
/// caller binds (a fused tail's block, laid out as the dense rows the buffer would hold), or a
/// [`EncodedRows`] or a [`TiledRows`] the caller allocates, which the launch encodes its rows into
/// or writes them into the tiles of.
///
/// [`RmsNormWorkItem::lane_count`]: cubek_microkernel::rms_norm::RmsNormWorkItem::lane_count
#[derive(Clone)]
pub struct RmsNormTensors<Out = RmsNormOutputBuffer> {
    client: Client,
    input: PlainTensor,
    weight: RmsNormWeight,
    out: Out,
    problem: RmsNormRoutineProblem,
}

impl<Out: core::fmt::Debug> core::fmt::Debug for RmsNormTensors<Out> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RmsNormTensors")
            .field("input", &self.input)
            .field("weight", &self.weight)
            .field("out", &self.out)
            .field("problem", &self.problem)
            .finish_non_exhaustive()
    }
}

/// The output a launch allocates: dense in the input's shape, and the `[b, r, d]` view of it the
/// kernel writes through.
#[derive(Debug, Clone)]
pub struct RmsNormOutputBuffer {
    handle: TensorHandle,
    rows: PlainTensor,
}

/// What a launch of this kind declines before preparing anything: a weight of another element
/// than the rows'.
pub const RMS_NORM_WEIGHT_ELEMENT_DIFFERS: Decline = Decline::Unserved {
    why: "the weight is the rows' element",
};

/// What a launch of this kind declines before preparing anything: a weight that is not whole rows
/// of the normalized dim.
pub const RMS_NORM_WEIGHT_NOT_ROWS: Decline = Decline::Unserved {
    why: "the weight spans the normalized dim, once or once a row",
};

/// What a launch of this kind declines before preparing anything: a weight a row whose rows do
/// not divide the input's.
pub const RMS_NORM_WEIGHT_ROWS_UNDIVIDED: Decline = Decline::Unserved {
    why: "a weight of several rows scales whole groups of as many rows",
};

/// What a launch of this kind declines before preparing anything: an input of no dim to
/// normalize.
pub const RMS_NORM_INPUT_OF_NO_DIM: Decline = Decline::Unserved {
    why: "the RMS norm normalizes the last dim of its input, and this one has none",
};

/// What a launch into a buffer its caller allocated declines: an output of another shape or
/// element than the input's, or not dense.
pub const RMS_NORM_OUTPUT_UNREAD: Decline = Decline::Unserved {
    why: "the output takes the input's shape and element, laid densely",
};

/// What a packed or tiled launch declines before preparing anything: a weight a row whose rows
/// are not the input's, which puts the rows in several batch entries, where a matrix of rows lies
/// in one.
pub const RMS_NORM_ROWS_IN_ENTRIES: Decline = Decline::Unserved {
    why: "a packed or tiled RMS norm writes dense rows, one batch entry of them",
};

/// The rows and the weight as every launch reads them, before the output is decided.
struct RmsNormInputs {
    client: Client,
    input: PlainTensor,
    weight: RmsNormWeight,
    /// The input's shape, which the output takes.
    shape: Vec<usize>,
    batch: usize,
    rows: usize,
    dim: usize,
}

/// The rows an input holds and its normalized dim, checked against its weight from their shapes
/// and elements alone ([`RmsNormInputs::admit`]), and whether its rows are read as one batch entry.
#[derive(Debug, Clone, Copy)]
struct RmsNormAdmitted {
    pub rows: usize,
    pub dim: usize,
    pub one_entry: bool,
}

impl RmsNormInputs {
    /// `input` against `weight`, checked from their shapes and elements alone, before any copy,
    /// for a launch that reads the rows as one batch entry where `one_entry`.
    ///
    /// # Errors
    ///
    /// As [`RmsNormTensors::new`], and where `one_entry`, [`RMS_NORM_ROWS_IN_ENTRIES`] for a
    /// weight a row whose rows are not the input's.
    fn admit(
        client: &Client,
        input: &PlainTensor,
        weight: &PlainTensor,
        one_entry: bool,
    ) -> Result<RmsNormAdmitted, Decline> {
        if input.elem() != weight.elem() {
            return Err(RMS_NORM_WEIGHT_ELEMENT_DIFFERS);
        }
        if !matches!(input.elem(), ElemType::Float(_)) {
            return Err(RMS_NORM_ELEMENT_UNVERIFIED);
        }
        if !input.runs_on(client) {
            return Err(ELEMENT_NOT_ON_DEVICE);
        }
        let shape = input.shape();
        let dim = match shape.last() {
            Some(&dim) if dim > 0 => dim,
            _ => return Err(RMS_NORM_INPUT_OF_NO_DIM),
        };
        let rows = shape.iter().product::<usize>() / dim;
        let weight_rows = RmsNormWeight::rows_of(weight, dim)?;
        if !rows.is_multiple_of(weight_rows) {
            return Err(RMS_NORM_WEIGHT_ROWS_UNDIVIDED);
        }
        if one_entry && weight_rows != 1 && weight_rows != rows {
            return Err(RMS_NORM_ROWS_IN_ENTRIES);
        }
        Ok(RmsNormAdmitted {
            rows,
            dim,
            one_entry,
        })
    }

    /// The rows of `input`, in batch entries where they lie, and `weight`, read as dense rows
    /// starting on a whole read. Under a weight a row ([`RmsNormWeight::PerRow`]) each batch
    /// entry holds the weight's rows: rows that lie in other entries are made dense and taken as
    /// many at a time.
    ///
    /// Where `admitted` reads the rows as one batch entry, rows that lie in several are made
    /// dense.
    ///
    /// # Assumptions
    ///
    /// `admitted` is what [`admit`](Self::admit) returned for `input` and `weight`.
    fn new(
        client: &Client,
        hw: &Hardware,
        input: PlainTensor,
        weight: PlainTensor,
        admitted: RmsNormAdmitted,
    ) -> Self {
        let dim = admitted.dim;
        let read_bytes = hw.properties.io_width() as u64 / 8;
        let shape = input.shape().to_vec();
        let starts_on_a_read = input.start_bytes().is_multiple_of(read_bytes.max(1));
        let input = match input.as_batched_rows(dim) {
            Some(rows) if starts_on_a_read && !(admitted.one_entry && rows.shape()[0] > 1) => rows,
            _ => Relayout::make_dense_aligned(input, client, read_bytes)
                .as_batched_rows(dim)
                .expect("dense rows are one batch entry"),
        };
        let weight = RmsNormWeight::new(
            Relayout::make_dense_aligned(weight, client, read_bytes),
            dim,
        );
        let input = match weight.rows() {
            Some(each) if input.shape()[1] != each => {
                let dense = Relayout::make_dense_aligned(input, client, read_bytes);
                let rows = dense.shape().iter().product::<usize>() / dim;
                dense.viewed(Metadata::new(
                    [rows / each, each, dim],
                    [each * dim, dim, 1],
                ))
            }
            _ => input,
        };
        let input_shape = input.shape();
        let [batch, rows, _] = input_shape[..] else {
            unreachable!("batched rows have three dims")
        };
        Self {
            client: client.clone(),
            input,
            weight,
            shape,
            batch,
            rows,
            dim,
        }
    }

    /// The tensors of the norm of these operands into `out`, a contiguous buffer in the input's
    /// shape.
    ///
    /// # Assumptions
    ///
    /// `out` takes the input's shape and element.
    fn into_contiguous(self, out: TensorHandle) -> RmsNormTensors {
        let (batch, rows, dim) = (self.batch, self.rows, self.dim);
        let rows = PlainTensor::from_handle(out.clone())
            .viewed(Metadata::new([batch, rows, dim], [rows * dim, dim, 1]));
        let placement = Placement::from(&rows);
        self.with_out(
            RmsNormOutputBuffer { handle: out, rows },
            placement,
            RowStore::Plain,
        )
    }

    /// The tensors of the norm of these operands into `out`, which lies at `placement` and stores
    /// its rows as `store` says.
    fn with_out<Out>(self, out: Out, placement: Placement, store: RowStore) -> RmsNormTensors<Out> {
        let problem = self.problem(placement, store);
        RmsNormTensors {
            client: self.client,
            input: self.input,
            weight: self.weight,
            out,
            problem,
        }
    }

    /// The problem these operands state, the output placed at `out` and its rows stored as
    /// `store` says.
    fn problem(&self, out: Placement, store: RowStore) -> RmsNormRoutineProblem {
        let (input, weight) = (&self.input, self.weight.tensor());
        RmsNormRoutineProblem {
            batch: self.batch,
            rows: self.rows,
            dim: self.dim,
            element: self.input.elem(),
            elem_alignments: RmsNormOperands {
                input: input.elem_alignment(),
                weight: weight.elem_alignment(),
                out: out.elem_alignment,
            },
            start_bytes: RmsNormOperands {
                input: input.start_bytes(),
                weight: weight.start_bytes(),
                out: out.start_bytes,
            },
            store,
        }
    }
}

impl RmsNormTensors {
    /// The norm of `input`'s last dim, scaled by `weight`, its output allocated, read at `hw`'s I/O
    /// width.
    ///
    /// # Errors
    ///
    /// [`RMS_NORM_ELEMENT_UNVERIFIED`], what the routines decline whatever the device, and
    /// [`ELEMENT_NOT_ON_DEVICE`]: an element this device's runtime does not run.
    /// [`RMS_NORM_INPUT_OF_NO_DIM`]. Of the weight,
    /// [`RMS_NORM_WEIGHT_ELEMENT_DIFFERS`], [`RMS_NORM_WEIGHT_NOT_ROWS`] and
    /// [`RMS_NORM_WEIGHT_ROWS_UNDIVIDED`].
    pub fn new(
        client: &Client,
        hw: &Hardware,
        input: PlainTensor,
        weight: PlainTensor,
    ) -> Result<Self, Decline> {
        let admitted = RmsNormInputs::admit(client, &input, &weight, false)?;
        let operands = RmsNormInputs::new(client, hw, input, weight, admitted);
        let (out, _) = PlainTensor::empty_contiguous(
            client,
            operands.shape.clone().into(),
            operands.input.elem(),
        );
        Ok(operands.into_contiguous(out))
    }

    /// The output, in the input's shape.
    pub fn into_out(self) -> TensorHandle {
        self.out.handle
    }

    /// The three operands bound as `blueprint` states them, on `grid`: under its partitioning, at
    /// its width.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the tile engine refuses what the routine prepared.
    pub fn bind<M>(
        &self,
        blueprint: &RmsNormBlueprint<M>,
        grid: &Grid,
    ) -> Result<RmsNormBinding<Bound>, Decline> {
        let (launcher, [input, weight]) = self.bind_operands(blueprint, grid)?;
        let out = launcher
            .arg(self.out.rows.binding().clone(), self.problem.element)
            .dimensions(&[B, R, D])
            .vectorize(blueprint.width)
            .build()
            .or_broken(ADMITTED_PLAN_RUNS)?;
        Ok(RmsNormBinding {
            launcher,
            input,
            weight,
            out,
        })
    }
}

impl RmsNormTensors {
    /// [`RmsNormTensors::new`] into `out`, a contiguous buffer in the input's shape that the
    /// caller allocated: what every candidate of a race writes into.
    ///
    /// # Errors
    ///
    /// As [`RmsNormTensors::new`], and [`RMS_NORM_OUTPUT_UNREAD`].
    pub(crate) fn contiguous(
        client: &Client,
        hw: &Hardware,
        input: PlainTensor,
        weight: PlainTensor,
        out: TensorHandle,
    ) -> Result<Self, Decline> {
        let admitted = RmsNormInputs::admit(client, &input, &weight, false)?;
        let dense = !out.metadata.tiling.is_tiled() && is_dense(out.shape(), out.strides());
        if !out.shape().iter().eq(input.shape().iter()) || out.dtype != input.elem() || !dense {
            return Err(RMS_NORM_OUTPUT_UNREAD);
        }
        Ok(RmsNormInputs::new(client, hw, input, weight, admitted).into_contiguous(out))
    }
}

impl RmsNormTensors<Geometry> {
    /// The norm of `input`'s last dim, scaled by `weight`, handed to a sink the caller binds:
    /// nothing is allocated, and the output is laid out as the dense `[b, r, d]` rows a buffer
    /// would hold.
    ///
    /// # Errors
    ///
    /// As [`RmsNormTensors::new`].
    pub fn sink(
        client: &Client,
        hw: &Hardware,
        input: PlainTensor,
        weight: PlainTensor,
    ) -> Result<Self, Decline> {
        let admitted = RmsNormInputs::admit(client, &input, &weight, false)?;
        let operands = RmsNormInputs::new(client, hw, input, weight, admitted);
        let out = Geometry::row_major(&[operands.batch, operands.rows, operands.dim]);
        let placement = Placement::dense_rows_of_value_count(operands.dim);
        Ok(operands.with_out(out, placement, RowStore::Plain))
    }

    /// The three operands bound as `blueprint` states them, on `grid`, the output derived over
    /// the sink's layout rather than a buffer: its spec, and the geometry the derivation settled,
    /// which the caller's sink addresses through.
    ///
    /// # Errors
    ///
    /// As the `bind` of the tensors writing into a buffer.
    pub fn bind<M>(
        &self,
        blueprint: &RmsNormBlueprint<M>,
        grid: &Grid,
    ) -> Result<RmsNormBinding<Unbound>, Decline> {
        let (launcher, [input, weight]) = self.bind_operands(blueprint, grid)?;
        let out = launcher
            .unbound(&self.out)
            .dimensions(&[B, R, D])
            .vectorize(blueprint.width)
            .build_spec()
            .or_broken(ADMITTED_PLAN_RUNS)?;
        Ok(RmsNormBinding {
            launcher,
            input,
            weight,
            out,
        })
    }

    /// The sink the output is laid out as.
    pub fn out(&self) -> &Geometry {
        &self.out
    }
}

impl RmsNormTensors<EncodedRows> {
    /// The norm of `input`'s last dim, scaled by `weight`, encoded into `out`, a quantized `[rows,
    /// dim]` matrix over a product's lhs dimensions the caller allocated, packed under block
    /// scales along each row or 8-bit floats under one scale a row. The rows are staged in each
    /// cube's shared memory, dense, and encoded from there.
    ///
    /// # Assumptions
    ///
    /// Where `out`'s scheme has a scale over the whole matrix, `out` holds it before the launch,
    /// at least the norm's largest magnitude over the largest value its format holds times the
    /// largest block scale (6 · 448 for NVFP4).
    ///
    /// # Errors
    ///
    /// As [`RmsNormTensors::new`]; [`RMS_NORM_ROWS_IN_ENTRIES`]; and what
    /// [`EncodedRows::new`] declines of `out`.
    pub fn encoded(
        client: &Client,
        hw: &Hardware,
        input: PlainTensor,
        weight: PlainTensor,
        out: StoredTensor,
    ) -> Result<Self, Decline> {
        let admitted = RmsNormInputs::admit(client, &input, &weight, true)?;
        let out = EncodedRows::new(out, admitted.rows, admitted.dim)?;
        let operands = RmsNormInputs::new(client, hw, input, weight, admitted);
        let (placement, store) = (
            Placement::dense_rows_of_value_count(operands.dim),
            out.store(),
        );
        Ok(operands.with_out(out, placement, store))
    }

    /// The rows and the weight bound as `blueprint` states them, on `grid`, and the output under
    /// its scales ([`EncodedRows::bind`]).
    ///
    /// # Errors
    ///
    /// As the `bind` of the tensors writing into a buffer.
    pub fn bind<M>(
        &self,
        blueprint: &RmsNormBlueprint<M>,
        grid: &Grid,
    ) -> Result<RmsNormBinding<TileTensorLaunch>, Decline> {
        let (launcher, [input, weight]) = self.bind_operands(blueprint, grid)?;
        let out = self.out.bind(&launcher, blueprint.width)?;
        Ok(RmsNormBinding {
            launcher,
            input,
            weight,
            out,
        })
    }
}

impl RmsNormTensors<TiledRows> {
    /// The norm of `input`'s last dim, scaled by `weight`, written into `out`, a float
    /// `[rows, dim]` matrix stored in tiles the caller allocated: its rows land in its tiles as
    /// they are written, through the binding its tiling states.
    ///
    /// # Errors
    ///
    /// As [`RmsNormTensors::new`]; [`RMS_NORM_ROWS_IN_ENTRIES`]; and what [`TiledRows::new`]
    /// declines of `out`.
    pub fn tiled(
        client: &Client,
        hw: &Hardware,
        input: PlainTensor,
        weight: PlainTensor,
        out: PlainTensor,
    ) -> Result<Self, Decline> {
        let admitted = RmsNormInputs::admit(client, &input, &weight, true)?;
        let out = TiledRows::new(out, admitted.rows, admitted.dim, input.elem())?;
        let operands = RmsNormInputs::new(client, hw, input, weight, admitted);
        let placement = Placement::from(&out);
        Ok(operands.with_out(out, placement, RowStore::Plain))
    }

    /// The rows and the weight bound as `blueprint` states them, on `grid`, and the output over
    /// the rows and the dim, through the tiles its binding states.
    ///
    /// # Errors
    ///
    /// As the `bind` of the tensors writing into a buffer.
    pub fn bind<M>(
        &self,
        blueprint: &RmsNormBlueprint<M>,
        grid: &Grid,
    ) -> Result<RmsNormBinding<Bound>, Decline> {
        let (launcher, [input, weight]) = self.bind_operands(blueprint, grid)?;
        let out = self.out.bind(&launcher, blueprint.width)?;
        Ok(RmsNormBinding {
            launcher,
            input,
            weight,
            out,
        })
    }
}

impl<Out> RmsNormTensors<Out> {
    /// The client the operands live on, which a launch submits to.
    pub fn client(&self) -> &Client {
        &self.client
    }

    /// The problem the tensors state.
    pub fn problem(&self) -> &RmsNormRoutineProblem {
        &self.problem
    }
}

impl<Out> RmsNormTensors<Out> {
    /// The launcher of `blueprint`'s partitioning on `grid`, and the rows and the weight bound
    /// under it at its width: what every output binds beside.
    fn bind_operands<M>(
        &self,
        blueprint: &RmsNormBlueprint<M>,
        grid: &Grid,
    ) -> Result<(Launcher, [Bound; 2]), Decline> {
        let partitioning = &blueprint.partitioning;
        // The grid's launcher, settled over the extents on its first launch and cloned after.
        let launcher = grid.launcher(self.client(), || {
            (
                partitioning.to_kernel(),
                partitioning.as_tile().space().clone(),
            )
        })?;
        // Each operand as the store states the rows: as it lies, or its row split into blocks.
        let bind = |tensor: &PlainTensor, leading: &[Dimension]| {
            let (meta, dimensions) = self.problem.store.restated(&tensor.meta(), leading);
            launcher
                .arg(tensor.bound_as(meta), self.problem.element)
                .dimensions(&dimensions)
                .vectorize(blueprint.width)
                .build()
                .or_broken(ADMITTED_PLAN_RUNS)
        };
        let operands = [
            bind(&self.input, &[B, R])?,
            bind(self.weight.tensor(), self.weight.leading_dimensions())?,
        ];
        Ok((launcher, operands))
    }
}

/// What the normalized rows are scaled by: one row of `d` every row shares, or a row of `d` for
/// each row of a batch entry, `[r, d]`, every entry sharing them, as the query and key heads of a
/// decode step share their norms' weights.
#[derive(Debug, Clone)]
enum RmsNormWeight {
    Shared(PlainTensor),
    PerRow(PlainTensor),
}

impl RmsNormWeight {
    /// `weight`, dense, over the same buffer: `d` elements whatever leading dims of one they
    /// carry, or whole rows of `d`, one for each row of a batch entry.
    ///
    /// # Assumptions
    ///
    /// `weight` is whole rows of `dim` ([`rows_of`](Self::rows_of)).
    fn new(weight: PlainTensor, dim: usize) -> Self {
        let rows = weight.shape().iter().product::<usize>() / dim;
        match rows {
            1 => Self::Shared(weight.viewed(Metadata::new([dim], [1]))),
            rows => Self::PerRow(weight.viewed(Metadata::new([rows, dim], [dim, 1]))),
        }
    }

    /// The rows of `dim` `weight` holds, read off its shape.
    ///
    /// # Errors
    ///
    /// [`RMS_NORM_WEIGHT_NOT_ROWS`].
    fn rows_of(weight: &PlainTensor, dim: usize) -> Result<usize, Decline> {
        let elements = weight.shape().iter().product::<usize>();
        match elements > 0 && dim > 0 && elements.is_multiple_of(dim) {
            true => Ok(elements / dim),
            false => Err(RMS_NORM_WEIGHT_NOT_ROWS),
        }
    }

    /// The rows a batch entry holds under a weight a row.
    fn rows(&self) -> Option<usize> {
        match self {
            Self::Shared(_) => None,
            Self::PerRow(weight) => Some(weight.shape()[0]),
        }
    }

    fn tensor(&self) -> &PlainTensor {
        match self {
            Self::Shared(weight) | Self::PerRow(weight) => weight,
        }
    }

    /// The dimensions the weight runs along before the dim: none, or each row's.
    fn leading_dimensions(&self) -> &'static [Dimension] {
        match self {
            Self::Shared(_) => &[],
            Self::PerRow(_) => &[R],
        }
    }
}

/// The operands of a launch bound under one launcher, the output as `Out`: bound to a buffer, or
/// derived for a sink. Not `Debug`: cubecl's `Launcher` is not.
pub struct RmsNormBinding<Out> {
    pub launcher: Launcher,
    pub input: Bound,
    pub weight: Bound,
    pub out: Out,
}

impl<Out> RmsNormBinding<Out> {
    /// The same binding, its output turned into `T`: what a destination's launch takes.
    pub fn map_out<T>(self, f: impl FnOnce(Out) -> T) -> RmsNormBinding<T> {
        RmsNormBinding {
            launcher: self.launcher,
            input: self.input,
            weight: self.weight,
            out: f(self.out),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::FloatKind;
    use cubek_test_utils::client;

    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const F16: ElemType = ElemType::Float(FloatKind::F16);

    /// Zeros of `shape` and `element`.
    fn zeros(shape: &[usize], element: ElemType) -> PlainTensor {
        PlainTensor::from_handle(TensorHandle::zeros(&client(), shape.to_vec(), element))
    }

    /// What the norm of `input` under `weight`, both `f32` but where `weight_element` says,
    /// declines.
    fn declined(input: &[usize], weight: &[usize], weight_element: ElemType) -> Option<Decline> {
        RmsNormTensors::new(
            &client(),
            &Hardware::from_client(&client()),
            zeros(input, F32),
            zeros(weight, weight_element),
        )
        .err()
    }

    #[test]
    fn a_weight_of_another_element_declines() {
        assert_eq!(
            declined(&[4, 8], &[8], F16),
            Some(RMS_NORM_WEIGHT_ELEMENT_DIFFERS)
        );
    }

    #[test]
    fn a_weight_of_no_whole_rows_declines() {
        assert_eq!(declined(&[4, 8], &[6], F32), Some(RMS_NORM_WEIGHT_NOT_ROWS));
    }

    #[test]
    fn a_weight_a_row_whose_rows_do_not_divide_the_input_declines() {
        assert_eq!(
            declined(&[5, 8], &[2, 8], F32),
            Some(RMS_NORM_WEIGHT_ROWS_UNDIVIDED)
        );
    }

    #[test]
    fn an_input_whose_last_dim_is_empty_declines() {
        assert_eq!(declined(&[4, 0], &[1], F32), Some(RMS_NORM_INPUT_OF_NO_DIM));
    }

    #[test]
    fn a_weight_a_row_of_other_rows_than_the_input_declines_one_entry() {
        let admitted =
            RmsNormInputs::admit(&client(), &zeros(&[4, 8], F32), &zeros(&[2, 8], F32), true);

        assert_eq!(admitted.err(), Some(RMS_NORM_ROWS_IN_ENTRIES));
    }

    #[test]
    fn a_dense_output_whose_lone_axis_carries_any_stride_is_served() {
        let mut out = TensorHandle::zeros(&client(), vec![1, 4, 8], F32);
        out.metadata = Box::new(Metadata::new(vec![1, 4, 8], vec![8, 8, 1]));

        let served = RmsNormTensors::contiguous(
            &client(),
            &Hardware::from_client(&client()),
            zeros(&[1, 4, 8], F32),
            zeros(&[8], F32),
            out,
        );

        assert!(served.is_ok());
    }

    #[test]
    fn a_strided_output_declines() {
        let mut out = TensorHandle::zeros(&client(), vec![8, 4], F32);
        out.metadata = Box::new(Metadata::new(vec![4, 8], vec![1, 4]));

        let declined = RmsNormTensors::contiguous(
            &client(),
            &Hardware::from_client(&client()),
            zeros(&[4, 8], F32),
            zeros(&[8], F32),
            out,
        )
        .err();

        assert_eq!(declined, Some(RMS_NORM_OUTPUT_UNREAD));
    }

    #[test]
    fn an_output_of_another_shape_declines() {
        let out = TensorHandle::zeros(&client(), vec![4, 4], F32);

        let declined = RmsNormTensors::contiguous(
            &client(),
            &Hardware::from_client(&client()),
            zeros(&[4, 8], F32),
            zeros(&[8], F32),
            out,
        )
        .err();

        assert_eq!(declined, Some(RMS_NORM_OUTPUT_UNREAD));
    }

    #[test]
    fn a_storage_tiled_input_uses_its_logical_shape() {
        use cubecl::zspace::Tiling;

        // Logical `[4, 8]` stored as 2x4 tiles: physical `[2, 2, 2, 4]`.
        let tiling = Tiling::from_physical_dims(&[vec![0, 2], vec![1, 3]]).unwrap();
        let meta = Metadata::new(vec![2, 2, 2, 4], vec![16, 8, 4, 1])
            .with_tiling(tiling)
            .unwrap();
        let mut handle = TensorHandle::zeros(&client(), vec![2, 2, 2, 4], F32);
        handle.metadata = Box::new(meta);
        let tiled_input = PlainTensor::from_handle(handle);

        let tensors = RmsNormTensors::new(
            &client(),
            &Hardware::from_client(&client()),
            tiled_input,
            zeros(&[8], F32),
        )
        .expect("storage-tiled input is served with its logical shape");
        assert_eq!(tensors.problem().batch, 1);
        assert_eq!(tensors.problem().rows, 4);
        assert_eq!(tensors.problem().dim, 8);
        assert_eq!(tensors.into_out().shape().as_slice(), &[4, 8]);
    }

    #[test]
    fn a_storage_tiled_output_declines_in_contiguous() {
        use cubecl::zspace::Tiling;

        // Physical `[2, 2, 2, 4]` tiled as logical `[4, 8]`.
        let tiling = Tiling::from_physical_dims(&[vec![0, 2], vec![1, 3]]).unwrap();
        let meta = Metadata::new(vec![2, 2, 2, 4], vec![16, 8, 4, 1])
            .with_tiling(tiling)
            .unwrap();
        let mut out = TensorHandle::zeros(&client(), vec![2, 2, 2, 4], F32);
        out.metadata = Box::new(meta);

        let declined = RmsNormTensors::contiguous(
            &client(),
            &Hardware::from_client(&client()),
            zeros(&[4, 8], F32),
            zeros(&[8], F32),
            out,
        )
        .err();

        assert_eq!(declined, Some(RMS_NORM_OUTPUT_UNREAD));
    }
}
