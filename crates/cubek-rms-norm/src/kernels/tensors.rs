//! How an RMS-norm launch reads its operands and binds them.

use crate::kernels::{RmsNormOperands, RmsNormRoutineProblem};
use cubecl::client::Client;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::TileTensorLaunch;
use cubecl::tile::launch::Decline;
use cubecl::tile::{
    Dimension, Geometry, Launcher,
    launch::{Bound, Unbound},
};
use cubecl::zspace::metadata::Metadata;
use cubek_compose::PreparedLaunch;
use cubek_matmul::kernels::tensor::{
    ELEMENT_NOT_ON_DEVICE, EncodedRows, Placement, PlainTensor, StoredTensor, TiledRows,
};
use cubek_microkernel::row_reduce::{B, D, R};
use cubek_microkernel::row_store::RowStore;
use cubek_std::Hardware;
use cubek_std::layout::is_dense;
use cubek_std::routine::{ADMITTED_PLAN_RUNS, Breakable};

/// What a launch of this kind declines before preparing anything: rows that are not floats.
pub const RMS_NORM_ELEMENT_UNVERIFIED: Decline = Decline::Unserved {
    why: "the microkernel RMS norm normalizes float rows",
};

/// The tensors of one norm, its output among them, and the problem they state.
///
/// Every operand is read as dense rows starting on a whole read of the device: the rows as
/// `[b, r, d]` over the input, read where they lie wherever they come in batch entries
/// ([`PlainTensor::as_batched_rows`]), and copied into dense ones
/// ([`PlainTensor::make_dense_aligned`]) otherwise; the weight as `[d]`, whatever leading dims of
/// one it carries, or as `[r, d]`, a row for each row of an entry; the output allocated dense in
/// the input's shape and written through the same `[b, r, d]` view.
///
/// The output is `Out`: an [`RmsNormOutputBuffer`] the launch allocates, a [`Geometry`] the caller
/// binds, or an [`EncodedRows`] or [`TiledRows`] the caller allocates.
#[derive(Clone)]
pub struct RmsNormTensors<Out = RmsNormOutputBuffer> {
    client: Client,
    input: PlainTensor,
    weight: PlainTensor,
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

struct RmsNormInputs {
    client: Client,
    input: PlainTensor,
    weight: PlainTensor,
    shape: Vec<usize>,
    batch: usize,
    rows: usize,
    dim: usize,
}

impl RmsNormInputs {
    fn admit(
        client: &Client,
        input: &PlainTensor,
        weight: &PlainTensor,
        one_entry: bool,
    ) -> Result<(usize, usize, usize), Decline> {
        if input.elem() != weight.elem() {
            return Err(RMS_NORM_WEIGHT_ELEMENT_DIFFERS);
        }
        if !input.elem().is_float() {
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
        let weight_elements = weight.shape().iter().product::<usize>();
        if weight_elements == 0 || !weight_elements.is_multiple_of(dim) {
            return Err(RMS_NORM_WEIGHT_NOT_ROWS);
        }
        let weight_rows = weight_elements / dim;
        if !rows.is_multiple_of(weight_rows) {
            return Err(RMS_NORM_WEIGHT_ROWS_UNDIVIDED);
        }
        if one_entry && weight_rows != 1 && weight_rows != rows {
            return Err(RMS_NORM_ROWS_IN_ENTRIES);
        }
        Ok((rows, dim, weight_rows))
    }

    fn new(
        client: &Client,
        hw: &Hardware,
        input: PlainTensor,
        weight: PlainTensor,
        (total_rows, dim, weight_rows): (usize, usize, usize),
        one_entry: bool,
    ) -> Self {
        let read_bytes = hw.properties.io_width() as u64 / 8;
        let shape = input.shape().to_vec();
        let starts_on_a_read = input.start_bytes().is_multiple_of(read_bytes.max(1));
        let input = match input.as_batched_rows(dim) {
            Some(rows) if starts_on_a_read && !(one_entry && rows.shape()[0] > 1) => rows,
            _ => input
                .make_dense_aligned(client, read_bytes)
                .as_batched_rows(dim)
                .expect("dense rows are one batch entry"),
        };
        let weight = weight.make_dense_aligned(client, read_bytes);
        let weight = match weight_rows {
            1 => weight.viewed(Metadata::new([dim], [1])),
            rows => weight.viewed(Metadata::new([rows, dim], [dim, 1])),
        };
        let input = match weight_rows > 1 && input.shape()[1] != weight_rows {
            true => input
                .make_dense_aligned(client, read_bytes)
                .viewed(Metadata::new(
                    [total_rows / weight_rows, weight_rows, dim],
                    [weight_rows * dim, dim, 1],
                )),
            false => input,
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

    fn problem(&self, out: Placement, store: RowStore) -> RmsNormRoutineProblem {
        let (input, weight) = (&self.input, &self.weight);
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
    /// [`RMS_NORM_ELEMENT_UNVERIFIED`], [`ELEMENT_NOT_ON_DEVICE`], [`RMS_NORM_INPUT_OF_NO_DIM`],
    /// [`RMS_NORM_WEIGHT_ELEMENT_DIFFERS`], [`RMS_NORM_WEIGHT_NOT_ROWS`], and
    /// [`RMS_NORM_WEIGHT_ROWS_UNDIVIDED`].
    pub fn new(
        client: &Client,
        hw: &Hardware,
        input: PlainTensor,
        weight: PlainTensor,
    ) -> Result<Self, Decline> {
        let dims = RmsNormInputs::admit(client, &input, &weight, false)?;
        let operands = RmsNormInputs::new(client, hw, input, weight, dims, false);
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

    /// The three operands bound under `prepared`'s cached launcher at `prepared.width()`.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the tile engine refuses what `prepared` settled.
    pub fn bind(&self, prepared: &PreparedLaunch) -> Result<RmsNormBinding<Bound>, Decline> {
        self.bind_with(prepared, |launcher, width| {
            launcher
                .arg(self.out.rows.binding().clone(), self.problem.element)
                .dimensions(&[B, R, D])
                .vectorize(width)
                .build()
                .or_broken(ADMITTED_PLAN_RUNS)
        })
    }
}

impl RmsNormTensors {
    pub(crate) fn contiguous(
        client: &Client,
        hw: &Hardware,
        input: PlainTensor,
        weight: PlainTensor,
        out: TensorHandle,
    ) -> Result<Self, Decline> {
        let dims = RmsNormInputs::admit(client, &input, &weight, false)?;
        let dense = !out.metadata.tiling.is_tiled() && is_dense(out.shape(), out.strides());
        if !out.shape().iter().eq(input.shape().iter()) || out.dtype != input.elem() || !dense {
            return Err(RMS_NORM_OUTPUT_UNREAD);
        }
        Ok(RmsNormInputs::new(client, hw, input, weight, dims, false).into_contiguous(out))
    }
}

impl RmsNormTensors<Geometry> {
    /// The norm of `input`'s last dim, scaled by `weight`, handed to a sink the caller binds.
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
        let dims = RmsNormInputs::admit(client, &input, &weight, false)?;
        let operands = RmsNormInputs::new(client, hw, input, weight, dims, false);
        let out = Geometry::row_major(&[operands.batch, operands.rows, operands.dim]);
        let placement = Placement::dense_rows_of_value_count(operands.dim);
        Ok(operands.with_out(out, placement, RowStore::Plain))
    }

    /// The three operands bound under `prepared`, the output derived over the sink's layout.
    ///
    /// # Errors
    ///
    /// As [`RmsNormTensors::bind`].
    pub fn bind(&self, prepared: &PreparedLaunch) -> Result<RmsNormBinding<Unbound>, Decline> {
        self.bind_with(prepared, |launcher, width| {
            launcher
                .unbound(&self.out)
                .dimensions(&[B, R, D])
                .vectorize(width)
                .build_spec()
                .or_broken(ADMITTED_PLAN_RUNS)
        })
    }

    /// The sink the output is laid out as.
    pub fn out(&self) -> &Geometry {
        &self.out
    }
}

impl RmsNormTensors<EncodedRows> {
    /// The norm of `input`'s last dim, scaled by `weight`, encoded into `out`.
    ///
    /// # Assumptions
    ///
    /// Where `out`'s scheme has a scale over the whole matrix, `out` holds it before the launch.
    ///
    /// # Errors
    ///
    /// As [`RmsNormTensors::new`]; [`RMS_NORM_ROWS_IN_ENTRIES`]; and what [`EncodedRows::new`]
    /// declines of `out`.
    pub fn encoded(
        client: &Client,
        hw: &Hardware,
        input: PlainTensor,
        weight: PlainTensor,
        out: StoredTensor,
    ) -> Result<Self, Decline> {
        let dims @ (rows, dim, _) = RmsNormInputs::admit(client, &input, &weight, true)?;
        let out = EncodedRows::new(out, rows, dim)?;
        let operands = RmsNormInputs::new(client, hw, input, weight, dims, true);
        let (placement, store) = (
            Placement::dense_rows_of_value_count(operands.dim),
            out.store(),
        );
        Ok(operands.with_out(out, placement, store))
    }

    /// The rows and weight bound under `prepared`, and the output under its scales.
    ///
    /// # Errors
    ///
    /// As [`RmsNormTensors::bind`].
    pub fn bind(
        &self,
        prepared: &PreparedLaunch,
    ) -> Result<RmsNormBinding<TileTensorLaunch>, Decline> {
        self.bind_with(prepared, |launcher, width| self.out.bind(launcher, width))
    }
}

impl RmsNormTensors<TiledRows> {
    /// The norm of `input`'s last dim, scaled by `weight`, written into `out`, a float matrix
    /// stored in tiles.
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
        let dims @ (rows, dim, _) = RmsNormInputs::admit(client, &input, &weight, true)?;
        let out = TiledRows::new(out, rows, dim, input.elem())?;
        let operands = RmsNormInputs::new(client, hw, input, weight, dims, true);
        let placement = Placement::from(&out);
        Ok(operands.with_out(out, placement, RowStore::Plain))
    }

    /// The rows and weight bound under `prepared`, and the output over its tiled layout.
    ///
    /// # Errors
    ///
    /// As [`RmsNormTensors::bind`].
    pub fn bind(&self, prepared: &PreparedLaunch) -> Result<RmsNormBinding<Bound>, Decline> {
        self.bind_with(prepared, |launcher, width| self.out.bind(launcher, width))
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
    fn bind_with<T>(
        &self,
        prepared: &PreparedLaunch,
        bind_out: impl FnOnce(&Launcher, usize) -> Result<T, Decline>,
    ) -> Result<RmsNormBinding<T>, Decline> {
        let launcher = prepared.launcher(self.client())?;
        let width = prepared.width();
        let bind = |tensor: &PlainTensor, leading: &[Dimension]| {
            let (meta, dimensions) = self.problem.store.restated(&tensor.meta(), leading);
            launcher
                .arg(tensor.bound_as(meta), self.problem.element)
                .dimensions(&dimensions)
                .vectorize(width)
                .build()
                .or_broken(ADMITTED_PLAN_RUNS)
        };
        let weight_leading: &[Dimension] = match self.weight.shape().len() == 2 {
            true => &[R],
            false => &[],
        };
        let input = bind(&self.input, &[B, R])?;
        let weight = bind(&self.weight, weight_leading)?;
        let out = bind_out(&launcher, width)?;
        Ok(RmsNormBinding {
            launcher,
            input,
            weight,
            out,
        })
    }
}

/// The operands of a launch bound under one launcher, the output as `Out`.
pub struct RmsNormBinding<Out> {
    pub launcher: Launcher,
    pub input: Bound,
    pub weight: Bound,
    pub out: Out,
}

impl<Out> RmsNormBinding<Out> {
    /// The same binding, its output turned into `T`.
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
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_test_utils::client;

    const F32: ElemType = ElemType::Float(FloatKind::F32);
    const F16: ElemType = ElemType::Float(FloatKind::F16);

    fn zeros(shape: &[usize], element: ElemType) -> PlainTensor {
        PlainTensor::from_handle(TensorHandle::zeros(&client(), shape.to_vec(), element))
    }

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
