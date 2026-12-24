//! How a standalone SwiGLU launch reads its operands and binds them.

use crate::kernels::{D, H, R, SwigluOperands, SwigluRoutineProblem};
use cubecl::client::Client;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::TileTensorLaunch;
use cubecl::tile::launch::Decline;
use cubecl::tile::{Launcher, launch::Bound};
use cubecl::zspace::metadata::Metadata;
use cubek_compose::PreparedLaunch;
use cubek_matmul::kernels::tensor::{
    ELEMENT_NOT_ON_DEVICE, EncodedRows, Placement, PlainTensor, StoredTensor, TiledRows,
};
use cubek_microkernel::row_store::RowStore;
use cubek_std::Hardware;
use cubek_std::layout::is_dense;
use cubek_std::routine::{ADMITTED_PLAN_RUNS, Breakable};

/// What a launch of this kind declines before preparing anything: rows that are not floats.
pub const SWIGLU_ELEMENT_UNVERIFIED: Decline = Decline::Unserved {
    why: "the microkernel SwiGLU gates float rows",
};

/// What a launch of this kind declines before preparing anything: an input of no dim, or whose
/// last dim is odd, which holds no fused row of two halves.
pub const SWIGLU_ROW_NOT_TWO_HALVES: Decline = Decline::Unserved {
    why: "a fused gate/up row is the last dim of the input, of an even width",
};

/// What a launch into a buffer its caller allocated declines: an output of another shape or
/// element than the gate's, or not dense.
pub const SWIGLU_OUTPUT_UNREAD: Decline = Decline::Unserved {
    why: "the output takes the input's element and shape at half its width, laid densely",
};

/// The tensors of one gate, its output among them, and the problem they state.
#[derive(Clone)]
pub struct SwigluTensors<Out = SwigluOutputBuffer> {
    client: Client,
    input: PlainTensor,
    out: Out,
    problem: SwigluRoutineProblem,
}

impl<Out: core::fmt::Debug> core::fmt::Debug for SwigluTensors<Out> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SwigluTensors")
            .field("input", &self.input)
            .field("out", &self.out)
            .field("problem", &self.problem)
            .finish_non_exhaustive()
    }
}

/// The output a launch allocates: dense in the input's shape at half its width, and the `[r, d]`
/// view of it the kernel writes through.
#[derive(Debug, Clone)]
pub struct SwigluOutputBuffer {
    handle: TensorHandle,
    rows: PlainTensor,
}

/// The operands of a launch bound under one launcher, the output as `Out`.
pub struct SwigluBinding<Out> {
    pub launcher: Launcher,
    pub input: Bound,
    pub out: Out,
}

impl SwigluTensors {
    /// The gate of `both`, `(..., 2 · d)` laid out `[gate | up]`, its output allocated.
    ///
    /// # Errors
    ///
    /// [`SWIGLU_ELEMENT_UNVERIFIED`], [`SWIGLU_ROW_NOT_TWO_HALVES`], and
    /// [`ELEMENT_NOT_ON_DEVICE`].
    pub fn new(client: &Client, hw: &Hardware, both: PlainTensor) -> Result<Self, Decline> {
        let shape = SwigluInput::admit(client, &both)?;
        let input = SwigluInput::new(client, hw, both, shape);
        let (out, _) =
            PlainTensor::empty_contiguous(client, input.shape.clone().into(), input.fused.elem());
        Ok(input.into_contiguous(out))
    }

    /// The output, in the input's shape at half its width.
    pub fn into_out(self) -> TensorHandle {
        self.out.handle
    }

    /// The two operands bound under `prepared`'s cached launcher at `prepared.width()`.
    ///
    /// # Errors
    ///
    /// [`Decline::Broken`] where the tile engine refuses what `prepared` settled.
    pub fn bind(&self, prepared: &PreparedLaunch) -> Result<SwigluBinding<Bound>, Decline> {
        self.bind_with(prepared, |launcher, width| {
            launcher
                .arg(self.out.rows.binding().clone(), self.problem.element)
                .dimensions(&[R, D])
                .vectorize(width)
                .build()
                .or_broken(ADMITTED_PLAN_RUNS)
        })
    }

    /// A contiguous output for the gate of `both`: the input's shape at half its width.
    ///
    /// # Errors
    ///
    /// [`SWIGLU_ROW_NOT_TWO_HALVES`].
    pub fn allocate_out(client: &Client, both: &PlainTensor) -> Result<TensorHandle, Decline> {
        let shape = gated_shape(both)?;
        let (handle, _) = PlainTensor::empty_contiguous(client, shape.into(), both.elem());
        Ok(handle)
    }
}

impl SwigluTensors {
    pub(crate) fn contiguous(
        client: &Client,
        hw: &Hardware,
        both: PlainTensor,
        out: TensorHandle,
    ) -> Result<Self, Decline> {
        let shape = SwigluInput::admit(client, &both)?;
        let dense = !out.metadata.tiling.is_tiled() && is_dense(out.shape(), out.strides());
        if !out.shape().iter().eq(shape.iter()) || out.dtype != both.elem() || !dense {
            return Err(SWIGLU_OUTPUT_UNREAD);
        }
        Ok(SwigluInput::new(client, hw, both, shape).into_contiguous(out))
    }
}

impl SwigluTensors<EncodedRows> {
    /// The gate of `both`, encoded into quantized `out`.
    ///
    /// # Assumptions
    ///
    /// Where `out`'s scheme has a scale over the whole matrix, `out` holds it before the launch.
    ///
    /// # Errors
    ///
    /// As [`SwigluTensors::new`], and what [`EncodedRows::new`] declines of `out`.
    pub fn encoded(
        client: &Client,
        hw: &Hardware,
        both: PlainTensor,
        out: StoredTensor,
    ) -> Result<Self, Decline> {
        let shape = SwigluInput::admit(client, &both)?;
        let [rows, dim] = rows_and_dim(&shape);
        let out = EncodedRows::new(out, rows, dim)?;
        let input = SwigluInput::new(client, hw, both, shape);
        let (placement, store) = (Placement::dense_rows_of_value_count(input.dim), out.store());
        Ok(input.with_out(out, placement, store))
    }

    /// The input bound under `prepared`, and the output under its scales.
    ///
    /// # Errors
    ///
    /// As [`SwigluTensors::bind`].
    pub fn bind(
        &self,
        prepared: &PreparedLaunch,
    ) -> Result<SwigluBinding<TileTensorLaunch>, Decline> {
        self.bind_with(prepared, |launcher, width| self.out.bind(launcher, width))
    }
}

impl SwigluTensors<TiledRows> {
    /// The gate of `both`, written into storage-tiled float matrix `out`.
    ///
    /// # Errors
    ///
    /// As [`SwigluTensors::new`], and what [`TiledRows::new`] declines of `out`.
    pub fn tiled(
        client: &Client,
        hw: &Hardware,
        both: PlainTensor,
        out: PlainTensor,
    ) -> Result<Self, Decline> {
        let shape = SwigluInput::admit(client, &both)?;
        let [rows, dim] = rows_and_dim(&shape);
        let out = TiledRows::new(out, rows, dim, both.elem())?;
        let input = SwigluInput::new(client, hw, both, shape);
        let placement = Placement::from(&out);
        Ok(input.with_out(out, placement, RowStore::Plain))
    }

    /// The input bound under `prepared`, and the output over its tiled layout.
    ///
    /// # Errors
    ///
    /// As [`SwigluTensors::bind`].
    pub fn bind(&self, prepared: &PreparedLaunch) -> Result<SwigluBinding<Bound>, Decline> {
        self.bind_with(prepared, |launcher, width| self.out.bind(launcher, width))
    }
}

impl<Out> SwigluTensors<Out> {
    /// The client the operands live on, which a launch submits to.
    pub fn client(&self) -> &Client {
        &self.client
    }

    /// The problem the tensors state.
    pub fn problem(&self) -> &SwigluRoutineProblem {
        &self.problem
    }
}

impl<Out> SwigluTensors<Out> {
    fn bind_with<T>(
        &self,
        prepared: &PreparedLaunch,
        bind_out: impl FnOnce(&Launcher, usize) -> Result<T, Decline>,
    ) -> Result<SwigluBinding<T>, Decline> {
        let launcher = prepared.launcher(self.client())?;
        let width = prepared.width();
        let (meta, dimensions) = self.problem.store.restated(&self.input.meta(), &[R, H]);
        let input = launcher
            .arg(self.input.bound_as(meta), self.problem.element)
            .dimensions(&dimensions)
            .vectorize(width)
            .build()
            .or_broken(ADMITTED_PLAN_RUNS)?;
        let out = bind_out(&launcher, width)?;
        Ok(SwigluBinding {
            launcher,
            input,
            out,
        })
    }
}

impl<Out> SwigluBinding<Out> {
    /// The same binding, its output turned into `T`.
    pub fn map_out<T>(self, f: impl FnOnce(Out) -> T) -> SwigluBinding<T> {
        SwigluBinding {
            launcher: self.launcher,
            input: self.input,
            out: f(self.out),
        }
    }
}

fn gated_shape(both: &PlainTensor) -> Result<Vec<usize>, Decline> {
    let mut shape = both.shape().to_vec();
    match shape.last_mut() {
        Some(last) if last.is_multiple_of(2) => *last /= 2,
        _ => return Err(SWIGLU_ROW_NOT_TWO_HALVES),
    }
    Ok(shape)
}

fn rows_and_dim(shape: &[usize]) -> [usize; 2] {
    shape
        .split_last()
        .map_or([0, 0], |(&dim, rows)| [rows.iter().product(), dim])
}

struct SwigluInput {
    client: Client,
    fused: PlainTensor,
    shape: Vec<usize>,
    rows: usize,
    dim: usize,
}

impl SwigluInput {
    fn new(client: &Client, hw: &Hardware, both: PlainTensor, shape: Vec<usize>) -> Self {
        let [rows, dim] = rows_and_dim(&shape);
        let read_bytes = hw.properties.io_width() as u64 / 8;
        let both = both.make_dense_aligned(client, read_bytes);
        let fused = both.viewed(Metadata::new([rows, 2, dim], [2 * dim, dim, 1]));
        Self {
            client: client.clone(),
            fused,
            shape,
            rows,
            dim,
        }
    }

    fn admit(client: &Client, both: &PlainTensor) -> Result<Vec<usize>, Decline> {
        if !both.elem().is_float() {
            return Err(SWIGLU_ELEMENT_UNVERIFIED);
        }
        if !both.runs_on(client) {
            return Err(ELEMENT_NOT_ON_DEVICE);
        }
        gated_shape(both)
    }

    fn into_contiguous(self, out: TensorHandle) -> SwigluTensors {
        let rows = PlainTensor::from_handle(out.clone())
            .viewed(Metadata::new([self.rows, self.dim], [self.dim, 1]));
        let placement = Placement::from(&rows);
        self.with_out(
            SwigluOutputBuffer { handle: out, rows },
            placement,
            RowStore::Plain,
        )
    }

    fn with_out<Out>(self, out: Out, placement: Placement, store: RowStore) -> SwigluTensors<Out> {
        let problem = self.problem(placement, store);
        SwigluTensors {
            client: self.client,
            input: self.fused,
            out,
            problem,
        }
    }

    fn problem(&self, out: Placement, store: RowStore) -> SwigluRoutineProblem {
        let input = Placement::from(&self.fused);
        SwigluRoutineProblem {
            rows: self.rows,
            dim: self.dim,
            element: self.fused.elem(),
            elem_alignments: SwigluOperands {
                input: input.elem_alignment,
                out: out.elem_alignment,
            },
            start_bytes: SwigluOperands {
                input: input.start_bytes,
                out: out.start_bytes,
            },
            store,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_test_utils::client;

    const F32: ElemType = ElemType::Float(FloatKind::F32);

    fn zeros(shape: &[usize]) -> PlainTensor {
        PlainTensor::from_handle(TensorHandle::zeros(&client(), shape.to_vec(), F32))
    }

    #[test]
    fn an_odd_fused_row_declines() {
        let declined =
            SwigluTensors::new(&client(), &Hardware::from_client(&client()), zeros(&[4, 7])).err();

        assert_eq!(declined, Some(SWIGLU_ROW_NOT_TWO_HALVES));
    }

    #[test]
    fn a_dense_output_whose_lone_axis_carries_any_stride_is_served() {
        let mut out = TensorHandle::zeros(&client(), vec![1, 4, 4], F32);
        out.metadata = Box::new(Metadata::new(vec![1, 4, 4], vec![4, 4, 1]));

        let served = SwigluTensors::contiguous(
            &client(),
            &Hardware::from_client(&client()),
            zeros(&[1, 4, 8]),
            out,
        );

        assert!(served.is_ok());
    }

    #[test]
    fn a_strided_output_declines() {
        let mut out = TensorHandle::zeros(&client(), vec![4, 4], F32);
        out.metadata = Box::new(Metadata::new(vec![4, 4], vec![1, 4]));

        let declined = SwigluTensors::contiguous(
            &client(),
            &Hardware::from_client(&client()),
            zeros(&[4, 8]),
            out,
        )
        .err();

        assert_eq!(declined, Some(SWIGLU_OUTPUT_UNREAD));
    }

    #[test]
    fn an_output_of_another_shape_declines() {
        let out = TensorHandle::zeros(&client(), vec![4, 8], F32);

        let declined = SwigluTensors::contiguous(
            &client(),
            &Hardware::from_client(&client()),
            zeros(&[4, 8]),
            out,
        )
        .err();

        assert_eq!(declined, Some(SWIGLU_OUTPUT_UNREAD));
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

        let tensors = SwigluTensors::new(&client(), &Hardware::from_client(&client()), tiled_input)
            .expect("storage-tiled input is served with its logical shape");
        assert_eq!(tensors.problem().rows, 4);
        assert_eq!(tensors.problem().dim, 4);
        assert_eq!(tensors.into_out().shape().as_slice(), &[4, 4]);
    }

    #[test]
    fn a_storage_tiled_output_declines_in_contiguous() {
        use cubecl::zspace::Tiling;

        let tiling = Tiling::from_physical_dims(&[vec![0, 2], vec![1, 3]]).unwrap();
        let meta = Metadata::new(vec![2, 2, 2, 2], vec![8, 4, 2, 1])
            .with_tiling(tiling)
            .unwrap();
        let mut out = TensorHandle::zeros(&client(), vec![2, 2, 2, 2], F32);
        out.metadata = Box::new(meta);

        let declined = SwigluTensors::contiguous(
            &client(),
            &Hardware::from_client(&client()),
            zeros(&[4, 8]),
            out,
        )
        .err();

        assert_eq!(declined, Some(SWIGLU_OUTPUT_UNREAD));
    }
}
