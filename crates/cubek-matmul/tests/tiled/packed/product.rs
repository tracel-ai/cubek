//! A dense product with a packed operand, as a model quantized to block-scaled formats runs its
//! projections: a packed weight, a packed activation against a float weight, or both packed. Each
//! routine that reads a packed operand answers the dequantized product.

use std::sync::{Arc, OnceLock};

use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::Scalar;
use cubecl::quant::scheme::QuantStore;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubecl::zspace::Shape;
use cubecl_common::e4m3;
use cubek_matmul::Matmul;
use cubek_matmul::kernels::tensor::{PlainTensor, StoredTensor};
use cubek_matmul::kernels::{MatmulRoutine, MatmulTensors};
use cubek_matmul::tiled::storage::{StoredValues, stored_tile, tile_words};
use cubek_microkernel::matmul::cube::MatmulCubeWrite;
use cubek_microkernel::matmul::{MatmulMicrokernel, MatmulOperand, MatmulRowsKind};
use cubek_std::Hardware;
use cubek_std::layout::{ColumnRoles, tile_order};
use cubek_std::matmul_dimensions::{K, N};
use cubek_test_utils::{HostData, HostDataVec, HostMatmul};
use half::{bf16, f16};

use crate::tiled::packed::fp8::{Fp8Layout, Fp8Rows};
use crate::tiled::packed::{HostSlabs, PackedFormat, PackedSlabs, PackedSlabsSpec};
use crate::tiled::{RoutineProduct, upload, used_workspace};

/// Loose enough for a `bf16` output.
const BF16_TOLERANCE: f32 = 1e-2;

/// How an operand of a [`PackedProduct`] is stored.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Stored {
    /// Dense `bf16` values in `[-1, 1)`, row-major.
    Bf16,
    /// Dense `f16` values in `[-1, 1)`, row-major.
    F16,
    /// Packed along `k` in `format`, seeded by `seed`.
    Packed { format: PackedFormat, seed: usize },
    /// A rhs `[n, k]` packed along `k` in `format`, seen through the transposed view `[k, n]` a
    /// framework hands a tied embedding to the vocabulary head: its words run along the view's
    /// first dimension.
    PackedViewedTransposed { format: PackedFormat, seed: usize },
    /// An lhs of `e4m3` values under one scale a row ([`Fp8Rows`]), laid as `layout` says.
    Fp8Rows { layout: Fp8Layout },
    /// An lhs of [`Fp8Rows::between_peaks`], row after row.
    Fp8RowsBetweenPeaks,
    /// A plain `e4m3` rhs `[k, n]` holding `0` at every 32nd `k` and `4` elsewhere, so a packed
    /// `lhs`'s peak anchors add nothing and positive weights never cancel.
    E4m3BetweenPeaks,
    /// A rhs `[k, n]` packed along `k` in `format`, laid in the tile order the device's writer
    /// lays, its columns read as `roles` says.
    PackedInTiles {
        format: PackedFormat,
        seed: usize,
        roles: ColumnRoles,
    },
    /// An operand packed along `k` in `format`, laid in an explicit tile order.
    PackedInExplicitTiles {
        format: PackedFormat,
        seed: usize,
        words: tile_order::TileWords,
        tile: (usize, usize),
    },
}

/// `m × n`, `k` deep, of two operands stored as stated, written in `bf16`.
#[derive(Clone)]
pub(crate) struct PackedProduct {
    m: usize,
    n: usize,
    k: usize,
    lhs: Stored,
    rhs: Stored,
    /// The product on the host, computed once for every setting it is launched at: shared by the
    /// clones of one product, and reset by a builder that changes it.
    reference: Arc<OnceLock<HostData>>,
}

impl core::fmt::Debug for PackedProduct {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{}×{}×{}, lhs {:?}, rhs {:?}",
            self.m, self.n, self.k, self.lhs, self.rhs
        )
    }
}

/// An operand's values on the host, read at `(row of its own, k)`.
enum HostOperand {
    Dense {
        values: Vec<f32>,
        row_stride: usize,
        k_stride: usize,
    },
    Packed(HostSlabs),
}

impl HostOperand {
    fn at(&self, row: usize, k: usize) -> f32 {
        match self {
            HostOperand::Dense {
                values,
                row_stride,
                k_stride,
            } => values[row * row_stride + k * k_stride],
            HostOperand::Packed(slabs) => slabs.cell(0, k, row),
        }
    }
}

impl PackedProduct {
    /// A `1 × 1 × 1` product of `lhs` and `rhs`: its extents are stated by [`m`](Self::m),
    /// [`n`](Self::n) and [`k`](Self::k).
    pub(crate) fn of(lhs: Stored, rhs: Stored) -> Self {
        Self {
            m: 1,
            n: 1,
            k: 1,
            lhs,
            rhs,
            reference: Arc::default(),
        }
    }

    /// The same product with `m` rows.
    pub(crate) fn m(self, m: usize) -> Self {
        Self {
            m,
            reference: Arc::default(),
            ..self
        }
    }

    /// The same product with `n` columns.
    pub(crate) fn n(self, n: usize) -> Self {
        Self {
            n,
            reference: Arc::default(),
            ..self
        }
    }

    /// The same product, `k` deep.
    pub(crate) fn k(self, k: usize) -> Self {
        Self {
            k,
            reference: Arc::default(),
            ..self
        }
    }

    /// `count` `bf16` values in `[-1, 1)`.
    fn halves(count: usize) -> Vec<bf16> {
        (0..count)
            .map(|i| bf16::from_f32(((i * 7919 % 2003) as f32 / 1001.5) - 1.))
            .collect()
    }

    /// The stored `lhs` and `rhs` operands of this product on `client`'s device.
    pub(crate) fn operands(&self, client: &Client) -> (StoredTensor, StoredTensor) {
        (
            self.stored(client, MatmulOperand::Lhs, self.lhs),
            self.stored(client, MatmulOperand::Rhs, self.rhs),
        )
    }

    /// `count` `f16` values in `[-1, 1)`.
    fn f16_halves(count: usize) -> Vec<f16> {
        (0..count)
            .map(|i| f16::from_f32(((i * 7919 % 2003) as f32 / 1001.5) - 1.))
            .collect()
    }

    /// `[k, n]` `e4m3` values holding `0` where `k` is a multiple of 32 and `4` elsewhere.
    fn e4m3_between_peaks(k: usize, n: usize) -> Vec<e4m3> {
        (0..k)
            .flat_map(|kk| {
                let value = e4m3::from_f32(if kk.is_multiple_of(32) { 0. } else { 4. });
                core::iter::repeat_n(value, n)
            })
            .collect()
    }

    /// The tensors a routine reading rows as `rows_kind` says binds this product from on
    /// `client`'s device, the output left to the routine.
    ///
    /// # Errors
    ///
    /// What [`MatmulTensors::new`] declines.
    pub fn tensors(
        &self,
        client: &Client,
        rows_kind: MatmulRowsKind,
    ) -> Result<MatmulTensors, Decline> {
        let lhs = self.stored(client, MatmulOperand::Lhs, self.lhs);
        let rhs = self.stored(client, MatmulOperand::Rhs, self.rhs);
        MatmulTensors::new(client, lhs, rhs, rows_kind)
    }

    /// The packed slabs of `operand` in `format`, `rows` rows of `k`, seeded by `seed`.
    fn spec(&self, operand: MatmulOperand, format: PackedFormat, seed: usize) -> PackedSlabsSpec {
        PackedSlabsSpec {
            format,
            operand,
            slabs: 1,
            rows: match operand {
                MatmulOperand::Lhs => self.m,
                _ => self.n,
            },
            k: self.k,
            seed,
        }
    }

    /// The operand `operand`, stored as `stored`: `[m, k]` for the lhs, `[k, n]` for the rhs.
    fn stored(&self, client: &Client, operand: MatmulOperand, stored: Stored) -> StoredTensor {
        let dims = match operand {
            MatmulOperand::Lhs => [self.m, self.k],
            _ => [self.k, self.n],
        };
        match stored {
            Stored::Bf16 => {
                StoredTensor::plain(upload(client, &dims, &Self::halves(dims[0] * dims[1])))
            }
            Stored::F16 => {
                StoredTensor::plain(upload(client, &dims, &Self::f16_halves(dims[0] * dims[1])))
            }
            Stored::Packed { format, seed } => {
                PackedSlabs::new(client, self.spec(operand, format, seed)).matrix()
            }
            Stored::PackedViewedTransposed { format, seed } => {
                let matrix = PackedSlabs::new(client, self.spec(operand, format, seed)).matrix();
                Self::viewed_transposed(client, matrix, self.k)
            }
            Stored::Fp8Rows { layout } => Fp8Rows::of(dims).stored(client, layout),
            Stored::Fp8RowsBetweenPeaks => {
                Fp8Rows::between_peaks(dims).stored(client, Fp8Layout::Rows)
            }
            Stored::E4m3BetweenPeaks => {
                let values = Self::e4m3_between_peaks(dims[0], dims[1]);
                StoredTensor::plain(upload(client, &dims, &values))
            }
            Stored::PackedInTiles {
                format,
                seed,
                roles,
            } => {
                let hw = Hardware::from_client(client);
                let tile = stored_tile(
                    &hw,
                    operand,
                    StoredValues::Packed(tile_order::nvfp4_scheme()),
                    ElemType::Float(FloatKind::F16),
                )
                .expect("the device stores an NVFP4 weight in tiles");
                let tile = (tile.extent(K), tile.extent(N));
                PackedSlabs::new(client, self.spec(operand, format, seed)).in_tile_order_as(
                    client,
                    tile_words(&hw),
                    tile,
                    roles,
                )
            }
            Stored::PackedInExplicitTiles {
                format,
                seed,
                words,
                tile,
            } => PackedSlabs::new(client, self.spec(operand, format, seed))
                .in_tile_order(client, words, tile),
        }
    }

    /// `matrix`, `[n, k]` packed along `k`, as a framework's transpose restates it: bound as
    /// `[k, n]` under swapped strides, its blocks and words along its first dimension.
    fn viewed_transposed(client: &Client, matrix: StoredTensor, k: usize) -> StoredTensor {
        let mut scheme = matrix.scheme().expect("packed matrix has scheme");
        scheme.swap_block_dims(2, 0, 1);
        scheme.store = QuantStore::PackedU32(1);
        let mut values = matrix.values().transposed().into_binding();
        values.shape[0] = k;
        let mut scales = matrix.scales().cloned();
        let block_scales = scales.next().expect("block scales").transposed();
        StoredTensor::of_quantized(
            client,
            &Hardware::from_client(client),
            values,
            scheme,
            block_scales,
            scales.next(),
            [K, N],
        )
        .expect("a transposed view of a packed matrix reads as stored")
    }

    /// The operand's values on the host.
    fn host(&self, operand: MatmulOperand, stored: Stored) -> HostOperand {
        match (stored, operand) {
            (Stored::Bf16, MatmulOperand::Lhs) => HostOperand::Dense {
                values: Self::floats(self.m * self.k),
                row_stride: self.k,
                k_stride: 1,
            },
            (Stored::F16, MatmulOperand::Lhs) => HostOperand::Dense {
                values: Self::f16_floats(self.m * self.k),
                row_stride: self.k,
                k_stride: 1,
            },
            (Stored::Fp8Rows { .. }, _) => HostOperand::Dense {
                values: Fp8Rows::of([self.m, self.k]).dequantized(),
                row_stride: self.k,
                k_stride: 1,
            },
            (Stored::Fp8RowsBetweenPeaks, _) => HostOperand::Dense {
                values: Fp8Rows::between_peaks([self.m, self.k]).dequantized(),
                row_stride: self.k,
                k_stride: 1,
            },
            (Stored::E4m3BetweenPeaks, _) => HostOperand::Dense {
                values: Self::e4m3_between_peaks(self.k, self.n)
                    .into_iter()
                    .map(e4m3::to_f32)
                    .collect(),
                row_stride: 1,
                k_stride: self.n,
            },
            (Stored::Bf16, _) => HostOperand::Dense {
                values: Self::floats(self.k * self.n),
                row_stride: 1,
                k_stride: self.n,
            },
            (Stored::F16, _) => HostOperand::Dense {
                values: Self::f16_floats(self.k * self.n),
                row_stride: 1,
                k_stride: self.n,
            },
            (
                Stored::Packed { format, seed }
                | Stored::PackedViewedTransposed { format, seed }
                | Stored::PackedInTiles { format, seed, .. }
                | Stored::PackedInExplicitTiles { format, seed, .. },
                _,
            ) => HostOperand::Packed(self.spec(operand, format, seed).dequantized()),
        }
    }

    /// [`halves`](Self::halves) read back.
    fn floats(count: usize) -> Vec<f32> {
        Self::halves(count)
            .iter()
            .map(|half| half.to_f32())
            .collect()
    }

    /// [`f16_halves`](Self::f16_halves) read back.
    fn f16_floats(count: usize) -> Vec<f32> {
        Self::f16_halves(count)
            .iter()
            .map(|half| half.to_f32())
            .collect()
    }
}

impl RoutineProduct for PackedProduct {
    fn launch<R, M, SM>(
        &self,
        routine: &R,
        hw: &Hardware,
        client: &Client,
        settings: &R::Settings,
    ) -> Result<TensorHandle, Decline>
    where
        R: MatmulRoutine<M, SM>,
        M: MatmulMicrokernel,
    {
        let out_elem = match self.lhs {
            Stored::F16 => f16::elem_type_native(),
            _ => bf16::elem_type_native(),
        };
        let (out, bound) = Self::poisoned(client, Shape::from(vec![self.m, self.n]), out_elem);
        let _ = routine;
        let tensors = MatmulTensors::writing_into(
            client,
            self.stored(client, MatmulOperand::Lhs, self.lhs),
            self.stored(client, MatmulOperand::Rhs, self.rhs),
            bound,
            R::ROWS_KIND,
        )?;
        let tensors = if R::WRITE == MatmulCubeWrite::LastArrival {
            match Matmul::workspace_bytes_for_problem(hw, &tensors.problem()) {
                Some(bytes) => tensors.with_workspace(used_workspace(client, bytes)),
                None => tensors,
            }
        } else {
            tensors
        };
        let (blueprint, grid) = R::prepare(hw, &tensors.problem(), settings)?;
        R::dispatch_into_buffer(&tensors, blueprint, grid)?;
        Ok(out)
    }

    fn reference(&self) -> HostData {
        self.reference
            .get_or_init(|| {
                let (m, n, k) = (self.m, self.n, self.k);
                let lhs = self.host(MatmulOperand::Lhs, self.lhs);
                let rhs = self.host(MatmulOperand::Rhs, self.rhs);
                let (lhs_ref, rhs_ref) = (&lhs, &rhs);
                let lhs_values: Vec<f32> = (0..m)
                    .flat_map(|row| (0..k).map(move |kk| lhs_ref.at(row, kk)))
                    .collect();
                let rhs_values: Vec<f32> = (0..k)
                    .flat_map(|kk| (0..n).map(move |col| rhs_ref.at(col, kk)))
                    .collect();
                let lhs_host =
                    HostData::row_major(HostDataVec::F32(lhs_values), Shape::new([m, k]));
                let rhs_host =
                    HostData::row_major(HostDataVec::F32(rhs_values), Shape::new([k, n]));
                HostMatmul::evaluate(&lhs_host, &rhs_host, ElemType::Float(FloatKind::F32), None)
            })
            .clone()
    }

    fn tolerance(&self) -> f32 {
        BF16_TOLERANCE
    }
}
