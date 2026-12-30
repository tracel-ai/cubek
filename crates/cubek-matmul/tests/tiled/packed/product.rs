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
use cubecl::zspace::metadata::Metadata;
use cubek_matmul::Matmul;
use cubek_matmul::kernels::tensor::{PlainTensor, StoredTensor};
use cubek_matmul::kernels::{MatmulPrepared, MatmulRoutineSettings, MatmulTensors};
use cubek_matmul::tiled::storage::{StoredValues, stored_tile, tile_words};
use cubek_microkernel::matmul::{MatmulOperand, MatmulRowsKind};
use cubek_std::Hardware;
use cubek_std::layout::{ColumnRoles, tile_order};
use cubek_std::matmul_dimensions::{K, M, N};
use cubek_test_utils::{HostData, HostDataVec, HostMatmul};
use half::{bf16, f16};

use crate::tiled::packed::fp8::{Fp8Layout, Fp8Rows};
use crate::tiled::packed::{HostSlabs, PackedFormat, PackedSlabs, PackedSlabsSpec, pitched_words};
use crate::tiled::{RoutineProduct, upload, used_workspace, uses_workspace};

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
    /// A rhs packed along `k` in `format`, its block scales held four to a `u32` word.
    PackedScalesInWords { format: PackedFormat, seed: usize },
    /// A rhs `[n, k]` packed along `k` in `format`, seen through the transposed view `[k, n]` a
    /// framework hands a tied embedding to the vocabulary head: its words run along the view's
    /// first dimension. Each row of scales is stored in `scale_pitch_bytes` bytes, and each row
    /// of words in `word_pitch` words, dense when `None`.
    PackedViewedTransposed {
        format: PackedFormat,
        seed: usize,
        scale_pitch_bytes: Option<usize>,
        word_pitch: Option<usize>,
    },
    /// An lhs `[m, k]` packed along `k` in `format`, each row of words stored in `word_pitch`
    /// words.
    PackedPitchedWords {
        format: PackedFormat,
        seed: usize,
        word_pitch: usize,
    },
    /// A rhs `[k, n]` packed along `n` in `format`, each row's words and blocks running over its
    /// columns.
    PackedAlongN { format: PackedFormat, seed: usize },
    /// An lhs of `e4m3` values under one scale a row ([`Fp8Rows`]), laid as `layout` says.
    Fp8Rows { layout: Fp8Layout },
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
    PackedAlongN(HostSlabs),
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
            HostOperand::PackedAlongN(slabs) => slabs.cell(0, row, k),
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

    /// The rows of a rhs packed along `n`: `k` of them, as the rows of an lhs `n` deep.
    fn spec_along_n(&self, format: PackedFormat, seed: usize) -> PackedSlabsSpec {
        PackedSlabsSpec {
            format,
            operand: MatmulOperand::Lhs,
            slabs: 1,
            rows: self.k,
            k: self.n,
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
            Stored::PackedScalesInWords { format, seed } => Self::scales_in_words(
                PackedSlabs::new(client, self.spec(operand, format, seed)).matrix(),
                (self.n, self.k),
            ),
            Stored::PackedViewedTransposed {
                format,
                seed,
                scale_pitch_bytes,
                word_pitch,
            } => Self::viewed_transposed(
                client,
                PackedSlabs::pitched(client, self.spec(operand, format, seed), scale_pitch_bytes)
                    .matrix(),
                self.k,
                word_pitch,
            ),
            Stored::PackedPitchedWords {
                format,
                seed,
                word_pitch,
            } => Self::pitched_word_rows(
                client,
                PackedSlabs::new(client, self.spec(operand, format, seed)).matrix(),
                self.k,
                word_pitch,
            ),
            Stored::PackedAlongN { format, seed } => {
                PackedSlabs::new(client, self.spec_along_n(format, seed))
                    .matrix()
                    .renamed(K, N)
                    .renamed(M, K)
            }
            Stored::Fp8Rows { layout } => Fp8Rows::of(dims).stored(client, layout),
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

    /// `matrix`, `[n, k]` packed along `k` under block scales a byte each, its scales restated as
    /// the `u32` words holding them.
    fn scales_in_words(matrix: StoredTensor, (n, k): (usize, usize)) -> StoredTensor {
        let mut scales = matrix.scales().cloned();
        let bytes = scales.next().expect("block scales");
        let row_words = bytes.shape()[1] / size_of::<u32>();
        let words = PlainTensor::new(
            bytes.bound_as(Metadata::new([n, row_words], [row_words, 1])),
            u32::elem_type_native(),
        );
        StoredTensor::new(
            matrix.values().clone(),
            words,
            scales.next(),
            matrix.scheme().expect("packed matrix has scheme"),
            K,
            None,
            [(N, n), (K, k)],
        )
    }

    /// `matrix`, `[m, k]` packed along `k`, each row of its words stored in `word_pitch` words.
    fn pitched_word_rows(
        client: &Client,
        matrix: StoredTensor,
        k: usize,
        word_pitch: usize,
    ) -> StoredTensor {
        let mut values = pitched_words(client, matrix.values(), word_pitch).into_binding();
        values.shape[1] = k;
        let mut scales = matrix.scales().cloned();
        let block_scales = scales.next().expect("block scales");
        StoredTensor::of_quantized(
            client,
            &Hardware::from_client(client),
            values,
            matrix.scheme().expect("packed matrix has scheme"),
            block_scales,
            scales.next(),
            [M, K],
        )
        .expect("a packed matrix in padded rows reads as stored")
    }

    /// `matrix`, `[n, k]` packed along `k`, as a framework's transpose restates it: bound as
    /// `[k, n]` under swapped strides, its blocks and words along its first dimension, each row of
    /// words stored in `word_pitch` words.
    fn viewed_transposed(
        client: &Client,
        matrix: StoredTensor,
        k: usize,
        word_pitch: Option<usize>,
    ) -> StoredTensor {
        let mut scheme = matrix.scheme().expect("packed matrix has scheme");
        scheme.swap_block_dims(2, 0, 1);
        scheme.store = QuantStore::PackedU32(1);
        let words = match word_pitch {
            Some(pitch) => pitched_words(client, matrix.values(), pitch),
            None => matrix.values().clone(),
        };
        let mut values = words.transposed().into_binding();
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
                | Stored::PackedScalesInWords { format, seed }
                | Stored::PackedViewedTransposed { format, seed, .. }
                | Stored::PackedPitchedWords { format, seed, .. }
                | Stored::PackedInTiles { format, seed, .. }
                | Stored::PackedInExplicitTiles { format, seed, .. },
                _,
            ) => HostOperand::Packed(self.spec(operand, format, seed).dequantized()),
            (Stored::PackedAlongN { format, seed }, _) => {
                HostOperand::PackedAlongN(self.spec_along_n(format, seed).dequantized())
            }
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
    fn launch(
        &self,
        hw: &Hardware,
        client: &Client,
        settings: MatmulRoutineSettings,
    ) -> Result<TensorHandle, Decline> {
        let out_elem = match self.lhs {
            Stored::F16 => f16::elem_type_native(),
            _ => bf16::elem_type_native(),
        };
        let (out, bound) = Self::poisoned(client, Shape::from(vec![self.m, self.n]), out_elem);
        let tensors = MatmulTensors::writing_into(
            client,
            self.stored(client, MatmulOperand::Lhs, self.lhs),
            self.stored(client, MatmulOperand::Rhs, self.rhs),
            bound,
            settings.rows_kind(),
        )?;
        let tensors = if uses_workspace(settings) {
            match Matmul::workspace_bytes_for_problem(hw, &tensors.problem()) {
                Some(bytes) => tensors.with_workspace(used_workspace(client, bytes)),
                None => tensors,
            }
        } else {
            tensors
        };
        let prepared = MatmulPrepared::prepare(hw, &tensors.problem(), settings)?;
        prepared.launch(&tensors)?;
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
