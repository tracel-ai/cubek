//! Rows laid out in pairs of runs gate as the same rows laid out `[gate | up]` do, into every
//! output a launch writes: the halves launch is the reference, byte for byte.

use cubecl::client::Client;
use cubecl::ir::{ElemType, UIntKind};
use cubecl::prelude::TensorBinding;
use cubecl::quant::scheme::ScaleDtype;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::Dimension;
use cubecl::tile::kind::Field;
use cubecl::tile::launch::Decline;
use cubecl::tile::layout::Stagger;
use cubecl::zspace::metadata::Metadata;
use cubek_matmul::kernels::select::packed::nvfp4_scheme;
use cubek_matmul::kernels::tensor::{PlainTensor, StoredTensor};
use cubek_matmul::tiled::storage::{self, StoredColumns};
use cubek_std::Hardware;
use cubek_std::layout::stored::Operand;
use cubek_std::layout::tile_order::{self, TileOrder};
use cubek_std::matmul_dimensions::{K, M};
use cubek_swiglu::kernels::{CubeSwigluRoutine, SwigluCall, SwigluRoutineCandidate};
use cubek_test_utils::Nvfp4Out;

use crate::swiglu::encoded::{TENSOR_SCALE, stored};
use crate::swiglu::{ELEMENTS, F32, FusedRows};

/// The output a case writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PairsOut {
    /// A dense buffer the launch allocates.
    Dense,
    /// NVFP4 rows, in rows.
    Nvfp4InRows,
    /// NVFP4 rows, in the tile order this device's readers take.
    Nvfp4InTiles,
    /// A float matrix stored in tiles.
    Tiled,
}

/// The run every case lays its rows in: a box of the gated product's columns halved.
const RUN: usize = 32;

/// Rows whole tiles of every stored output, of a prompt's count.
const ROWS: FusedRows = FusedRows {
    rows: 296,
    dim: 1024,
};

/// `call` gated into a fresh output of kind `out`, read back as its bytes: `None` where the
/// device or the setting declines it.
fn gated_bytes(
    client: &Client,
    candidate: &SwigluRoutineCandidate<CubeSwigluRoutine>,
    call: &SwigluCall,
    out: PairsOut,
) -> Result<Option<Vec<Vec<u8>>>, Decline> {
    let read = |handle: &TensorHandle| {
        client
            .read_one_unchecked_tensor(handle.clone().into_copy_descriptor())
            .to_vec()
    };
    let FusedRows { rows, dim } = ROWS;
    Ok(Some(match out {
        PairsOut::Dense => vec![read(&candidate.launch(call)?)],
        PairsOut::Nvfp4InRows => {
            let encoded = Nvfp4Out::new(client, rows, dim, TENSOR_SCALE);
            candidate.launch_encoded(call, stored(&encoded))?;
            vec![read(&encoded.words), read(&encoded.scales)]
        }
        PairsOut::Nvfp4InTiles => {
            let Some((matrix, words, scales)) = in_tile_order(client, rows, dim) else {
                return Ok(None);
            };
            candidate.launch_encoded(call, matrix)?;
            vec![read(&words), read(&scales)]
        }
        PairsOut::Tiled => {
            let tiled = storage::empty(
                client,
                &[rows, dim],
                &[M, K],
                call.both.elem,
                None,
                storage::matrix_storage(client, call.both.elem, [(M, 4), (K, 32)]),
            )
            .expect("whole tiles of the rows");
            candidate.launch_tiled(call, PlainTensor::of_handle(tiled.clone()))?;
            vec![read(&tiled)]
        }
    }))
}

/// A `[rows, dim]` NVFP4 matrix of zeros laid in the tile order this device's readers take, as
/// an lhs, its tiles 128 values by 8 rows, and the words and scales buffers behind it: `None`
/// where the device lays no such order.
fn in_tile_order(
    client: &Client,
    rows: usize,
    dim: usize,
) -> Option<(StoredTensor, TensorHandle, TensorHandle)> {
    let hw = Hardware::from_client(client);
    let scheme = nvfp4_scheme();
    let byte_bits = u8::BITS as usize;
    let transaction =
        Stagger::new(hw.transaction_bytes() * byte_bits, byte_bits).expect("bytes divide it");
    let order = TileOrder::laid(&scheme, storage::tile_words(&hw), (128, 8))?
        .staggered(transaction)
        .for_matrix(dim, rows);
    let word = ElemType::UInt(UIntKind::U32);
    let words_per_load = hw.load_values(word);
    let blocks = dim / order.block();
    let in_rows = Nvfp4Out::new(client, rows, dim, TENSOR_SCALE);
    let relayout = |source: TensorBinding, dimensions: &[Dimension], field, storage| {
        storage::tile(
            client,
            source,
            dimensions,
            word,
            Some(field),
            storage,
            StoredColumns::AsStored,
        )
        .unwrap_or_else(|err| panic!("the rows lay out in tile order: {err:?}"))
    };
    let values = PlainTensor::of_handle(in_rows.words.clone()).bound_as(Metadata::new(
        [rows, blocks, order.block()],
        [dim, order.block(), 1],
    ));
    let values = relayout(
        values,
        &tile_order::values_dimensions(M),
        Field::from(scheme.value),
        order.values_storage(M, words_per_load),
    );
    let scales = match order.scales_storage(M, order.rows_a_load(M, words_per_load)) {
        None => in_rows.scales.clone(),
        Some(storage) => relayout(
            PlainTensor::of_handle(in_rows.scales.clone())
                .bound_as(Metadata::new([rows, blocks], [blocks, 1])),
            &tile_order::scales_dimensions(M),
            Field::of_scale(ScaleDtype::UE4M3),
            storage,
        ),
    };
    let words = PlainTensor::of_handle(values.clone()).viewed(tile_order::swapped(
        &tile_order::matrix_values(&values.metadata),
    ));
    let sized = [(M, rows), (K, dim)];
    let operand = Operand::of_scheme(&scheme, K, [M, K]).expect("NVFP4 blocks k");
    let tiles = StoredTensor::read_in_tiles(&hw, sized, operand, &words.meta()).ok()?;
    let matrix = StoredTensor::new(
        words,
        PlainTensor::of_handle(scales.clone()),
        Some(PlainTensor::of_handle(in_rows.tensor_scale.clone())),
        scheme,
        K,
        Some(tiles),
        sized,
    );
    Some((matrix, values, scales))
}

/// Rows laid out in pairs of runs of 32 gate, byte for byte, as the same rows laid out
/// `[gate | up]` do, at every setting: into a dense buffer and a float matrix stored in tiles in
/// both elements, and encoded into NVFP4 in rows and in the tile order this device's readers take.
/// A case the device or the setting declines for the halves is passed over; one launched for the
/// halves is launched for the pairs too.
#[test]
fn a_swiglu_in_pair_runs_equals_one_in_halves() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let mut launched = Vec::new();
    for candidate in SwigluRoutineCandidate::list(CubeSwigluRoutine, &hw) {
        let cases = ELEMENTS
            .into_iter()
            .flat_map(|element| [(PairsOut::Dense, element), (PairsOut::Tiled, element)])
            .chain([(PairsOut::Nvfp4InRows, F32), (PairsOut::Nvfp4InTiles, F32)]);
        for (out, element) in cases {
            let case = format!("{} into {out:?} at {element:?}", candidate.settings());
            let halves = ROWS.call(&client, element);
            let Ok(Some(expected)) = gated_bytes(&client, &candidate, &halves, out) else {
                continue;
            };
            let pairs = ROWS.call_in_runs(&client, element, RUN);
            let got = gated_bytes(&client, &candidate, &pairs, out)
                .unwrap_or_else(|why| panic!("{case}: the pairs declined: {why:?}"))
                .expect("the device lays the order it laid for the halves");
            assert!(got == expected, "{case}: the pairs gate otherwise");
            launched.push((out, element));
        }
    }
    for out in [
        PairsOut::Dense,
        PairsOut::Tiled,
        PairsOut::Nvfp4InRows,
        PairsOut::Nvfp4InTiles,
    ] {
        if !launched.iter().any(|&(launched, _)| launched == out) {
            println!("SKIPPED {out:?}: no setting launched it on this device");
        }
    }
    assert!(
        !launched.is_empty(),
        "the floor gates dense rows everywhere"
    );
}

/// Pairs of runs that are not whole NVFP4 blocks decline before encoding anything.
#[test]
fn pair_runs_of_part_blocks_decline_an_nvfp4_output() {
    let client = cubecl::test_device().client();
    let floor = SwigluRoutineCandidate::floor(&Hardware::from_client(&client));
    let rows = FusedRows { rows: 2, dim: 192 };
    let encoded = Nvfp4Out::new(&client, rows.rows, rows.dim, TENSOR_SCALE);

    let declined = floor
        .launch_encoded(&rows.call_in_runs(&client, F32, 24), stored(&encoded))
        .err();

    assert_eq!(
        declined,
        Some(cubek_swiglu::kernels::SWIGLU_RUN_NOT_WHOLE_BLOCKS)
    );
}
