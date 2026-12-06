//! A product whose cubes hand their boxes whole to a sink ([`MatmulSink::WholeBoxes`]): a sink
//! copying each box it is handed into a buffer writes the product.

use cubecl::client::Client;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::kind::Write;
use cubecl::tile::launch::{Buffered, Decline, SinkLaunch, Unbound};
use cubecl::zspace::{Shape, Strides};
use cubek_matmul::kernels::tensor::{PlainTensor, StoredTensor};
use cubek_matmul::kernels::{
    CubeStagedMatmulRoutine, CubeStagedTmaStoredMatmulRoutine,
    CubeStagedTmaStoredMatmulRoutineSettings, MatmulRoutine, MatmulRoutineProblem,
};
use cubek_matmul::tiled::storage;
use cubek_microkernel::matmul::{MatmulOperands, MatmulSink};
use cubek_std::Hardware;
use cubek_std::matmul_dimensions::{K, N};
use cubek_std::routine::Routine;
use cubek_test_utils::{HostData, ScopeChecker, Written};

use crate::matmul::{F16, Product};
use crate::tiled::RoutineProduct;
use crate::tiled::packed::{PackedFormat, PackedProduct, Stored};

/// A product the box test launches: a float one, or one of two packed inputs.
#[derive(Debug, Clone)]
enum BoxedProduct {
    Float(Product),
    Packed(PackedProduct),
}

impl BoxedProduct {
    /// Its inputs, and the element the product is written in.
    fn operands(&self, client: &Client) -> (StoredTensor, StoredTensor, cubecl::ir::ElemType) {
        match self {
            Self::Float(product) => {
                let (lhs, rhs, _) = product.tensors(client);
                let element = lhs.dtype;
                let plain = |handle| StoredTensor::plain(PlainTensor::of_handle(handle));
                (plain(lhs), plain(rhs), element)
            }
            Self::Packed(product) => {
                let (lhs, rhs) = product.operands(client);
                (lhs, rhs, MatmulRoutineProblem::PACKED)
            }
        }
    }
}

/// One setting of the routine handing its boxes whole, on one product.
#[derive(Debug, Clone)]
struct BoxCase {
    settings: CubeStagedTmaStoredMatmulRoutineSettings,
    column_group: usize,
    /// The product's output shape, as its reference states it: `[rows, columns]`, under a leading
    /// batch of one for a float product.
    shape: Vec<usize>,
    product: BoxedProduct,
}

/// The routine handing its boxes whole, launched on `hw`.
struct InWholeBoxes {
    hw: Hardware,
}

/// `lhs · rhs` launched by `routine` at `settings`, each cube's box handed whole to a sink, in
/// groups of `column_group` columns, that copies it into `out`.
///
/// # Errors
///
/// Why the routine runs no such product.
#[allow(clippy::too_many_arguments)]
fn launch_in_whole_boxes<R, M, SM>(
    routine: R,
    hw: &Hardware,
    client: &Client,
    lhs: StoredTensor,
    rhs: StoredTensor,
    out: &TensorHandle,
    settings: &R::Settings,
    column_group: usize,
) -> Result<(), Decline>
where
    R: MatmulRoutine<M, SM>,
    M: cubek_microkernel::matmul::MatmulMicrokernel,
{
    let prepared = routine.sink_launch_on(
        hw,
        client,
        lhs,
        rhs,
        settings,
        MatmulSink::WholeBoxes { column_group },
    )?;
    let launcher = prepared.launcher().clone();
    let (out, element) = (out.clone(), out.dtype);
    prepared.launch::<Buffered>(move |unbound: Unbound| {
        // The buffer restated as the sink's dense output is: the same bytes.
        let mut binding = out.binding();
        binding.shape = Shape::from(unbound.geometry.shape().to_vec());
        binding.strides = Strides::new(unbound.geometry.strides());
        let bound = launcher
            .arg(binding, element)
            .dimensions(unbound.spec.dimensions())
            .vectorize(unbound.vector_value_count)
            .build()
            .expect("the copied boxes bind as the sink's spec states");
        (bound, Write::Replace)
    });
    Ok(())
}

impl ScopeChecker for InWholeBoxes {
    type Case = BoxCase;

    fn launch(&self, client: &Client, case: &BoxCase) -> Result<Vec<Written>, Decline> {
        let (lhs, rhs, element) = case.product.operands(client);
        let (out, _) =
            <Product as RoutineProduct>::poisoned(client, Shape::from(case.shape.clone()), element);
        launch_in_whole_boxes(
            CubeStagedTmaStoredMatmulRoutine,
            &self.hw,
            client,
            lhs,
            rhs,
            &out,
            &case.settings,
            case.column_group,
        )?;
        Ok(Product::written(out))
    }

    fn reference(&self, case: &BoxCase) -> Vec<HostData> {
        vec![match &case.product {
            BoxedProduct::Float(product) => product.reference(),
            BoxedProduct::Packed(product) => RoutineProduct::reference(product),
        }]
    }

    fn tolerance(&self, case: &BoxCase) -> f32 {
        match &case.product {
            BoxedProduct::Float(product) => RoutineProduct::tolerance(product),
            BoxedProduct::Packed(product) => RoutineProduct::tolerance(product),
        }
    }
}

/// Every box handed whole and copied into a buffer by the sink is the product's, over the operands
/// the TMA-stored routine serves as a model hands them: NVFP4 activations in rows against an NVFP4
/// weight in the tile order its writer lays on this device, in the tiles of the product's
/// block-scaled step, at every block-scaled setting; and `f16` activations against a weight
/// stored `[n, k]`, its rows along `k`, at the routine's own settings, beside no filling plane and
/// two. `300 × 512 × 512`, the rows no box divides. A device with no bulk tensor copy lists no such
/// setting, and skips.
#[test]
fn a_box_handed_whole_equals_the_product() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let routine = CubeStagedTmaStoredMatmulRoutine;
    let (m, n, k) = (300, 512, 512);
    let mut nvfp4_cases = Vec::new();
    if let Some(nvfp4) = nvfp4_in_tile_order(&client, &hw, m, n, k) {
        // The columns a model's gate/up weight groups its pairs of runs of 32 in.
        // `whole_box_columns` states none of the buffers a weight in tile order lands from, and
        // answers none for one.
        nvfp4_cases.extend(
            routine
                .block_scaled_settings(&hw)
                .into_iter()
                .map(|settings| BoxCase {
                    settings,
                    column_group: 64,
                    shape: vec![m, n],
                    product: BoxedProduct::Packed(nvfp4.clone()),
                }),
        );
    }
    let float = Product::of(F16).m(m).n(n).k(k).rhs_along_k();
    let filling = |settings: CubeStagedTmaStoredMatmulRoutineSettings| {
        [0, 2].map(|filling_planes| CubeStagedTmaStoredMatmulRoutineSettings {
            filling_planes,
            ..settings
        })
    };
    let mut float_cases = Vec::new();
    let float_inputs = MatmulOperands::all(None);
    if let Some(columns) = CubeStagedTmaStoredMatmulRoutine::whole_box_columns(&hw, &float_inputs) {
        float_cases.extend(
            CubeStagedTmaStoredMatmulRoutine::settings(&hw)
                .into_iter()
                .flat_map(filling)
                .map(|settings| BoxCase {
                    settings,
                    column_group: columns,
                    shape: vec![1, m, n],
                    product: BoxedProduct::Float(float.clone()),
                }),
        );
    }
    let checker = InWholeBoxes { hw };
    let mut launched = 0;
    for (inputs, cases) in [("NVFP4", nvfp4_cases), ("f16", float_cases)] {
        let (count, refused) = checker.attempt_all(cases);
        match count {
            0 => println!("SKIPPED {inputs}: no case launched; refused: {refused:?}"),
            _ => println!("LAUNCHED {inputs}: {count} cases; refused: {refused:?}"),
        }
        launched += count;
    }
    if launched == 0 {
        println!("SKIPPED: no case launched");
    }
}

/// An `m × n × k` NVFP4 product as a model's projection runs it on `hw`: the activations in rows,
/// the weight laid in tile order in the tiles of the product's block-scaled step
/// ([`CubeStagedMatmulRoutine::block_scaled_step`]), its words as this device's readers take
/// them. `None` on a device with no block-scaled instruction over NVFP4.
pub(crate) fn nvfp4_in_tile_order(
    client: &Client,
    hw: &Hardware,
    m: usize,
    n: usize,
    k: usize,
) -> Option<PackedProduct> {
    let in_rows = |seed| Stored::Packed {
        format: PackedFormat::Nvfp4,
        seed,
    };
    let (lhs, rhs) = PackedProduct::of(in_rows(1), in_rows(2))
        .m(m)
        .n(n)
        .k(k)
        .operands(client);
    let step = CubeStagedMatmulRoutine::block_scaled_step(
        hw,
        &MatmulOperands {
            lhs: lhs.packing(),
            rhs: rhs.packing(),
            out: None,
        },
    )?;
    let weight = Stored::Nvfp4InTileOrder {
        seed: 2,
        words: storage::tile_words(hw),
        tile: (step.along(K), step.along(N)),
    };
    Some(PackedProduct::of(in_rows(1), weight).m(m).n(n).k(k))
}
