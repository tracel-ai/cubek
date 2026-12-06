//! A product whose cubes hand their boxes whole to a sink ([`MatmulSink::WholeBoxes`]): a sink
//! copying each box it is handed into a buffer writes the product.

use cubecl::client::Client;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::kind::Write;
use cubecl::tile::launch::{Buffered, Decline, SinkLaunch, Unbound};
use cubecl::zspace::{Shape, Strides};
use cubek_matmul::kernels::tensor::{PlainTensor, StoredTensor};
use cubek_matmul::kernels::{
    CubeStagedTmaStoredMatmulRoutine, CubeStagedTmaStoredMatmulRoutineSettings, MatmulRoutine,
    MatmulRoutineProblem,
};
use cubek_microkernel::matmul::{MatmulOperands, MatmulSink};
use cubek_std::Hardware;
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
    /// The product's rows and columns.
    shape: [usize; 2],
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
            <Product as RoutineProduct>::poisoned(client, Shape::new(case.shape), element);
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

/// Every box handed whole and copied into a buffer by the sink is the product's: NVFP4 inputs at
/// every block-scaled setting, and `f16` ones at the routine's own, beside no filling plane and
/// two, `300 × 512 × 512`, the rows no box divides. A device with no bulk tensor copy lists no
/// such setting, and skips.
#[test]
fn a_box_handed_whole_equals_the_product() {
    let client = cubecl::test_device().client();
    let hw = Hardware::from_client(&client);
    let routine = CubeStagedTmaStoredMatmulRoutine;
    let (m, n, k) = (300, 512, 512);
    let nvfp4 = PackedProduct::of(
        Stored::Packed {
            format: PackedFormat::Nvfp4,
            seed: 1,
        },
        Stored::Packed {
            format: PackedFormat::Nvfp4,
            seed: 2,
        },
    )
    .m(m)
    .n(n)
    .k(k);
    let packings = {
        let (lhs, rhs) = nvfp4.operands(&client);
        MatmulOperands {
            lhs: lhs.packing(),
            rhs: rhs.packing(),
            out: None,
        }
    };
    let float = Product::of(F16).m(m).n(n).k(k);
    let filling = |settings: CubeStagedTmaStoredMatmulRoutineSettings| {
        [0, 2].map(|filling_planes| CubeStagedTmaStoredMatmulRoutineSettings {
            filling_planes,
            ..settings
        })
    };
    let mut cases = Vec::new();
    if let Some(columns) = CubeStagedTmaStoredMatmulRoutine::whole_box_columns(&hw, &packings) {
        cases.extend(
            routine
                .block_scaled_settings(&hw)
                .into_iter()
                .map(|settings| BoxCase {
                    settings,
                    column_group: columns,
                    shape: [m, n],
                    product: BoxedProduct::Packed(nvfp4.clone()),
                }),
        );
    }
    let float_inputs = MatmulOperands::all(None);
    if let Some(columns) = CubeStagedTmaStoredMatmulRoutine::whole_box_columns(&hw, &float_inputs) {
        cases.extend(
            CubeStagedTmaStoredMatmulRoutine::settings(&hw)
                .into_iter()
                .flat_map(filling)
                .map(|settings| BoxCase {
                    settings,
                    column_group: columns,
                    shape: [m, n],
                    product: BoxedProduct::Float(float.clone()),
                }),
        );
    }
    InWholeBoxes { hw }.check_some(cases);
}
