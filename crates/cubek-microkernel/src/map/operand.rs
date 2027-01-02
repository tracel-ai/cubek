use crate::map::{MAX_MAP_INPUT_COUNT, MAX_MAP_TILE_OPERAND_COUNT, MapProgram};
use cubecl::tile::launch::VectorRequirement;
use cubecl::tile::{Dimension, Region, Tile};
use cubecl::{self as cubecl, CubeType, cube, prelude::*};

/// Tile operand slot bound by a map microkernel for vectorization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MapTileOperand {
    /// Input tile operand at index `0..MAX_MAP_TILE_OPERAND_COUNT`.
    Input(u8),
    /// Output tile operand.
    Out,
}

impl MapTileOperand {
    /// Vectorization requirements for `operand_count` input tiles and one output tile reading and
    /// writing runs of `elements` contiguous elements at one shared vector width.
    ///
    /// # Assumptions
    ///
    /// - `operand_count <= MAX_MAP_TILE_OPERAND_COUNT`.
    ///
    /// # Guarantees
    ///
    /// - Emits an `Access` of `elements` for every active input and the output, and ties each
    ///   active input's vector width together with the output's.
    pub fn along_run(
        operand_count: usize,
        elements: usize,
    ) -> impl Iterator<Item = VectorRequirement<Self>> {
        let input_reqs = (0..operand_count).flat_map(move |idx| {
            let operand = Self::Input(idx as u8);
            [
                VectorRequirement::Access { operand, elements },
                VectorRequirement::Together {
                    operand,
                    with: Self::Out,
                },
            ]
        });
        let out_req = core::iter::once(VectorRequirement::Access {
            operand: Self::Out,
            elements,
        });
        input_reqs.chain(out_req)
    }
}

/// Optional input tile slots (`in0..in5`) handed to map microkernels, compiling away absent slots
/// via [`ComptimeOption`].
///
/// # Assumptions
///
/// - Every `operand_index` referenced by a [`MapProgram`] passed to [`build_views`](Self::build_views)
///   lies in `0..MAX_MAP_TILE_OPERAND_COUNT` and names a `ComptimeOption::Some` field.
///
/// # Guarantees
///
/// - Absent slots emit no runtime bindings or address arithmetic.
#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct MapInputTiles {
    /// Input tile slot 0.
    pub in0: ComptimeOption<Tile>,
    /// Input tile slot 1.
    pub in1: ComptimeOption<Tile>,
    /// Input tile slot 2.
    pub in2: ComptimeOption<Tile>,
    /// Input tile slot 3.
    pub in3: ComptimeOption<Tile>,
    /// Input tile slot 4.
    pub in4: ComptimeOption<Tile>,
    /// Input tile slot 5.
    pub in5: ComptimeOption<Tile>,
}

#[cube]
impl MapInputTiles {
    /// Constructs an input tile bundle with every slot absent.
    pub fn empty() -> Self {
        MapInputTiles {
            in0: ComptimeOption::new_None(),
            in1: ComptimeOption::new_None(),
            in2: ComptimeOption::new_None(),
            in3: ComptimeOption::new_None(),
            in4: ComptimeOption::new_None(),
            in5: ComptimeOption::new_None(),
        }
    }

    /// Windows every present input tile onto `region`.
    pub fn window(&self, region: &Region) -> Self {
        MapInputTiles {
            in0: window_optional_tile(&self.in0, region),
            in1: window_optional_tile(&self.in1, region),
            in2: window_optional_tile(&self.in2, region),
            in3: window_optional_tile(&self.in3, region),
            in4: window_optional_tile(&self.in4, region),
            in5: window_optional_tile(&self.in5, region),
        }
    }

    /// Builds the active view tiles for `program`, applying each
    /// [`MapInputView`](crate::map::MapInputView)'s optional role restriction.
    ///
    /// # Panics
    ///
    /// Panics at kernel expansion if `program.input_count > MAX_MAP_INPUT_COUNT`, an active
    /// `operand_index >= MAX_MAP_TILE_OPERAND_COUNT`, or an active `operand_index` names an absent
    /// slot.
    pub fn build_views(&self, #[comptime] program: MapProgram) -> Sequence<Tile> {
        comptime!(assert!(
            program.input_count <= MAX_MAP_INPUT_COUNT,
            "MapInputTiles::build_views: MapProgram input_count ({}) must be <= {MAX_MAP_INPUT_COUNT}",
            program.input_count,
        ));
        let mut views = Sequence::<Tile>::new();
        #[allow(
            clippy::needless_range_loop,
            reason = "CubeCL #[unroll] loops require an integer range"
        )]
        #[unroll]
        for input_idx in 0..program.input_count {
            let spec = comptime!(program.inputs[input_idx]);
            let tile = select_input_tile(self, spec.operand_index);
            views.push(restrict_if_present(&tile, spec.restricted_dim));
        }
        views
    }
}

#[cube]
fn window_optional_tile(tile: &ComptimeOption<Tile>, region: &Region) -> ComptimeOption<Tile> {
    tile.as_ref().map(|t| t.at(region))
}

#[cube]
fn select_input_tile(inputs: &MapInputTiles, #[comptime] operand_index: u8) -> Tile {
    comptime!(assert!(
        usize::from(operand_index) < MAX_MAP_TILE_OPERAND_COUNT,
        "select_input_tile: operand_index ({operand_index}) must be < {MAX_MAP_TILE_OPERAND_COUNT}",
    ));
    match operand_index {
        0 => unwrap_input_tile(&inputs.in0),
        1 => unwrap_input_tile(&inputs.in1),
        2 => unwrap_input_tile(&inputs.in2),
        3 => unwrap_input_tile(&inputs.in3),
        4 => unwrap_input_tile(&inputs.in4),
        _ => unwrap_input_tile(&inputs.in5),
    }
}

#[cube]
fn unwrap_input_tile(tile: &ComptimeOption<Tile>) -> Tile {
    tile.as_ref()
        .unwrap_or_else(|| comptime!(panic!("MapProgram referenced an absent input tile operand")))
        .clone()
}

#[cube]
fn restrict_if_present(tile: &Tile, #[comptime] restricted: Option<(Dimension, usize)>) -> Tile {
    match restricted {
        Some((dim, index)) => tile.restricted(dim, index),
        None => tile.clone(),
    }
}
