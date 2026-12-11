//! What a Component Test of a convolution microkernel shares: small tensors of whole numbers bound
//! through a launcher over a space of extents that are no power of two, and the host's values to
//! check them against.

use crate::kernels::tiled::CO;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::prelude::*;
use cubecl::tile::kind::Boundary;
use cubecl::tile::launch::{BoundaryPolicy, Decline, Grid};
use cubecl::tile::{Dimension, Launcher, Partitioning, Space, TileSpec, TileTensorLaunch};
use cubecl::zspace::{Shape, shape};
use cubek_std::Hardware;
use cubek_test_utils::{HostData, HostDataType, HostDataVec, TestInput, Written};

pub const F32: ElemType = ElemType::Float(FloatKind::F32);

/// The output's rows and channels of a test, and the channel extent that no plane's width divides.
#[derive(Debug, Clone, Copy)]
pub struct OutputShape {
    pub row_count: usize,
    pub channel_count: usize,
}

impl OutputShape {
    /// Five rows, and channels past two planes' width and short of a third: the last plane
    /// overhangs the output.
    pub fn overhanging_plane_width(plane_width: usize) -> Self {
        Self {
            row_count: 5,
            channel_count: 2 * plane_width + plane_width / 2 + 1,
        }
    }
}

/// `len` whole numbers repeating every `modulo`, from `-offset`, that every sum a test makes of
/// them stays exact in.
fn values(len: usize, modulo: usize, offset: f32) -> Vec<f32> {
    (0..len).map(|i| (i % modulo) as f32 - offset).collect()
}

/// The values an output held before a launch.
pub fn prefilled_out(cell_count: usize) -> Vec<f32> {
    values(cell_count, 11, 3.0)
}

/// The values of an lhs.
pub fn lhs_of_cell_count(cell_count: usize) -> Vec<f32> {
    values(cell_count, 7, 3.0)
}

/// The values of an rhs.
pub fn rhs_of_cell_count(cell_count: usize) -> Vec<f32> {
    values(cell_count, 5, 2.0)
}

/// The channel's bias.
pub fn bias_of_channel_count(channel_count: usize) -> Vec<f32> {
    values(channel_count, 5, 2.0)
}

/// The planes' width on `client`'s device.
pub fn plane_width(client: &Client) -> usize {
    Hardware::from_client(client).dispatch_plane_size() as usize
}

/// The output of a test on `client`'s device.
pub fn test_shape(client: &Client) -> OutputShape {
    OutputShape::overhanging_plane_width(plane_width(client))
}

/// A tensor of `f32` holding `data`, row-major over `dims`.
pub fn tensor(
    client: &Client,
    dims: &[usize],
    data: Vec<f32>,
) -> cubecl::std::tensor::TensorHandle {
    TestInput::builder(client.clone(), Shape::from(dims.to_vec()))
        .dtype(F32)
        .custom(data)
        .generate_without_host_data()
}

/// `handle` bound over `dimensions`, its accesses past the extents masked.
pub fn bound(
    handle: &cubecl::std::tensor::TensorHandle,
    dimensions: &[Dimension],
    units: usize,
) -> TileTensorLaunch {
    TileTensorLaunch::new(
        handle.clone().binding().into_tensor_arg(),
        F32,
        1,
        TileSpec::direct(dimensions)
            .boundary(BoundaryPolicy::Every(Boundary::Zero))
            .cube_units(units),
    )
}

/// The launcher of `partitioning` over `space`, its planes `plane_width` wide.
///
/// # Errors
///
/// Why the tile DSL cannot place it.
pub fn launcher(
    client: &Client,
    partitioning: Partitioning,
    space: &Space,
    plane_width: u32,
) -> Result<Launcher, Decline> {
    let grid = Grid::Stated {
        cube_count: partitioning.cube_count(),
        cube_dim: partitioning.cube_dim(plane_width),
    };
    Launcher::new(client, partitioning, space, grid)
}

/// The output `out` of a launch, read back as `f32`.
pub fn written(out: cubecl::std::tensor::TensorHandle) -> Vec<Written> {
    vec![Written {
        name: "out",
        tensor: out,
        host: HostDataType::F32,
    }]
}

/// `out` with each channel's bias added, over `[rows, channels]`.
pub fn biased(out: &[f32], shape: OutputShape, bias: &[f32]) -> HostData {
    let OutputShape {
        row_count,
        channel_count,
    } = shape;
    let data = out
        .iter()
        .enumerate()
        .map(|(cell, value)| value + bias[cell % channel_count])
        .collect();
    HostData::row_major(HostDataVec::F32(data), shape![row_count, channel_count])
}

/// The dimension a bias runs along.
pub const CHANNELS: Dimension = CO;
