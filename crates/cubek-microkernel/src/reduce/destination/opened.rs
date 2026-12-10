//! Opened state of [`ReduceDestination`](super::ReduceDestination): [`OpenedReduceDestination`].

use core::marker::PhantomData;

use crate::reduce::{Accumulable, ReduceCarrierFamily, ReduceOperation, read_mapped};
use cubecl::tile::launch::{OpenedDestination, OpenedDestinationExpand};
use cubecl::tile::space::ComputeScope;
use cubecl::tile::{Carrier, Dimension, Region, Tile, TileSpec};
use cubecl::{self as cubecl, cube, prelude::*};

/// Opened state reducing each finished upstream tile along `reduce_dim` strictly within `scope`
/// and storing the reduced cells to `out`.
#[derive(CubeType)]
pub struct OpenedReduceDestination<F: ReduceCarrierFamily, E: Numeric> {
    pub(super) template: Tile,
    pub(super) out: OwnedTensor<E>,
    pub(super) out_strides: Sequence<u32>,
    pub(super) template_shape: Sequence<u32>,
    #[cube(comptime)]
    pub(super) template_spec: TileSpec,
    #[cube(comptime)]
    pub(super) reduce_dim: Dimension,
    #[cube(comptime)]
    pub(super) owner_scope: ComputeScope,
    #[cube(comptime)]
    pub(super) operation: ReduceOperation,
    #[cube(comptime)]
    pub(super) _family: PhantomData<F>,
}

#[cube]
impl<F: ReduceCarrierFamily, E: Numeric> OpenedReduceDestination<F, E> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        template: Tile,
        out: OwnedTensor<E>,
        out_strides: Sequence<u32>,
        template_shape: Sequence<u32>,
        #[comptime] template_spec: TileSpec,
        #[comptime] reduce_dim: Dimension,
        #[comptime] owner_scope: ComputeScope,
        #[comptime] operation: ReduceOperation,
    ) -> Self {
        OpenedReduceDestination::<F, E> {
            template,
            out,
            out_strides,
            template_shape,
            template_spec,
            reduce_dim,
            owner_scope,
            operation,
            _family: comptime!(PhantomData),
        }
    }
}

#[cube]
impl<F: ReduceCarrierFamily, E: Numeric> OpenedDestination for OpenedReduceDestination<F, E> {
    #[allow(
        clippy::needless_range_loop,
        reason = "comptime unrolled index loops over Vec metadata inside #[cube]"
    )]
    fn consume(&mut self, at: &Region, sum: &Tile) {
        let stage = match comptime!(self.owner_scope) {
            ComputeScope::Unit => {
                let is_mem = sum.is_memory();
                if comptime!(is_mem) {
                    sum.clone()
                } else {
                    let local = self.template.at(at).local_box();
                    sum.drained_into(&local);
                    local
                }
            }
            ComputeScope::Plane => {
                let smem = self.template.at(at).smem_box();
                sum.drained_into(&smem);
                sync_plane();
                smem
            }
            ComputeScope::Cube | ComputeScope::PlaneGroup { .. } => {
                let smem = self.template.at(at).smem_box();
                sum.drained_into(&smem);
                sync_cube();
                smem
            }
        };

        let box_space = comptime!(stage.space());
        let box_dims = comptime!(box_space.dimensions().collect::<Vec<Dimension>>());
        let box_extents = comptime!(
            box_dims
                .iter()
                .map(|&d| box_space.extent(d))
                .collect::<Vec<usize>>()
        );
        let box_strides = comptime!({
            let mut strides = vec![1usize; box_extents.len()];
            let mut stride = 1usize;
            for i in (0..box_extents.len()).rev() {
                strides[i] = stride;
                stride *= box_extents[i];
            }
            strides
        });
        let box_reduce_pos = comptime!(
            box_dims
                .iter()
                .position(|&d| d == self.reduce_dim)
                .expect("reduce_dim should lie in the owner box")
        );
        let reduce_box_extent = comptime!(box_extents[box_reduce_pos]);
        let reduce_box_stride = comptime!(box_strides[box_reduce_pos]);

        let non_reduced_positions = comptime!(
            (0..box_dims.len())
                .filter(|&p| p != box_reduce_pos)
                .collect::<Vec<usize>>()
        );
        let non_reduced_strides = comptime!({
            let mut strides = vec![1usize; non_reduced_positions.len()];
            let mut stride = 1usize;
            for i in (0..non_reduced_positions.len()).rev() {
                strides[i] = stride;
                stride *= box_extents[non_reduced_positions[i]];
            }
            strides
        });
        let slice_count = comptime!(
            non_reduced_positions
                .iter()
                .map(|&p| box_extents[p])
                .product::<usize>()
        );
        let proj_dims = comptime!(self.template_spec.projection().dimensions().to_vec());
        let phys_dims = comptime!(
            self.template_spec
                .projection()
                .physical_dimensions()
                .expect("reduce destination requires a direct or flattened projection")
        );
        let reduce_phys_axes = comptime!(
            (0..phys_dims.len())
                .filter(|&pa| phys_dims[pa] == self.reduce_dim)
                .collect::<Vec<usize>>()
        );

        let (start, step) = match comptime!(self.owner_scope) {
            ComputeScope::Unit => (0usize.runtime(), 1usize.runtime()),
            ComputeScope::Plane => (UNIT_POS_PLANE as usize, PLANE_DIM as usize),
            ComputeScope::Cube | ComputeScope::PlaneGroup { .. } => {
                (UNIT_POS as usize, CUBE_DIM as usize)
            }
        };

        let stage_view = stage.flat::<E, Const<1>>();
        let mut reduced_extent = 1usize.runtime();
        #[unroll]
        for i in 0..comptime!(reduce_phys_axes.len()) {
            let pa = comptime!(reduce_phys_axes[i]);
            reduced_extent *= *self.template_shape.index(pa) as usize;
        }
        let r_origin = at.origin(comptime!(self.reduce_dim));

        let mut slice_idx = start;
        while slice_idx < comptime!(slice_count) {
            let mut slice_base = 0usize;
            #[unroll]
            for i in 0..comptime!(non_reduced_positions.len()) {
                let p = comptime!(non_reduced_positions[i]);
                let coord =
                    (slice_idx / comptime!(non_reduced_strides[i])) % comptime!(box_extents[p]);
                slice_base += coord * comptime!(box_strides[p]);
            }

            let mut in_bounds = true;
            let mut out_offset = 0usize;
            #[unroll]
            for d in 0..comptime!(proj_dims.len()) {
                let dim = comptime!(proj_dims[d]);
                if comptime!(dim != self.reduce_dim) {
                    let local_coord = match comptime!(
                        non_reduced_positions
                            .iter()
                            .position(|&p| box_dims[p] == dim)
                    ) {
                        Some(nr_idx) => {
                            let p = comptime!(non_reduced_positions[nr_idx]);
                            (slice_idx / comptime!(non_reduced_strides[nr_idx]))
                                % comptime!(box_extents[p])
                        }
                        None => 0usize,
                    };
                    let global_coord = at.origin(dim) + local_coord;
                    let pieces = comptime!(
                        (0..phys_dims.len())
                            .filter(|&pa| phys_dims[pa] == dim)
                            .collect::<Vec<usize>>()
                    );
                    let mut rem = global_coord;
                    #[unroll]
                    for k in 0..comptime!(pieces.len()) {
                        let rev_idx = comptime!(pieces.len() - 1 - k);
                        let pa = comptime!(pieces[rev_idx]);
                        let ext = *self.template_shape.index(pa) as usize;
                        if comptime!(rev_idx == 0) {
                            in_bounds = in_bounds && rem < ext;
                            out_offset += rem * (*self.out_strides.index(pa) as usize);
                        } else {
                            let digit = rem % ext;
                            rem /= ext;
                            out_offset += digit * (*self.out_strides.index(pa) as usize);
                        }
                    }
                }
            }

            if in_bounds && r_origin < reduced_extent {
                let mut acc = F::Carrier::<E, Const<1>, Const<1>>::identity(comptime!(
                    self.operation.monoid()
                ));
                for r in 0..comptime!(reduce_box_extent) {
                    if r_origin + r < reduced_extent {
                        let raw = stage_view.read(slice_base + r * comptime!(reduce_box_stride));
                        let mapped =
                            read_mapped::<E, Const<1>>(raw, comptime!(self.operation.read_map()));
                        F::Carrier::<E, Const<1>, Const<1>>::accumulate(
                            &mut acc,
                            mapped,
                            r,
                            1usize,
                            comptime!(self.operation.monoid()),
                        );
                    }
                }
                let mut value =
                    F::Carrier::<E, Const<1>, Const<1>>::value_line(&acc, 0usize).extract(0usize);
                if comptime!(self.operation == ReduceOperation::Mean) {
                    value /= E::cast_from(reduced_extent);
                }
                self.out[out_offset] = value;
            }

            slice_idx += step;
        }

        match comptime!(self.owner_scope) {
            ComputeScope::Unit => {}
            ComputeScope::Plane => sync_plane(),
            ComputeScope::Cube | ComputeScope::PlaneGroup { .. } => sync_cube(),
        }
    }

    fn close(&mut self) {}
}
