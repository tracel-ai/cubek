//! Host operand and [`OwnerContract`](cubecl::tile::launch::OwnerContract) validation for
//! [`ReduceDestination`](super::ReduceDestination): [`ReduceDestinationOperand`].

use crate::reduce::{ReduceCarrier, ReduceOperation};
use cubecl::prelude::{TensorArg, TensorBinding};
use cubecl::tile::launch::{Decline, TileLaunchSpec};
use cubecl::tile::space::ComputeScope;
use cubecl::tile::{Dimension, TileSpec};

/// Validated host operand preparing a [`ReduceDestination`](super::ReduceDestination) launch.
pub struct ReduceDestinationOperand {
    pub(super) out: TensorArg,
    pub(super) out_strides: Vec<u32>,
    pub(super) template_shape: Vec<u32>,
    pub(super) template_strides: Vec<u32>,
    pub(super) template_spec: TileSpec,
    pub(super) reduce_dim: Dimension,
    pub(super) scope: ComputeScope,
    pub(super) operation: ReduceOperation,
}

impl ReduceDestinationOperand {
    /// Validate `spec`'s [`OwnerContract`](cubecl::tile::launch::OwnerContract) and bind `out` as
    /// the reduced output buffer for reducing along `reduce_dim` under `operation`.
    ///
    /// # Assumptions
    ///
    /// - The upstream launcher genuinely upholds the
    ///   [`OwnerContract`](cubecl::tile::launch::OwnerContract) reported by `spec`.
    /// - `out` resides on the launch device.
    ///
    /// # Guarantees
    ///
    /// - Returns `Err(Decline::Unserved)` naming the coverage, scope, operation, or shape mismatch
    ///   whenever `spec` or `out` cannot be served safely within the owner's `open..close`.
    ///
    /// # Errors
    ///
    /// - [`Decline::Unserved`] if `spec.output` is absent, `spec.owner_contract` omits
    ///   `reduce_dim` or uses an unsupported scope, `operation` writes more than one scalar per
    ///   row or carries indices, `reduce_dim` is not a direct or flattened output axis, or `out`'s
    ///   shape does not match the upstream output geometry reduced along `reduce_dim`.
    pub fn bind(
        spec: &TileLaunchSpec,
        reduce_dim: Dimension,
        operation: ReduceOperation,
        out: TensorBinding,
    ) -> Result<Self, Decline> {
        let Some(out_port) = spec.output.as_ref() else {
            return Err(Decline::Unserved {
                why: "reduce destination requires an upstream launcher with an unbound output port",
            });
        };
        if !spec.owner_contract.covers(reduce_dim) {
            return Err(Decline::Unserved {
                why: "upstream owner contract does not cover the target reduction axis",
            });
        }
        match spec.owner_contract.scope {
            ComputeScope::Unit | ComputeScope::Plane | ComputeScope::Cube => {}
            ComputeScope::PlaneGroup { .. } => {
                return Err(Decline::Unserved {
                    why: "reduce destination does not support plane-group owner scope",
                });
            }
        }
        if operation.carrier() != ReduceCarrier::Values || operation.written_per_row() != 1 {
            return Err(Decline::Unserved {
                why: "reduce destination currently serves single-value-per-row reductions without indices",
            });
        }
        let template_spec = out_port.unbound.spec.clone();
        let Some(phys_dims) = template_spec.projection().physical_dimensions() else {
            return Err(Decline::Unserved {
                why: "reduce destination requires a direct or flattened upstream output projection",
            });
        };
        if !phys_dims.contains(&reduce_dim) {
            return Err(Decline::Unserved {
                why: "target reduction dimension is not present in the upstream output projection",
            });
        }
        let geometry = &out_port.unbound.geometry;
        if geometry.rank() != phys_dims.len() || out.shape.len() != geometry.rank() {
            return Err(Decline::Unserved {
                why: "reduce destination output rank does not match upstream output rank",
            });
        }
        let mut reduced_extent = 1usize;
        for (axis, &extent) in geometry.shape().iter().enumerate() {
            let expected = if phys_dims[axis] == reduce_dim {
                reduced_extent = reduced_extent.saturating_mul(extent);
                1
            } else {
                extent
            };
            if out.shape[axis] != expected {
                return Err(Decline::Unserved {
                    why: "reduce destination output shape does not match upstream geometry reduced along target axis",
                });
            }
        }
        if reduced_extent == 0 {
            return Err(Decline::Unserved {
                why: "reduce destination cannot reduce an empty dimension",
            });
        }
        Ok(Self {
            out_strides: out.strides.iter().map(|&s| s as u32).collect(),
            out: out.into_tensor_arg(),
            template_shape: geometry.shape().iter().map(|&e| e as u32).collect(),
            template_strides: geometry.strides().iter().map(|&s| s as u32).collect(),
            template_spec,
            reduce_dim,
            scope: spec.owner_contract.scope,
            operation,
        })
    }
}
