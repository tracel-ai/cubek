//! Host operand and [`OwnerContract`](cubecl::tile::launch::OwnerContract) validation for
//! [`EncodedRowDestination`](super::EncodedRowDestination): [`EncodedRowDestinationOperand`].

use cubecl::tile::launch::{Decline, TileLaunchSpec};
use cubecl::tile::space::ComputeScope;
use cubecl::tile::{Dimension, TileSpec, TileTensorLaunch};

/// Validated host operand preparing an [`EncodedRowDestination`](super::EncodedRowDestination)
/// launch.
pub struct EncodedRowDestinationOperand {
    pub(super) out: TileTensorLaunch,
    pub(super) template_shape: Vec<u32>,
    pub(super) template_strides: Vec<u32>,
    pub(super) template_spec: TileSpec,
}

impl EncodedRowDestinationOperand {
    /// Validate `spec`'s [`OwnerContract`](cubecl::tile::launch::OwnerContract) and bind `out` as
    /// the packed block-scaled output tensor encoded along `block_dim`.
    ///
    /// # Assumptions
    ///
    /// - The upstream launcher genuinely upholds the
    ///   [`OwnerContract`](cubecl::tile::launch::OwnerContract) reported by `spec`.
    /// - `out` was bound as a packed block-scaled output tile tensor on the launch device.
    ///
    /// # Guarantees
    ///
    /// - Returns `Err(Decline::Unserved)` naming the coverage, uniformity, or scope mismatch
    ///   whenever `spec` cannot be encoded safely inside a cube owner's `open..close`.
    ///
    /// # Errors
    ///
    /// - [`Decline::Unserved`] if `spec.output` is absent, `spec.owner_contract.scope` is not
    ///   [`ComputeScope::Cube`], `spec.owner_contract.uniform_consume` is `false`, or
    ///   `spec.owner_contract` does not cover `block_dim`.
    pub fn bind(
        spec: &TileLaunchSpec,
        block_dim: Dimension,
        out: TileTensorLaunch,
    ) -> Result<Self, Decline> {
        let Some(out_port) = spec.output.as_ref() else {
            return Err(Decline::Unserved {
                why: "encoded row destination requires an upstream launcher with an unbound output port",
            });
        };
        if spec.owner_contract.scope != ComputeScope::Cube {
            return Err(Decline::Unserved {
                why: "encoded row destination requires cube-scoped cooperative ownership",
            });
        }
        if !spec.owner_contract.uniform_consume {
            return Err(Decline::Unserved {
                why: "encoded row destination requires uniform consume across the cube",
            });
        }
        if !spec.owner_contract.covers(block_dim) {
            return Err(Decline::Unserved {
                why: "upstream owner contract does not cover the block-quantization axis",
            });
        }
        let geometry = &out_port.unbound.geometry;
        Ok(Self {
            out,
            template_shape: geometry.shape().iter().map(|&e| e as u32).collect(),
            template_strides: geometry.strides().iter().map(|&s| s as u32).collect(),
            template_spec: out_port.unbound.spec.clone(),
        })
    }
}
