//! Workspace sizing and allocation helpers for [`MatmulWorkspace`].
//!
//! Placed at the `kernels` root layer (above `dense::routines`) so workspace sizing can query
//! [`HypercubeLastArrivalMatmulRoutine::max_workspace_bytes`] without creating a dependency cycle
//! between `dense` core and `dense::routines`.

use crate::kernels::{
    HypercubeLastArrivalMatmulRoutine, MatmulKey, MatmulRoutineProblem, MatmulWorkspace,
    MatmulWorkspaceBytes,
};
use cubecl::client::Client;
use cubek_std::Hardware;

impl MatmulWorkspace {
    /// Bounds the scratch buffer byte sizes required across every
    /// [`HypercubeLastArrivalMatmulRoutine`] setting that admits `key` on `hw`, or `None` if no
    /// last-arrival setting serves `key` on `hw`.
    pub fn bytes_for(hw: &Hardware, key: &MatmulKey) -> Option<MatmulWorkspaceBytes> {
        let problem = key.to_problem(hw)?;
        Self::bytes_for_problem(hw, &problem)
    }

    /// Bounds the scratch buffer byte sizes required across every
    /// [`HypercubeLastArrivalMatmulRoutine`] setting that admits `problem` on `hw`, or `None` if
    /// no last-arrival setting serves `problem` on `hw`.
    pub fn bytes_for_problem(
        hw: &Hardware,
        problem: &MatmulRoutineProblem,
    ) -> Option<MatmulWorkspaceBytes> {
        HypercubeLastArrivalMatmulRoutine::max_workspace_bytes(hw, problem)
    }

    /// Allocates a [`MatmulWorkspace`] on `client` holding at least `bytes`, with `arrivals`
    /// initialized to zero.
    pub fn allocate(client: &Client, bytes: MatmulWorkspaceBytes) -> Self {
        let partials_len = usize::try_from(bytes.partials_bytes.max(4))
            .expect("workspace partials bytes fit in usize");
        let arrivals_len = usize::try_from(bytes.arrivals_bytes.max(4))
            .expect("workspace arrivals bytes fit in usize");
        let partials = client.empty(partials_len);
        let zeros = vec![0u8; arrivals_len];
        let arrivals = client.create_from_slice(&zeros);
        Self { partials, arrivals }
    }
}
