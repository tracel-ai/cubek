//! Caller-owned scratch and arrival-counter handle ([`Workspace`]).

use cubecl::client::Client;
use cubecl::server::Handle;

use crate::workspace::WorkspaceSpec;

/// Caller-owned device memory backing inter-stage scratch buffers and zeroed `u32` arrival
/// counters.
///
/// # Assumptions
///
/// - No other kernel reads or writes this workspace concurrently while a launch using it executes.
/// - Any arrival counters allocated inside this workspace remain zero-initialized between calls.
///
/// # Guarantees
///
/// - [`Workspace::allocate`] allocates zeroed arrival counters sized to `spec.arrival_counter_count`
///   and a scratch buffer of at least `spec.scratch_bytes`.
#[derive(Debug, Clone)]
pub struct Workspace {
    scratch: Option<Handle>,
    arrivals: Option<Handle>,
    spec: WorkspaceSpec,
}

impl Workspace {
    /// Allocate a workspace on `client` satisfying `spec`.
    pub fn allocate(client: &Client, spec: WorkspaceSpec) -> Self {
        let scratch = (spec.scratch_bytes > 0).then(|| client.empty(spec.scratch_bytes as usize));
        let arrivals = (spec.arrival_counter_count > 0).then(|| {
            let bytes = vec![0u8; (spec.arrival_counter_count as usize) * 4];
            client.create_from_slice(&bytes)
        });
        Self {
            scratch,
            arrivals,
            spec,
        }
    }

    /// An empty workspace holding no device buffers.
    pub const fn empty() -> Self {
        Self {
            scratch: None,
            arrivals: None,
            spec: WorkspaceSpec::EMPTY,
        }
    }

    /// The specification this workspace satisfies.
    pub const fn spec(&self) -> WorkspaceSpec {
        self.spec
    }

    /// Whether this workspace has at least the scratch bytes and arrival counters `needed` asks for.
    pub const fn satisfies(&self, needed: WorkspaceSpec) -> bool {
        self.spec.scratch_bytes >= needed.scratch_bytes
            && self.spec.arrival_counter_count >= needed.arrival_counter_count
    }

    /// Scratch device buffer handle, if allocated.
    pub fn scratch(&self) -> Option<&Handle> {
        self.scratch.as_ref()
    }

    /// Zero-initialized `u32` arrival-counter device buffer handle, if allocated.
    pub fn arrivals(&self) -> Option<&Handle> {
        self.arrivals.as_ref()
    }
}
