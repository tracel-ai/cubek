use super::{ConvSpanStatement, ConvSpanTensors};
use crate::kernels::tiled::PlaneWindowSpanConvSettings;
use crate::kernels::tiled::routines::ConvSpanLauncher;
use cubecl::client::Client;
use cubecl::tile::launch::Decline;
use cubek_std::Hardware;

/// How a [`CausalSpanConv`] runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CausalSpanConvStrategy {
    /// A cube for every block of a span's rows, at the setting named or at the first that serves.
    PlaneSpan(Option<PlaneWindowSpanConvSettings>),
}

/// A causal convolution of one filter a channel over several sequences packed into one input, each
/// reading the past of its stream from a ring and leaving its own newest rows there.
///
/// # Assumptions
///
/// - The tensors live on the client they are executed on.
/// - The table holds `u32`s, its slots distinct across sequences, its spans not overlapping and
///   each `first + rows` within the input's rows.
/// - Every slot of the table is below the ring's slot count; a slot past it reads its past as zero
///   and its ring is not advanced.
/// - The ring is at the input's element.
/// - No two cells of the ring share a buffer element.
///
/// # Guarantees
///
/// - Each output row of a span holds the convolution of the span's rows up to it, the positions
///   before the span read from the sequence's ring, those older than `held` as zero. Output rows in
///   no span are left as they were.
/// - The ring of a sequence's slot then holds its span's last `min(rows, columns)` input rows, row
///   `r` of the span at column `(held + r) mod columns`. The caller advances `held`.
#[derive(Debug, Clone, Copy)]
pub struct CausalSpanConv {
    strategy: CausalSpanConvStrategy,
}

impl CausalSpanConv {
    pub fn new(strategy: CausalSpanConvStrategy) -> Self {
        Self { strategy }
    }

    /// Whether the span convolution `statement` states runs on `hw`, decided without a buffer,
    /// nothing launched.
    ///
    /// # Guarantees
    ///
    /// The answer agrees with every decline [`execute`](Self::execute) makes while preparing dense
    /// tensors of `statement` on a device of `hw`. A device can still refuse an admitted launch as
    /// it binds the tensors.
    ///
    /// # Errors
    ///
    /// Why the statement is no span convolution, or why the device cannot run it.
    pub fn admit(&self, hw: &Hardware, statement: &ConvSpanStatement) -> Result<(), Decline> {
        match self.strategy {
            CausalSpanConvStrategy::PlaneSpan(settings) => {
                ConvSpanLauncher::new(settings).admit(hw, statement)
            }
        }
    }

    /// `tensors` convolved on `client`'s device. Nothing is launched where no row is written.
    ///
    /// # Errors
    ///
    /// Why the tensors state no span convolution, or why the device cannot run it.
    pub fn execute(&self, client: &Client, tensors: ConvSpanTensors) -> Result<(), Decline> {
        let hw = Hardware::from_client(client);
        match self.strategy {
            CausalSpanConvStrategy::PlaneSpan(settings) => {
                ConvSpanLauncher::new(settings).launch(&hw, client, tensors)
            }
        }
    }
}
