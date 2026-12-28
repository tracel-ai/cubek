//! Analytical traffic and compute estimation ([`WalkCount`], [`WalkSharing`], [`WalkStream`])
//! for adjoint dual-contraction walks, row-dot reductions, and copy-casts.

use cubecl::ir::ElemType;
use cubecl::tile::launch::{CopyEngine, MoveFill};
use cubecl::tile::space::ComputeScope;
use cubecl::tile::stage::Pipelining;
use cubecl::tile::{Dimension, Partitioning, Space};
use cubecl::tune::Work;
use cubek_microkernel::dual_contract::{D, DV, G, Q, S};
use cubek_microkernel::dual_contract_grad::DualContractGradOperand;
use cubek_std::microkernel::{CubeStaging, GlobalStream, KernelEstimate};

use super::specs::DualContractGradSpecs;

/// Element kind written by a column-gradient walk (`Stored` or `Summed` in `f32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColGradElement {
    /// Writes directly in the problem's stored element.
    Stored,
    /// Accumulates atomically in `f32` for a follow-up copy-cast.
    Summed,
}

/// One operand stream moved through global memory by each owner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalkStream {
    /// Adjoint operand moved.
    pub operand: DualContractGradOperand,
    /// Element type in which the operand is read or written.
    pub element: ElemType,
    /// Number of movers per owner reading or writing the operand box.
    pub movers: u64,
}

impl WalkStream {
    /// Operand moved once per owner at `element`.
    pub const fn once(operand: DualContractGradOperand, element: ElemType) -> Self {
        Self {
            operand,
            element,
            movers: 1,
        }
    }
}

/// Shared-memory staging profile for a plane- or cube-staged adjoint walk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalkSharing {
    /// Walked operands staged once per step and read by `readers` planes.
    pub walked: Vec<DualContractGradOperand>,
    /// Number of planes reading each staged step.
    pub readers: u64,
    /// Owned operands staged once and re-read on every step.
    pub owned: [DualContractGradOperand; 2],
    /// Bytes moved through per-plane windows each stage.
    pub window_bytes: u64,
    /// Atomic adds issued per stage when planes meet in shared memory.
    pub drain_atomics: u64,
}

impl WalkSharing {
    /// Staging profile for a row-owned (`RowGrad`) walk.
    pub fn row_walk(readers: usize, window_bytes: usize) -> Self {
        Self {
            walked: vec![DualContractGradOperand::Rhs0, DualContractGradOperand::Rhs1],
            readers: readers as u64,
            owned: [
                DualContractGradOperand::Lhs,
                DualContractGradOperand::OutGrad,
            ],
            window_bytes: window_bytes as u64,
            drain_atomics: 0,
        }
    }

    /// Staging profile for a column-owned (`ColGrad` / `JointGrad`) walk.
    pub fn col_walk(readers: usize, window_bytes: usize) -> Self {
        Self {
            walked: vec![
                DualContractGradOperand::Lhs,
                DualContractGradOperand::OutGrad,
            ],
            readers: readers as u64,
            owned: [DualContractGradOperand::Rhs0, DualContractGradOperand::Rhs1],
            window_bytes: window_bytes as u64,
            drain_atomics: 0,
        }
    }
}

/// Per-owner global traffic, shared-memory sharing, and arithmetic count for an adjoint launch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalkCount {
    /// Box covered by one owner.
    pub owner: Space,
    /// Total number of owners launched.
    pub owners: u64,
    /// Walked `(dimension, step_extent)` pairs.
    pub steps: Vec<(Dimension, usize)>,
    /// Ring pipelining depth.
    pub pipelining: Pipelining,
    /// Arithmetic operations performed per owner.
    pub operations: u64,
    /// Global read streams per owner.
    pub reads: Vec<WalkStream>,
    /// Global write streams per owner.
    pub writes: Vec<WalkStream>,
    /// Shared-memory staging profile when staged.
    pub sharing: Option<WalkSharing>,
}

impl WalkCount {
    /// Returns the owner box and total owner count for `scope` under `partitioning`.
    pub fn owners(partitioning: &Partitioning, scope: ComputeScope) -> (Space, u64) {
        let owner = partitioning.box_of(scope);
        let space = partitioning.space();
        let owners = space
            .dimensions()
            .map(|dimension| {
                space
                    .extent(dimension)
                    .div_ceil(owner.extent(dimension).max(1))
            })
            .product::<usize>();
        (owner, owners as u64)
    }

    /// Builds a row-owned (`RowGrad`) walk count stepping `S` by `seq_kv`.
    pub fn row_walk(
        specs: &DualContractGradSpecs,
        partitioning: &Partitioning,
        scope: ComputeScope,
        seq_kv: usize,
    ) -> Self {
        use DualContractGradOperand as Op;
        let (owner, owners) = Self::owners(partitioning, scope);
        let elements = specs.elements();
        let once = |op| WalkStream::once(op, elements.get(op));
        Self {
            operations: products(&owner, &[D, DV, D]),
            owner,
            owners,
            steps: vec![(S, seq_kv)],
            pipelining: Pipelining::SINGLE,
            reads: [
                Op::Lhs,
                Op::Rhs0,
                Op::Rhs1,
                Op::Out,
                Op::OutGrad,
                Op::Logsumexp,
            ]
            .map(once)
            .into(),
            writes: vec![once(Op::LhsGrad), once(Op::RowDot)],
            sharing: None,
        }
    }

    /// Builds a column-owned (`ColGrad`) walk count stepping `Q` by `seq_q` and `G` by `1`.
    pub fn col_walk(
        specs: &DualContractGradSpecs,
        partitioning: &Partitioning,
        scope: ComputeScope,
        seq_q: usize,
        written: ColGradElement,
    ) -> Self {
        use DualContractGradOperand as Op;
        let (owner, owners) = Self::owners(partitioning, scope);
        let elements = specs.elements();
        let once = |op| WalkStream::once(op, elements.get(op));
        let grad_elem = match written {
            ColGradElement::Stored => specs.element,
            ColGradElement::Summed => DualContractGradSpecs::SUM,
        };
        Self {
            operations: products(&owner, &[D, DV, DV, D]),
            owner,
            owners,
            steps: vec![(Q, seq_q), (G, 1)],
            pipelining: Pipelining::SINGLE,
            reads: [
                Op::Lhs,
                Op::Rhs0,
                Op::Rhs1,
                Op::OutGrad,
                Op::Logsumexp,
                Op::RowDot,
            ]
            .map(once)
            .into(),
            writes: [Op::Rhs0Grad, Op::Rhs1Grad]
                .map(|op| WalkStream::once(op, grad_elem))
                .into(),
            sharing: None,
        }
    }

    /// Extends a column-owned walk count with atomic `f32` `LhsGrad` accumulation (`JointGrad`).
    pub fn adding_row_gradient(self) -> Self {
        let operations = self.operations + products(&self.owner, &[D]);
        let writes = self
            .writes
            .into_iter()
            .chain([WalkStream::once(
                DualContractGradOperand::LhsGrad,
                DualContractGradSpecs::SUM,
            )])
            .collect();
        Self {
            operations,
            writes,
            ..self
        }
    }

    /// Attaches shared-memory staging and pipelining depth to this walk count.
    pub fn staged(self, pipelining: &Pipelining, sharing: WalkSharing) -> Self {
        Self {
            pipelining: *pipelining,
            sharing: Some(sharing),
            ..self
        }
    }

    /// Populates `estimate.demand` and `estimate.staging` from this walk count.
    pub fn populate(&self, specs: &DualContractGradSpecs, estimate: &mut KernelEstimate) {
        let cubes = estimate.cubes.unwrap_or(self.owners).max(1);
        let share = |per_owner: u64| (per_owner * self.owners).div_ceil(cubes);
        let walked = |dimension| self.steps.iter().find(|&&(w, _)| w == dimension);
        let stream = |stream: &WalkStream| {
            let size = stream.element.size();
            let innermost = stream.operand.innermost();
            let run = match walked(innermost) {
                Some(&(_, step)) => step,
                None => self.owner.extent(innermost),
            };
            GlobalStream::new(
                share(stream.movers * box_elements(&self.owner, stream.operand) * size as u64),
                run * size,
            )
        };
        let reads: Vec<GlobalStream> = self.reads.iter().map(stream).collect();
        let stages = self.stages();
        let (shared_reads, shared_writes, drain_atomics) = match &self.sharing {
            Some(sharing) => {
                let staged = |operands: &[DualContractGradOperand]| -> u64 {
                    self.reads
                        .iter()
                        .zip(&reads)
                        .filter(|(read, _)| operands.contains(&read.operand))
                        .map(|(_, s)| s.bytes)
                        .sum()
                };
                let (walked_bytes, owned_bytes) = (staged(&sharing.walked), staged(&sharing.owned));
                let windows = share(stages * sharing.window_bytes);
                (
                    sharing.readers * walked_bytes + stages * owned_bytes + windows,
                    walked_bytes + owned_bytes + windows,
                    share(stages * sharing.drain_atomics),
                )
            }
            None => (0, 0, 0),
        };
        let touched = |streams: &[WalkStream]| -> usize {
            streams
                .iter()
                .map(|s| specs.bytes_of(s.operand, s.element))
                .sum()
        };
        estimate.demand = Some(Work {
            compute_ops: (self.operations * self.owners) as usize,
            bytes: touched(&self.reads) + touched(&self.writes),
        });
        estimate.staging = Some(CubeStaging {
            operations: share(self.operations) as f64,
            writes: self.writes.iter().map(stream).collect(),
            reads,
            stages,
            slot_count: self.pipelining.stage_count() as u32,
            drain_atomics,
            pipelining: self.pipelining,
            engine: CopyEngine::Units,
            fill: MoveFill::AsStored,
            shared_reads,
            shared_writes,
        });
    }

    fn stages(&self) -> u64 {
        self.steps
            .iter()
            .map(|&(dimension, step)| self.owner.extent(dimension).div_ceil(step.max(1)) as u64)
            .product()
    }
}

fn box_elements(owner: &Space, operand: DualContractGradOperand) -> u64 {
    operand
        .dimensions()
        .iter()
        .map(|&dimension| owner.extent(dimension) as u64)
        .product()
}

fn products(owner: &Space, contracted: &[Dimension]) -> u64 {
    let pairs = (owner.extent(Q) * owner.extent(G) * owner.extent(S)) as u64;
    let depth: u64 = contracted
        .iter()
        .map(|&dimension| owner.extent(dimension) as u64)
        .sum();
    2 * pairs * depth
}
