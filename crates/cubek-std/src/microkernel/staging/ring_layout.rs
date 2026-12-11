use cubecl::tile::stage::{Pipelining, RingFill, RingRoom, RingShape};

/// How the tile lays out one ring of stages ([`RingRoom::layout`]): its shape, and the bytes a
/// slot holds. What a kernel selection sizes the launch's shared memory by before the kernel
/// expands, in the room it states to the kernel where the kernel takes one, so the tile lays the
/// ring out alike.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RingLayout {
    pub shape: RingShape,
    /// Bytes one slot holds.
    pub stage_bytes: usize,
}

impl RingLayout {
    /// The ring of `pipelining` stages in flight laid out in `room`, its stages filled as `fill`
    /// says, as the tile lays it out ([`RingRoom::layout`]).
    pub fn new(room: RingRoom, pipelining: Pipelining, fill: RingFill) -> Self {
        RingLayout {
            shape: room.layout(pipelining, fill),
            stage_bytes: room.stage_bytes,
        }
    }

    /// Bytes of shared memory the ring's slots hold.
    pub fn bytes(&self) -> usize {
        self.shape.slot_count * self.stage_bytes
    }

    /// Times a walk through the ring expands the body it runs on each stage, so the copies of
    /// whatever shared memory that body declares: once for one stage in flight; otherwise once a
    /// stage of a lap in the laps that load ahead and once a stage of a lap in the last, a lap
    /// running until every slot and register buffer comes round whole.
    pub fn body_count(&self) -> usize {
        let shape = &self.shape;
        let buffers = shape.register_buffer_count().max(1);
        let lap = shape.slot_count / gcd(shape.slot_count, buffers) * buffers;
        match shape.in_flight {
            1 => 1,
            _ => 2 * lap,
        }
    }
}

/// The greatest common divisor of two counts, at least one of them not zero.
fn gcd(a: usize, b: usize) -> usize {
    match b {
        0 => a,
        _ => gcd(b, a % b),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROOM: RingRoom = RingRoom {
        stage_bytes: 16 * 1024,
        budget_bytes: 64 * 1024,
    };

    const PIPELININGS: [Pipelining; 4] = [
        Pipelining::SINGLE,
        Pipelining::DOUBLE,
        Pipelining::TRIPLE,
        Pipelining::QUAD,
    ];

    /// A ring whose waiting stages wait in slots holds a slot's bytes a stage in flight.
    #[test]
    fn stages_waiting_in_slots_take_a_slot_each() {
        for pipelining in PIPELININGS {
            let layout = RingLayout::new(ROOM, pipelining, RingFill::Unheld);
            assert_eq!(layout.bytes(), pipelining.stage_count() * ROOM.stage_bytes);
        }
    }

    /// The bodies a walk expands: one for one stage in flight; twice a lap past it, a lap of
    /// `n` slots, or of the least count both the slots and the `n - 1` register buffers divide.
    #[test]
    fn a_walk_expands_its_body_twice_a_lap() {
        let held = PIPELININGS
            .map(|pipelining| RingLayout::new(ROOM, pipelining, RingFill::Copied).body_count());
        assert_eq!(held, [1, 4, 4, 12]);
        let in_slots = PIPELININGS
            .map(|pipelining| RingLayout::new(ROOM, pipelining, RingFill::Unheld).body_count());
        assert_eq!(in_slots, [1, 4, 6, 8]);
        let one_slot = RingRoom {
            budget_bytes: 24 * 1024,
            ..ROOM
        };
        let cramped = RingLayout::new(one_slot, Pipelining::DOUBLE, RingFill::Copied);
        assert_eq!(cramped.body_count(), 2);
    }
}
