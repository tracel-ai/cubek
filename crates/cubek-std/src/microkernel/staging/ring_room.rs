use cubecl::tile::stage::{Pipelining, RingShape};

/// The shared memory a walk's ring of stages is laid out in, as the tile lays it out
/// ([`Stages::ring`](cubecl::tile::Stages::ring)): what a kernel selection sizes the launch's
/// shared memory by before the kernel expands.
///
/// The tile holds the stages waiting behind the one contracted in the units' registers where the
/// units fill every stage of more than one in flight and hold each fill in registers, behind two
/// slots where two fit the device's shared memory, else one; elsewhere every stage in flight takes
/// a slot of its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RingRoom {
    /// Bytes one slot holds: one stage of every operand the walk stages.
    pub stage_bytes: usize,
    /// The shared memory a cube of the device holds (`max_shared_memory_size`), which the tile
    /// judges a second slot by.
    pub device_bytes: usize,
}

/// How the tile lays out one ring ([`RingRoom::layout`]): its shape, and the bytes a slot holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RingLayout {
    pub shape: RingShape,
    /// Bytes one slot holds.
    pub stage_bytes: usize,
}

impl RingRoom {
    /// The ring of `pipelining` stages in flight in this room, its waiting stages held in the
    /// units' registers where `held_in_registers` says the tile holds them there.
    ///
    /// # Guarantees
    ///
    /// - One slot at one stage in flight.
    /// - Held in registers past one stage in flight: two slots where two fit
    ///   [`device_bytes`](Self::device_bytes), else one.
    /// - Otherwise a slot for every stage in flight.
    pub fn layout(&self, pipelining: Pipelining, held_in_registers: bool) -> RingLayout {
        let in_flight = pipelining.stage_count();
        let held = in_flight > 1 && held_in_registers;
        let slot_count = match (held, 2 * self.stage_bytes <= self.device_bytes) {
            (true, true) => 2,
            (true, false) => 1,
            (false, _) => in_flight,
        };
        RingLayout {
            shape: RingShape {
                in_flight,
                slot_count,
                held,
            },
            stage_bytes: self.stage_bytes,
        }
    }
}

impl RingLayout {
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
        device_bytes: 64 * 1024,
    };

    const PIPELININGS: [Pipelining; 4] = [
        Pipelining::SINGLE,
        Pipelining::DOUBLE,
        Pipelining::TRIPLE,
        Pipelining::QUAD,
    ];

    /// A ring whose waiting stages wait in slots takes one a stage in flight.
    #[test]
    fn stages_waiting_in_slots_take_a_slot_each() {
        for pipelining in PIPELININGS {
            let layout = ROOM.layout(pipelining, false);
            assert_eq!(layout.shape.slot_count, pipelining.stage_count());
            assert_eq!(layout.bytes(), pipelining.stage_count() * ROOM.stage_bytes);
        }
    }

    /// Held in registers, the stages take two slots where two fit, one where they do not, and one
    /// at one stage in flight, which holds nothing in registers.
    #[test]
    fn stages_held_in_registers_take_two_slots_where_two_fit() {
        let slots = PIPELININGS.map(|pipelining| ROOM.layout(pipelining, true).shape.slot_count);
        assert_eq!(slots, [1, 2, 2, 2]);
        let cramped = RingRoom {
            device_bytes: 24 * 1024,
            ..ROOM
        };
        assert_eq!(cramped.layout(Pipelining::TRIPLE, true).shape.slot_count, 1);
        assert!(!ROOM.layout(Pipelining::SINGLE, true).shape.held);
    }

    /// The bodies a walk expands: one for one stage in flight; twice a lap past it, a lap of
    /// `n` slots, or of the least count both the slots and the `n - 1` register buffers divide.
    #[test]
    fn a_walk_expands_its_body_twice_a_lap() {
        let held = PIPELININGS.map(|pipelining| ROOM.layout(pipelining, true).body_count());
        assert_eq!(held, [1, 4, 4, 12]);
        let in_slots = PIPELININGS.map(|pipelining| ROOM.layout(pipelining, false).body_count());
        assert_eq!(in_slots, [1, 4, 6, 8]);
        let one_slot = RingRoom {
            device_bytes: 24 * 1024,
            ..ROOM
        };
        assert_eq!(one_slot.layout(Pipelining::DOUBLE, true).body_count(), 2);
    }
}
