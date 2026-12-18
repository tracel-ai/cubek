//! Per-device, per-stream zeroed `u32` arrival counter buffers reused across last-arrival kernel
//! launches.

extern crate alloc;

use alloc::vec::Vec;
use cubecl::client::Client;
use cubecl::server::Handle;
use cubecl_common::bytes::Bytes;
use cubecl_common::device::ServiceId;
use cubecl_environment::stream::StreamId;
use cubecl_environment::sync::Mutex;

/// Minimum number of `u32` counters allocated so no runtime receives an empty allocation.
const MIN_COUNTER_COUNT: usize = 1;

/// Retained zeroed `u32` arrival counter buffers kept per `(ServiceId, StreamId)`.
///
/// Every last-arrival kernel resets the counters it incremented back to zero before finishing, so
/// one buffer serves every launch on its stream, and a captured graph replays over the counters it
/// recorded. Replaced smaller buffers stay retained so graphs recorded over earlier buffers
/// continue counting into live memory.
///
/// Retained counters are initialized via a host copy because initialization launches made while
/// launches are discarded (such as environment builds) do not execute.
pub struct ArrivalCounters;

impl ArrivalCounters {
    /// Returns a retained handle holding at least `count` zeroed `u32` arrival counters on
    /// `client`'s device for `stream`, or `None` on a cache miss while `client` is capturing a
    /// graph.
    ///
    /// # Assumptions
    ///
    /// - `stream` is `client`'s submission stream.
    /// - Every kernel that counts into the returned handle resets the counters it incremented back
    ///   to zero before finishing.
    ///
    /// # Guarantees
    ///
    /// - On `Some(handle)`, the handle holds at least `count.max(1) * size_of::<u32>()` bytes
    ///   initialized to zero, even when first allocated while launches are discarded.
    /// - Reuses an already-kept buffer for `(client.service_id(), stream)` with zero host copies
    ///   and zero GPU launches once warmed up outside capture.
    /// - Returns `None` on a cache miss while `client.is_capturing()` holds so callers can fall
    ///   back to a launch-local device-zeroed buffer without issuing a host write inside a capture
    ///   window.
    pub fn kept(client: &Client, stream: StreamId, count: usize) -> Option<Handle> {
        let needed = count.max(MIN_COUNTER_COUNT);
        let service = client.service_id();

        if let Some(handle) = KEEPER.lock().find(service, stream, needed) {
            return Some(handle);
        }
        if client.is_capturing() {
            return None;
        }

        // Release the lock before allocating: submitting the allocation can wait on the device
        // thread, which may also touch this cache.
        let handle = client.create(Bytes::from_elems(alloc::vec![0u32; needed]));
        Some(KEEPER.lock().keep(service, stream, needed, handle))
    }
}

/// Retains monotonically growing zeroed arrival-counter handles per `(ServiceId, StreamId)`.
struct ArrivalCounterKeeper {
    /// `(service, stream, counter_count, handle)` entries, never removed. Keyed Usage: looked up
    /// by `(service, stream)`. Arrival Usage: the last matching entry is the largest kept for
    /// that `(service, stream)`.
    kept: Vec<(ServiceId, StreamId, usize, Handle)>,
}

impl ArrivalCounterKeeper {
    /// Returns the largest retained handle for `(service, stream)` when it holds at least `needed`
    /// counters.
    fn find(&self, service: ServiceId, stream: StreamId, needed: usize) -> Option<Handle> {
        self.kept
            .iter()
            .rev()
            .find(|(on_service, on_stream, _, _)| *on_service == service && *on_stream == stream)
            .filter(|(_, _, kept_count, _)| *kept_count >= needed)
            .map(|(_, _, _, handle)| handle.clone())
    }

    /// Retains `handle` for `(service, stream)` unless another caller already retained a buffer of
    /// at least `needed` counters, returning the retained handle.
    fn keep(
        &mut self,
        service: ServiceId,
        stream: StreamId,
        needed: usize,
        handle: Handle,
    ) -> Handle {
        if let Some(cached) = self.find(service, stream, needed) {
            return cached;
        }
        self.kept.push((service, stream, needed, handle.clone()));
        handle
    }
}

static KEEPER: Mutex<ArrivalCounterKeeper> = Mutex::new(ArrivalCounterKeeper { kept: Vec::new() });

#[cfg(all(test, feature = "testing"))]
mod tests {
    use super::*;
    use cubecl::execution::{StreamMode, StreamModeOverride};

    /// **Counters created while launches are discarded still read back as zero.**
    #[test]
    fn counters_made_while_launches_are_discarded_start_at_zero() {
        const COUNTER_COUNT: usize = 48;

        std::thread::spawn(|| {
            let client = cubecl::test_device().client();
            let stream = StreamId::current();
            drop(client.create(Bytes::from_elems(alloc::vec![u32::MAX; COUNTER_COUNT])));

            let discarding = StreamModeOverride::new(StreamMode::Discard, &client);
            let counters = ArrivalCounters::kept(&client, stream, COUNTER_COUNT)
                .expect("discarding launches permits a host copy");
            drop(discarding);

            let bytes = client
                .read_one(counters)
                .expect("the counters should read back");
            let (words, _) = bytes[..COUNTER_COUNT * size_of::<u32>()].as_chunks::<4>();
            let read: Vec<u32> = words.iter().copied().map(u32::from_ne_bytes).collect();
            assert_eq!(read, alloc::vec![0u32; COUNTER_COUNT]);
        })
        .join()
        .expect("the check should run to its end");
    }

    /// **Replaced buffers stay retained so graphs recorded over earlier buffers stay valid.**
    #[test]
    fn replaced_counters_stay_kept() {
        const SMALL_COUNT: usize = 8;
        const LARGE_COUNT: usize = 16;

        std::thread::spawn(|| {
            let client = cubecl::test_device().client();
            let service = client.service_id();
            let stream = StreamId::current();

            let _small =
                ArrivalCounters::kept(&client, stream, SMALL_COUNT).expect("allocates small");
            let _large =
                ArrivalCounters::kept(&client, stream, LARGE_COUNT).expect("allocates large");

            let kept_counts: Vec<usize> = KEEPER
                .lock()
                .kept
                .iter()
                .filter(|(on_service, on_stream, _, _)| {
                    *on_service == service && *on_stream == stream
                })
                .map(|(_, _, count, _)| *count)
                .collect();
            assert_eq!(kept_counts, alloc::vec![SMALL_COUNT, LARGE_COUNT]);
        })
        .join()
        .expect("the check should run to its end");
    }

    /// **A smaller request reuses the larger kept buffer with the exact same handle.**
    #[test]
    fn larger_kept_buffer_is_reused() {
        const SMALL_COUNT: usize = 8;
        const LARGE_COUNT: usize = 16;

        std::thread::spawn(|| {
            let client = cubecl::test_device().client();
            let stream = StreamId::current();

            let large =
                ArrivalCounters::kept(&client, stream, LARGE_COUNT).expect("allocates large");
            let reused = ArrivalCounters::kept(&client, stream, SMALL_COUNT).expect("reuses large");
            assert_eq!(reused.binding().memory.id(), large.binding().memory.id());
        })
        .join()
        .expect("the check should run to its end");
    }

    /// **Distinct streams on the same device receive distinct arrival counter buffers.**
    #[test]
    fn distinct_streams_receive_distinct_counters() {
        const COUNTER_COUNT: usize = 8;

        std::thread::spawn(|| {
            let client = cubecl::test_device().client();
            let first_stream = StreamId::current();
            let second_stream = StreamId {
                value: first_stream.value.wrapping_add(1),
            };

            let first = ArrivalCounters::kept(&client, first_stream, COUNTER_COUNT)
                .expect("allocates first stream counters");
            let second = ArrivalCounters::kept(&client, second_stream, COUNTER_COUNT)
                .expect("allocates second stream counters");
            assert_ne!(first.binding().memory.id(), second.binding().memory.id());
        })
        .join()
        .expect("the check should run to its end");
    }

    /// **Zero-count requests clamp to one counter so no runtime receives an empty allocation.**
    #[test]
    fn zero_count_clamps_to_minimum_counter_allocation() {
        std::thread::spawn(|| {
            let client = cubecl::test_device().client();
            let stream = StreamId::current();

            let handle = ArrivalCounters::kept(&client, stream, 0)
                .expect("zero-count clamps to one counter");
            assert!(handle.size() >= size_of::<u32>() as u64);
        })
        .join()
        .expect("the check should run to its end");
    }

    /// **A cold cache miss while capturing returns `None` rather than issuing a host copy.**
    #[test]
    fn cold_miss_while_capturing_returns_none() {
        const COUNTER_COUNT: usize = 12;

        std::thread::spawn(|| {
            let client = cubecl::test_device().client();
            let stream = StreamId::current();

            if client.graph_prepare().is_err() {
                return;
            }
            let missed = ArrivalCounters::kept(&client, stream, COUNTER_COUNT);
            let _ = client.stop_capture();
            assert!(missed.is_none());
        })
        .join()
        .expect("the check should run to its end");
    }

    /// **A warmed buffer is reused across graph planning and recording with the same handle.**
    #[test]
    fn warmed_counters_are_reused_during_capture() {
        const WARM_COUNT: usize = 16;
        const USED_COUNT: usize = 9;

        std::thread::spawn(|| {
            let client = cubecl::test_device().client();
            let stream = StreamId::current();

            let warmed_id = ArrivalCounters::kept(&client, stream, WARM_COUNT)
                .expect("warms outside capture")
                .binding()
                .memory
                .id();
            let mut seen = Vec::new();
            let captured = client.capture(|| {
                let handle = ArrivalCounters::kept(&client, stream, USED_COUNT)
                    .expect("warmed counters hit during planning and recording");
                seen.push(handle.binding().memory.id());
            });
            if captured.is_ok() {
                assert!(
                    seen.len() >= 2,
                    "capture should run both planning and recording"
                );
                assert!(
                    seen.iter().all(|id| *id == warmed_id),
                    "every capture stage should reuse the warmed handle"
                );
            }
        })
        .join()
        .expect("the check should run to its end");
    }
}
