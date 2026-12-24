// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

/// Buffers over ordinary memory, with their host address as device address.
/// The teardown frees that memory, so an early one is a use after free.
pub(in crate::runtime) struct Pool {
    pub home: Arc<Lent>,
    torn_down: Arc<AtomicUsize>,
}

struct Memory(Vec<Box<[u8]>>);

impl Pool {
    pub fn new(
        count: usize,
        bytes: usize,
    ) -> (Self, Vec<UploadBuffer>, impl FnOnce() -> Result<()>) {
        let home = Arc::new(Lent::default());
        let mut memory = Memory((0..count).map(|_| vec![0; bytes].into()).collect());
        let buffers = memory
            .0
            .iter_mut()
            .map(|part| {
                let host = NonNull::from(&mut **part).cast::<u8>();
                // SAFETY: only the teardown below frees the memory.
                unsafe { UploadBuffer::new(host, bytes, host.as_ptr() as u64, &home) }
            })
            .collect();
        let torn_down = Arc::new(AtomicUsize::new(0));
        let pool = Self {
            home: home.clone(),
            torn_down: torn_down.clone(),
        };
        let close = move || {
            home.close(move || {
                drop(memory);
                torn_down.fetch_add(1, Ordering::SeqCst);
                Ok(())
            })
        };
        (pool, buffers, close)
    }

    pub fn live(&self) -> usize {
        self.home.state().live
    }

    fn torn_down(&self) -> usize {
        self.torn_down.load(Ordering::SeqCst)
    }
}

#[test]
fn a_close_without_buffers_runs_at_once_and_reports_its_error() {
    let (pool, buffers, close) = Pool::new(2, 64);
    drop(buffers);
    close().unwrap();
    assert_eq!(pool.torn_down(), 1);
    assert_eq!(pool.home.state().returned.len(), 2);
    let error = pool.home.close(|| Err("driver".into())).unwrap_err();
    assert_eq!(error.to_string(), "driver");
}

#[test]
fn buffers_outlive_a_close_on_other_threads() {
    let (pool, buffers, close) = Pool::new(4, 4096);
    let error = close().unwrap_err().to_string();
    assert!(
        error.starts_with("4 upload buffers are still in use"),
        "{error}"
    );
    assert_eq!(pool.torn_down(), 0);
    let threads: Vec<_> = buffers
        .into_iter()
        .map(|mut buffer| {
            thread::spawn(move || {
                buffer.fill(7);
                assert!(buffer.iter().all(|&b| b == 7));
            })
        })
        .collect();
    for thread in threads {
        thread.join().unwrap();
    }
    assert_eq!((pool.live(), pool.torn_down()), (0, 1));
}

#[test]
fn a_panicking_thread_returns_its_buffer() {
    let (pool, mut buffers, close) = Pool::new(2, 64);
    let mut lost = buffers.pop().unwrap();
    let address = lost.device_address();
    let panicked = thread::spawn(move || {
        lost[0] = 1;
        std::panic::resume_unwind(Box::new("worker"));
    })
    .join();
    assert!(panicked.is_err());
    assert_eq!(pool.live(), 1);
    assert_eq!(pool.home.state().returned, [address]);
    drop(buffers);
    close().unwrap();
}

#[test]
fn a_forgotten_buffer_keeps_the_mapping() {
    let (pool, mut buffers, close) = Pool::new(2, 64);
    std::mem::forget(buffers.pop());
    assert!(close().is_err());
    drop(buffers);
    assert_eq!((pool.live(), pool.torn_down()), (1, 0));
}

#[test]
fn a_failing_late_teardown_does_not_panic() {
    let (pool, buffers, _close) = Pool::new(1, 64);
    assert!(pool.home.close(|| Err("driver".into())).is_err());
    catch_unwind(AssertUnwindSafe(|| drop(buffers))).unwrap();
    assert_eq!(pool.live(), 0);
}

#[test]
fn requests_are_whole_pages_and_name_the_free_bytes() {
    let mib = 1 << 20;
    assert_eq!(plan(36, 2 * mib, 72 * mib, 128 * mib).unwrap(), 2 * mib);
    assert_eq!(plan(1, 1, 4096, 4096).unwrap(), 4096);
    assert_eq!(plan(2, 4097, 16384, 16384).unwrap(), 8192);
    assert_eq!(plan(1, MAX_BYTES, MAX_BYTES, MAX_BYTES).unwrap(), MAX_BYTES);
    for (count, bytes) in [(0, mib), (1, 0), (1, MAX_BYTES + 1), (1, u64::MAX)] {
        assert!(plan(count, bytes, u64::MAX, u64::MAX).is_err());
    }
    assert!(plan(2, 4097, 16383, 16384).is_err());
    assert!(plan(usize::MAX, mib, u64::MAX, u64::MAX).is_err());
    let error = plan(37, 2 * mib, 72 * mib, 128 * mib).unwrap_err();
    assert_eq!(
        error.to_string(),
        "37 upload buffers of 2097152 bytes do not fit: 75497472 of 134217728 bytes of pinned host memory are free, enough for 36"
    );
}
