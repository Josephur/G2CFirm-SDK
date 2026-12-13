// SPDX-License-Identifier: MIT OR Apache-2.0
//! A single sleeping helper for one of the two independent ARC mappings.
//! No SCAL handle, publication or completion ownership leaves the caller.
use super::*;
use std::{
    sync::mpsc::{self, SyncSender},
    thread::{self, JoinHandle},
};

type Bytes = [u8; G2CF_MME_CTRL_SIZE];
type Reply = SyncSender<Bytes>;

pub(super) struct Reader {
    task: Option<(SyncSender<Reply>, JoinHandle<()>)>,
}

impl Reader {
    pub(super) fn start(arc: Arc<Mutex<Mme>>) -> Result<Self> {
        Self::start_with_cpus(arc, thread::available_parallelism()?.get())
    }

    pub(super) fn start_with_cpus(arc: Arc<Mutex<Mme>>, cpus: usize) -> Result<Self> {
        if cpus < 2 {
            return Err("parallel MME readback requires two available CPUs".into());
        }
        Self::spawn(move || Some(arc.lock().ok()?.snapshot_bytes()))
    }

    fn spawn(mut read: impl FnMut() -> Option<Bytes> + Send + 'static) -> Result<Self> {
        let (tx, rx) = mpsc::sync_channel::<Reply>(1);
        let handle = thread::Builder::new()
            .name("g2cf-mme-read".into())
            .spawn(move || {
                while let Ok(reply) = rx.recv() {
                    let Some(bytes) = read() else { break };
                    if reply.send(bytes).is_err() {
                        break;
                    }
                }
            })?;
        Ok(Self {
            task: Some((tx, handle)),
        })
    }

    // A new reply channel is itself the request identity. No cached result
    // or response from a different drain can satisfy this receive.
    pub(super) fn both(&mut self, first: impl FnOnce() -> Result<Bytes>) -> Result<[Bytes; 2]> {
        let (reply, rx) = mpsc::sync_channel(1);
        let (requests, _) = self.task.as_ref().ok_or("MME reader stopped")?;
        requests
            .send(reply)
            .map_err(|_| "MME reader disconnected")?;
        let local = first();
        // Join this request even when the local read failed. No publication
        // or teardown may race an outstanding read of the second mapping.
        let remote = rx.recv().map_err(|_| "missing MME snapshot")?;
        Ok([local?, remote])
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        if let Some((requests, thread)) = self.task.take() {
            drop(requests);
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    #[test]
    fn fresh_reads_only_and_fail_closed_on_disconnect() {
        let count = Arc::new(AtomicUsize::new(0));
        let seen = count.clone();
        let mut reader = Reader::spawn(move || {
            let n = seen.fetch_add(1, Ordering::SeqCst);
            (n < 4).then_some([n as u8; G2CF_MME_CTRL_SIZE])
        })
        .unwrap();
        for n in 0..3 {
            let [a, b] = reader.both(|| Ok([42; G2CF_MME_CTRL_SIZE])).unwrap();
            assert_eq!(a, [42; G2CF_MME_CTRL_SIZE]);
            assert_eq!(b, [n; G2CF_MME_CTRL_SIZE]);
        }
        assert!(reader.both(|| Err("local failure".into())).is_err());
        assert_eq!(count.load(Ordering::SeqCst), 4);
        assert!(reader.both(|| Ok([0; G2CF_MME_CTRL_SIZE])).is_err());
        drop(reader);
        assert_eq!(count.load(Ordering::SeqCst), 5);
        assert_eq!(Arc::strong_count(&count), 1);
    }
}
