// SPDX-License-Identifier: MIT OR Apache-2.0
//! Split only between complete signal groups. Every boundary describes
//! cumulative progress from the same activation, before the final clear.
use super::*;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Window {
    pub(crate) end: u32,
    pub(crate) counters: [u32; 2],
    pub(crate) stock: u32,
    pub(crate) routed: u32,
}

#[derive(Default)]
pub(super) struct Partition {
    depth: u32,
    progress: Window,
    windows: Vec<Window>,
}

impl Partition {
    pub(super) fn new(signaling: Signaling) -> Self {
        let depth = match signaling {
            Signaling::CompactWindowed(_, depth) => depth,
            _ => 0,
        };
        Self {
            depth,
            ..Self::default()
        }
    }

    pub(super) fn stock(&mut self, op: &Operation) {
        // The validated Compact table already bounds all WDs together.
        if self.depth != 0 {
            self.progress.stock += validate::stock_counts(op).0;
        }
    }

    pub(super) fn boundary(&mut self, dag: &Dag, routed: u32) -> Result<()> {
        if self.depth == 0 {
            return Ok(());
        }
        let end = dag.increments();
        if end <= self.progress.end || end - self.progress.end >= self.depth {
            return Err(PacketError::Completion);
        }
        self.progress.end = end;
        self.progress.counters = dag.counters();
        self.progress.routed += routed;
        // Greedily extend the last window while retaining one free CG slot.
        let start = if self.windows.len() < 2 {
            0
        } else {
            self.windows[self.windows.len() - 2].end
        };
        if end - start < self.depth && !self.windows.is_empty() {
            self.windows.pop();
        }
        self.windows.push(self.progress);
        Ok(())
    }

    pub(super) fn finish(self, dag: &mut Dag) -> Result<()> {
        if self.depth == 0 {
            return Ok(());
        }
        let plan = dag.compact.as_ref().ok_or(PacketError::Sync)?;
        if self.progress
            != (Window {
                end: dag.increments(),
                counters: dag.counters(),
                stock: plan.passthrough_wds,
                routed: plan.compact_wds,
            })
        {
            return Err(PacketError::Sync);
        }
        if self.windows.len() > 1 {
            if plan.resets_wd_seq {
                return Err(PacketError::Sync);
            }
            dag.windows = self.windows;
        }
        Ok(())
    }
}

impl Dag {
    /// Pre-encode all windows at the exact fetch offsets they will use.
    /// A fresh builder is required after every synchronous drain.
    #[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
    pub(crate) fn window_ccbs(
        &self,
        first: Ccb,
        stream: u32,
        cg: Completion,
        counts: [u32; 2],
        depth: u32,
    ) -> Result<Vec<Ccb>> {
        if !first.words.is_empty() || first.requires_drain || self.windows.len() < 2 {
            return Err(PacketError::Sync);
        }
        let mut pi = first.start;
        let mut start = 0;
        let mut out = Vec::with_capacity(self.windows.len());
        for w in &self.windows {
            let lists = self
                .dispatches
                .get(start..w.end as usize)
                .ok_or(PacketError::Length)?;
            let ccb = Self::encode(
                lists,
                Ccb::new(pi, 256, first.quantum)?,
                stream,
                cg,
                counts,
                depth,
            )?;
            let bytes = (ccb.words.len() * 4).next_multiple_of(ccb.quantum as usize);
            pi = pi.wrapping_add(bytes as u32);
            out.push(ccb);
            start = w.end as usize;
        }
        if start != self.dispatches.len() {
            return Err(PacketError::Length);
        }
        Ok(out)
    }
}
