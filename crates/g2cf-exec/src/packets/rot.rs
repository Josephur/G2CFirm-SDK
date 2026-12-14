// SPDX-License-Identifier: MIT OR Apache-2.0
//! A stock ROT fetch can only occupy an entire isolated submission.

use super::{Ccb, Completion, PacketError, Result};
use crate::rot::Plan;

impl Ccb {
    pub(crate) fn rot(
        mut self,
        plan: &Plan,
        stream: u32,
        cg: Completion,
        completions: u32,
    ) -> Result<Self> {
        if self.start != 0 || !self.words.is_empty() || self.requires_drain {
            return Err(PacketError::Sync);
        }
        plan.stock_cg(1).map_err(|_| PacketError::Job)?;
        let fetch = plan
            .scheduler_chunk(stream, cg, completions)
            .map_err(|_| PacketError::Completion)?;
        self.push(&fetch);
        self.requires_drain = true;
        Ok(self)
    }
}
