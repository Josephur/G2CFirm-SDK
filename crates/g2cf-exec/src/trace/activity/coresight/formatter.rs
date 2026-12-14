// SPDX-License-Identifier: MIT OR Apache-2.0
//! Arm IHI 0029D, D4.2. Memory formatter frames only. No speculative
//! resynchronization, half-word sync stripping or circular-buffer recovery.
use super::Result;

pub(super) const MAX_ID: u8 = 0x6f;

/// Deliver bytes in source order. Trace ID 0 is explicitly designated null
/// data. Before the first ID, even a zero byte has no identified source.
pub(super) fn split(
    frames: &[u8],
    mut accept: impl FnMut(u8, Option<u8>) -> Result<()>,
) -> Result<()> {
    if frames.is_empty() || !frames.len().is_multiple_of(16) {
        return Err("expected complete CoreSight memory formatter frames");
    }
    let mut current = None;
    for frame in frames.chunks_exact(16) {
        for even in (0..15).step_by(2) {
            let v = frame[even];
            let auxiliary = (frame[15] >> (even / 2)) & 1;
            let old = current;
            let change = v & 1 != 0;
            if change {
                let id = v >> 1;
                if id > MAX_ID {
                    return Err("reserved, synchronization or trigger trace ID");
                }
                if id != 0 {
                    accept(id, None)?;
                }
                current = Some(id);
            } else {
                let id = current.ok_or("data before first CoreSight ID")?;
                if id != 0 {
                    accept(id, Some(v | auxiliary))?;
                }
            }
            // The last position has no odd partner. Its auxiliary bit is
            // ignored for ID changes. An odd byte can belong to the old ID.
            if even != 14 {
                let src = if change && auxiliary != 0 {
                    old
                } else {
                    current
                };
                let id = src.ok_or("deferred switch before first CoreSight ID")?;
                if id != 0 {
                    accept(id, Some(frame[even + 1]))?;
                }
            }
        }
    }
    Ok(())
}
