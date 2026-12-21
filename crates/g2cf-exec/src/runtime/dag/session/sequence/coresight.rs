// SPDX-License-Identifier: MIT OR Apache-2.0
//! Opt-in CoreSight hardware common-clock activity tracing on [`DagSession`].
use super::*;
use crate::runtime::coresight::{
    CoreSightCapture, CoreSightConfig, etr_written_bytes, linux::ArmedCoreSight,
};
use crate::trace::activity::coresight::live::LiveActivityReport;

/// Result of one opt-in CoreSight-traced execution of a resident DAG sequence.
#[derive(Debug)]
pub struct CoreSightRun {
    /// Host timings for the unmodified resident command images.
    pub profile: SequenceProfile,
    /// Raw ETR trace bytes and PSOC clock bracket.
    pub capture: CoreSightCapture,
    /// Decoded common-clock hardware activity intervals and [`crate::trace::Coverage`].
    pub report: LiveActivityReport,
}

impl DagSession {
    /// Execute a resident DAG sequence once with opt-in Gaudi 2 CoreSight
    /// hardware timestamp capture (`DRM_IOCTL_HL_DEBUG`), feeding the decoded
    /// common-clock engine intervals directly into [`crate::trace::analyze`].
    ///
    /// The resident command images are executed unmodified (zero QMAN marker
    /// packets). `etr_buf` must be a caller-allocated, 4 KiB-aligned HBM buffer
    /// owned by this session (`bytes >= 4096`). Uninstrumented runs never touch
    /// CoreSight and incur zero overhead.
    pub fn run_sequence_coresight(
        &mut self,
        programs: &[&PreparedDag],
        etr_buf: ResidentBuffer,
        config: &CoreSightConfig,
    ) -> Result<CoreSightRun> {
        self.validate_for_execution(programs)?;
        if etr_buf.memory() != Memory::Hbm {
            return Err("CoreSight ETR buffer must reside in HBM".into());
        }
        let capacity_bytes = etr_buf.bytes();
        if capacity_bytes < PAGE || !capacity_bytes.is_multiple_of(PAGE) {
            return Err("CoreSight ETR buffer must be a 4 KiB multiple >= 4 KiB".into());
        }
        // Clear ETR HBM buffer outside the timed region so stale frames can never survive.
        let zeros = vec![0u8; capacity_bytes as usize];
        self.upload(etr_buf, &zeros)?;

        let armed =
            ArmedCoreSight::arm(self.session.dev.fd, etr_buf.address(), capacity_bytes, config)?;
        let before = read_clock(&self.session)?;
        let profile = self.profile_sequence(programs, None)?;
        let after = read_clock(&self.session)?;
        let etr_rwp = armed.stop()?;

        let elapsed_ns = after
            .host_time
            .checked_sub(before.host_time)
            .filter(|&v| v != 0)
            .ok_or("invalid driver host clock bracket")?;
        let elapsed = Duration::from_nanos(elapsed_ns);
        let written_bytes = etr_written_bytes(etr_buf.address(), etr_rwp, capacity_bytes)?;
        if written_bytes == 0 {
            return Err("CoreSight ETR captured zero bytes".into());
        }
        let frames = self.download_range(etr_buf, 0, written_bytes)?;
        let capture = CoreSightCapture {
            before_ticks: before.device_time,
            after_ticks: after.device_time,
            elapsed,
            etr_base: etr_buf.address(),
            etr_rwp,
            capacity_bytes,
            written_bytes,
            frames,
        };
        let report = capture
            .decode(&config.sources, config.expected_hz, config.tolerance_ppm)
            .map_err(|e| {
                let dump: String = capture
                    .frames
                    .iter()
                    .take(512)
                    .map(|b| format!("{b:02x}"))
                    .collect::<Vec<_>>()
                    .join(" ");
                format!(
                    "CoreSight decode failed: {e} (written={written_bytes}, before={}, after={}, elapsed={elapsed:?}, dump=[{dump}])",
                    capture.before_ticks, capture.after_ticks
                )
            })?;
        Ok(CoreSightRun {
            profile,
            capture,
            report,
        })
    }
}
