// SPDX-License-Identifier: MIT OR Apache-2.0
//! Opt-in Gaudi 2 CoreSight hardware activity capture via `DRM_IOCTL_HL_DEBUG`.
//!
//! Zero `libSynapse.so` or external profiler dependency. Uninstrumented runs
//! never invoke this module and incur zero overhead.
//!
//! UAPI provenance (`include/uapi/drm/habanalabs_accel.h`,
//! `drivers/accel/habanalabs/gaudi2/gaudi2_coresight.c`,
//! `drivers/accel/habanalabs/include/gaudi2/gaudi2_coresight.h`, Tier B):
//! - `DRM_IOCTL_HL_DEBUG = 0xC028_6445` (`DRM_IOWR(0x45, struct hl_debug_args)`)
//! - `HL_DEBUG_OP_ETR = 0`, `ETF = 1`, `STM = 2`, `FUNNEL = 3`, `SET_MODE = 7`
//! - `GAUDI2_ETF_PSOC = 90`, compute/PSOC funnels `0..=104`
//! - STM timestamp counter shares the 50 MHz PSOC clock (`psoc_timestamp_frequency`)

use crate::trace::activity::coresight::live::{
    LiveActivityReport, SourceSpec, decode_common_clock,
};
use std::time::Duration;

/// Exact Linux x86_64/LP64 DRM ioctl number: `DRM_IOWR(0x40 + 0x05, 40)`.
pub const DRM_IOCTL_HL_DEBUG: u64 = 0xC028_6445;

pub const HL_DEBUG_OP_ETR: u32 = 0;
pub const HL_DEBUG_OP_ETF: u32 = 1;
pub const HL_DEBUG_OP_STM: u32 = 2;
pub const HL_DEBUG_OP_FUNNEL: u32 = 3;
pub const HL_DEBUG_OP_SET_MODE: u32 = 7;

/// ARM CoreSight TMC sink modes (`ETF_MODE` / `ETR_MODE`).
pub const SINK_MODE_CIRCULAR: u32 = 0;
pub const SINK_MODE_HW_FIFO: u32 = 2;

/// Root PSOC ETF index in `enum gaudi2_debug_etf_regs_index`.
pub const GAUDI2_ETF_PSOC: u32 = 90;

/// Inclusive range of non-HBM/non-NIC compute & PSOC funnels (`0..=104`,
/// `GAUDI2_FUNNEL_DCORE0_TPC0_EML..=GAUDI2_FUNNEL_ARC_FARM`).
pub const GAUDI2_COMPUTE_FUNNEL_LAST: u32 = 104;

/// Nominal Gaudi 2 PSOC timestamp clock frequency (50 MHz).
pub const GAUDI2_PSOC_NOMINAL_HZ: u64 = 50_000_000;

/// `struct hl_debug_args` (`include/uapi/drm/habanalabs_accel.h`, 40 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HlDebugArgs {
    pub input_ptr: u64,
    pub output_ptr: u64,
    pub input_size: u32,
    pub output_size: u32,
    pub op: u32,
    pub reg_idx: u32,
    pub enable: u32,
    pub ctx_id: u32,
}

/// `struct hl_debug_params_etr` (`include/uapi/drm/habanalabs_accel.h`, 24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HlDebugParamsEtr {
    pub buffer_address: u64,
    pub buffer_size: u64,
    pub sink_mode: u32,
    pub pad: u32,
}

/// `struct hl_debug_params_etf` (`include/uapi/drm/habanalabs_accel.h`, 24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HlDebugParamsEtf {
    pub buffer_address: u64,
    pub buffer_size: u64,
    pub sink_mode: u32,
    pub pad: u32,
}

/// `struct hl_debug_params_stm` (`include/uapi/drm/habanalabs_accel.h`, 24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HlDebugParamsStm {
    pub he_mask: u64,
    pub sp_mask: u64,
    pub id: u32,
    pub frequency: u32,
}

/// Opt-in configuration for a live CoreSight hardware activity capture.
#[derive(Clone, Debug)]
pub struct CoreSightConfig {
    pub sources: Vec<SourceSpec>,
    /// Expected PSOC clock frequency in Hz (default 50 MHz).
    pub expected_hz: u64,
    /// Allowed calibration deviation in parts per million (default 25,000 ppm
    /// to accommodate short sub-millisecond capture brackets).
    pub tolerance_ppm: u32,
}

impl CoreSightConfig {
    /// Default configuration for a combined MME + TPC + eDMA capture:
    /// DCORE0 MME SBTE0, DCORE0 TPC0, and all five compute eDMA ranks
    /// (`Read` boundary: first read to last read response).
    pub fn compute_mme_tpc_edma() -> Result<Self, &'static str> {
        use crate::trace::activity::coresight::Dma;
        Ok(Self {
            sources: vec![
                SourceSpec::mme_sbte(0, 0, 1)?,
                SourceSpec::tpc(0, 0, 2)?,
                SourceSpec::edma(0, Dma::Read, 3)?,
                SourceSpec::edma(1, Dma::Read, 4)?,
                SourceSpec::edma(2, Dma::Read, 5)?,
                SourceSpec::edma(3, Dma::Read, 6)?,
                SourceSpec::edma(4, Dma::Read, 7)?,
            ],
            expected_hz: GAUDI2_PSOC_NOMINAL_HZ,
            tolerance_ppm: 25_000,
        })
    }
}

/// Raw ETR capture and PSOC clock bracket recorded during one opt-in run.
#[derive(Clone, Debug)]
pub struct CoreSightCapture {
    pub before_ticks: u64,
    pub after_ticks: u64,
    pub elapsed: Duration,
    pub etr_base: u64,
    pub etr_rwp: u64,
    pub capacity_bytes: u64,
    pub written_bytes: u64,
    pub frames: Vec<u8>,
}

impl CoreSightCapture {
    /// Decode the captured ETR frames on the shared PSOC clock into a
    /// [`LiveActivityReport`] backed by [`crate::trace::analyze`].
    pub fn decode(
        &self,
        sources: &[SourceSpec],
        expected_hz: u64,
        tolerance_ppm: u32,
    ) -> Result<LiveActivityReport, &'static str> {
        if self.written_bytes != self.frames.len() as u64
            || self.written_bytes >= self.capacity_bytes
        {
            return Err("truncated or wrapped ETR capture");
        }
        decode_common_clock(
            self.before_ticks,
            self.after_ticks,
            self.elapsed,
            expected_hz,
            tolerance_ppm,
            sources,
            &self.frames,
        )
    }
}

/// Compute the byte count written into a linear/circular ETR buffer from the
/// driver's returned 64-bit `RWP` address. Fails closed on wrap, misalignment,
/// or out-of-range pointer.
pub fn etr_written_bytes(
    etr_base: u64,
    etr_rwp: u64,
    capacity_bytes: u64,
) -> Result<u64, &'static str> {
    if capacity_bytes == 0 || !capacity_bytes.is_multiple_of(16) {
        return Err("invalid ETR buffer capacity");
    }
    let written = etr_rwp
        .checked_sub(etr_base)
        .ok_or("ETR write pointer below buffer base")?;
    if written >= capacity_bytes {
        return Err("ETR write pointer reached or exceeded buffer capacity");
    }
    if !written.is_multiple_of(16) {
        return Err("unaligned ETR write pointer");
    }
    Ok(written)
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) mod linux {
    use super::*;
    use std::ffi::{c_int, c_ulong};
    use std::io;

    unsafe extern "C" {
        fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
    }

    fn debug_ioctl(fd: c_int, args: &mut HlDebugArgs) -> Result<(), String> {
        // SAFETY: `DRM_IOCTL_HL_DEBUG` takes a pointer to `HlDebugArgs` (40 B).
        let rc = unsafe { ioctl(fd, DRM_IOCTL_HL_DEBUG as c_ulong, args as *mut HlDebugArgs) };
        if rc != 0 {
            let err = io::Error::last_os_error();
            return Err(format!(
                "DRM_IOCTL_HL_DEBUG op={} reg_idx={} enable={} failed: {err}",
                args.op, args.reg_idx, args.enable
            ));
        }
        Ok(())
    }

    fn set_debug_mode(fd: c_int, enable: bool) -> Result<(), String> {
        let mut args = HlDebugArgs {
            op: HL_DEBUG_OP_SET_MODE,
            enable: u32::from(enable),
            ..Default::default()
        };
        debug_ioctl(fd, &mut args)
    }

    fn config_funnel(fd: c_int, idx: u32, enable: bool) -> Result<(), String> {
        let mut args = HlDebugArgs {
            op: HL_DEBUG_OP_FUNNEL,
            reg_idx: idx,
            enable: u32::from(enable),
            ..Default::default()
        };
        debug_ioctl(fd, &mut args)
    }

    fn config_etf(fd: c_int, idx: u32, enable: bool) -> Result<(), String> {
        let mut params = HlDebugParamsEtf {
            buffer_address: 0,
            buffer_size: 0,
            sink_mode: SINK_MODE_HW_FIFO,
            pad: 0,
        };
        let mut args = HlDebugArgs {
            input_ptr: if enable {
                (&mut params as *mut HlDebugParamsEtf) as u64
            } else {
                0
            },
            input_size: if enable {
                std::mem::size_of::<HlDebugParamsEtf>() as u32
            } else {
                0
            },
            op: HL_DEBUG_OP_ETF,
            reg_idx: idx,
            enable: u32::from(enable),
            ..Default::default()
        };
        debug_ioctl(fd, &mut args)
    }

    fn config_stm(fd: c_int, spec: SourceSpec, frequency: u32, enable: bool) -> Result<(), String> {
        let mut params = HlDebugParamsStm {
            he_mask: spec.he_mask(),
            sp_mask: spec.sp_mask(),
            id: u32::from(spec.trace_id),
            frequency,
        };
        let mut args = HlDebugArgs {
            input_ptr: if enable {
                (&mut params as *mut HlDebugParamsStm) as u64
            } else {
                0
            },
            input_size: if enable {
                std::mem::size_of::<HlDebugParamsStm>() as u32
            } else {
                0
            },
            op: HL_DEBUG_OP_STM,
            reg_idx: u32::from(spec.stm_index),
            enable: u32::from(enable),
            ..Default::default()
        };
        debug_ioctl(fd, &mut args)
    }

    fn enable_etr(fd: c_int, buffer_address: u64, buffer_size: u64) -> Result<(), String> {
        let mut params = HlDebugParamsEtr {
            buffer_address,
            buffer_size,
            sink_mode: SINK_MODE_CIRCULAR,
            pad: 0,
        };
        let mut args = HlDebugArgs {
            input_ptr: (&mut params as *mut HlDebugParamsEtr) as u64,
            input_size: std::mem::size_of::<HlDebugParamsEtr>() as u32,
            op: HL_DEBUG_OP_ETR,
            reg_idx: 0,
            enable: 1,
            ..Default::default()
        };
        debug_ioctl(fd, &mut args)
    }

    fn disable_etr(fd: c_int) -> Result<u64, String> {
        let mut rwp: u64 = 0;
        let mut args = HlDebugArgs {
            output_ptr: (&mut rwp as *mut u64) as u64,
            output_size: std::mem::size_of::<u64>() as u32,
            op: HL_DEBUG_OP_ETR,
            reg_idx: 0,
            enable: 0,
            ..Default::default()
        };
        debug_ioctl(fd, &mut args)?;
        Ok(rwp)
    }

    /// RAII guard that arms Gaudi 2 CoreSight and guarantees clean teardown
    /// (including `HL_DEBUG_OP_SET_MODE(0)`) even on early error.
    pub(crate) struct ArmedCoreSight {
        fd: c_int,
        sources: Vec<SourceSpec>,
        armed: bool,
    }

    impl ArmedCoreSight {
        /// Arm ETR -> PSOC ETF -> compute/PSOC funnels -> local ETFs -> STMs.
        ///
        /// `etr_capacity_bytes` is the total caller-allocated HBM buffer size.
        /// Because `gaudi2_config_etr` writes `input->buffer_size` directly to
        /// `PSOC_ETR_RSZ` (which counts 32-bit words on ARM TMC), we pass
        /// `etr_capacity_bytes / 4` to `enable_etr` so the ETR hardware can
        /// never write past the allocated HBM buffer.
        pub(crate) fn arm(
            fd: c_int,
            etr_base: u64,
            etr_capacity_bytes: u64,
            config: &CoreSightConfig,
        ) -> Result<Self, String> {
            if config.sources.is_empty() {
                return Err("CoreSightConfig has no sources".into());
            }
            if etr_capacity_bytes < 4096 || !etr_capacity_bytes.is_multiple_of(4096) {
                return Err("ETR HBM buffer must be a 4 KiB multiple >= 4 KiB".into());
            }
            set_debug_mode(fd, true)?;
            let mut guard = Self {
                fd,
                sources: config.sources.clone(),
                armed: true,
            };
            enable_etr(fd, etr_base, etr_capacity_bytes / 4)?;
            config_etf(fd, GAUDI2_ETF_PSOC, true)?;
            for funnel in 0..=GAUDI2_COMPUTE_FUNNEL_LAST {
                config_funnel(fd, funnel, true)?;
            }
            let freq = u32::try_from(config.expected_hz)
                .map_err(|_| "CoreSight expected_hz exceeds u32".to_owned())?;
            for &spec in &guard.sources {
                config_etf(fd, u32::from(spec.etf_index), true)?;
                config_stm(fd, spec, freq, true)?;
            }
            guard.armed = true;
            Ok(guard)
        }

        /// Flush and disarm ETR first (propagating `AFVALID` upstream to drain
        /// all active STMs and ETFs cleanly into HBM), then disable PSOC ETF,
        /// funnels, local ETFs, STMs, and debug mode.
        pub(crate) fn stop(mut self) -> Result<u64, String> {
            self.armed = false;
            let mut first_err: Option<String> = None;
            let mut record = |res: Result<(), String>| {
                if let Err(e) = res {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            };
            // Disable ETR first while upstream STMs/ETFs/funnels are still
            // enabled so FlushMan (AFVALID) drains every STM packing buffer.
            let rwp = disable_etr(self.fd);
            record(config_etf(self.fd, GAUDI2_ETF_PSOC, false));
            for funnel in 0..=GAUDI2_COMPUTE_FUNNEL_LAST {
                record(config_funnel(self.fd, funnel, false));
            }
            for &spec in &self.sources {
                record(config_etf(self.fd, u32::from(spec.etf_index), false));
                record(config_stm(self.fd, spec, 0, false));
            }
            record(set_debug_mode(self.fd, false));
            let rwp = rwp?;
            if let Some(err) = first_err {
                return Err(err);
            }
            Ok(rwp)
        }
    }

    impl Drop for ArmedCoreSight {
        fn drop(&mut self) {
            if self.armed {
                let _ = disable_etr(self.fd);
                let _ = config_etf(self.fd, GAUDI2_ETF_PSOC, false);
                for funnel in 0..=GAUDI2_COMPUTE_FUNNEL_LAST {
                    let _ = config_funnel(self.fd, funnel, false);
                }
                for &spec in &self.sources {
                    let _ = config_etf(self.fd, u32::from(spec.etf_index), false);
                    let _ = config_stm(self.fd, spec, 0, false);
                }
                let _ = set_debug_mode(self.fd, false);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};

    #[test]
    fn hl_debug_uapi_layouts_match_linux_headers() {
        assert_eq!(size_of::<HlDebugArgs>(), 40);
        assert_eq!(align_of::<HlDebugArgs>(), 8);
        assert_eq!(offset_of!(HlDebugArgs, input_ptr), 0);
        assert_eq!(offset_of!(HlDebugArgs, output_ptr), 8);
        assert_eq!(offset_of!(HlDebugArgs, input_size), 16);
        assert_eq!(offset_of!(HlDebugArgs, output_size), 20);
        assert_eq!(offset_of!(HlDebugArgs, op), 24);
        assert_eq!(offset_of!(HlDebugArgs, reg_idx), 28);
        assert_eq!(offset_of!(HlDebugArgs, enable), 32);
        assert_eq!(offset_of!(HlDebugArgs, ctx_id), 36);

        assert_eq!(size_of::<HlDebugParamsEtr>(), 24);
        assert_eq!(align_of::<HlDebugParamsEtr>(), 8);
        assert_eq!(offset_of!(HlDebugParamsEtr, buffer_address), 0);
        assert_eq!(offset_of!(HlDebugParamsEtr, buffer_size), 8);
        assert_eq!(offset_of!(HlDebugParamsEtr, sink_mode), 16);
        assert_eq!(offset_of!(HlDebugParamsEtr, pad), 20);

        assert_eq!(size_of::<HlDebugParamsEtf>(), 24);
        assert_eq!(size_of::<HlDebugParamsStm>(), 24);
        assert_eq!(offset_of!(HlDebugParamsStm, he_mask), 0);
        assert_eq!(offset_of!(HlDebugParamsStm, sp_mask), 8);
        assert_eq!(offset_of!(HlDebugParamsStm, id), 16);
        assert_eq!(offset_of!(HlDebugParamsStm, frequency), 20);

        // Verify DRM_IOWR(0x40 + 5, 40): dir=3, size=40, type='d'(0x64), nr=0x45
        let expected_ioctl = (3u64 << 30) | (40u64 << 16) | (0x64u64 << 8) | 0x45u64;
        assert_eq!(DRM_IOCTL_HL_DEBUG, expected_ioctl);
    }

    #[test]
    fn etr_written_bytes_bounds_and_alignment() {
        let base = 0x1001_0000_0000_0000u64;
        let cap = 262_144u64;
        assert_eq!(etr_written_bytes(base, base, cap), Ok(0));
        assert_eq!(etr_written_bytes(base, base + 4096, cap), Ok(4096));
        assert!(etr_written_bytes(base, base - 16, cap).is_err());
        assert!(etr_written_bytes(base, base + cap, cap).is_err());
        assert!(etr_written_bytes(base, base + 12, cap).is_err());
        assert!(etr_written_bytes(base, base + 16, 0).is_err());
    }

    #[test]
    fn default_compute_config_has_unique_trace_ids() {
        let cfg = CoreSightConfig::compute_mme_tpc_edma().unwrap();
        assert_eq!(cfg.sources.len(), 7);
        let mut ids = std::collections::BTreeSet::new();
        for s in &cfg.sources {
            assert!(ids.insert(s.trace_id));
            assert_ne!(s.he_mask(), 0);
            assert_eq!(s.sp_mask(), 0);
        }
    }
}
