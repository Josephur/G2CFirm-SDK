// SPDX-License-Identifier: MIT OR Apache-2.0
//! Strict STPv2 subset. Arm IHI 0054B §4.2.3, DDI 0528B §2.4, §2.8, §2.12
//! and OpenCSD's STPv2 packet processor (`trc_pkt_proc_stm.cpp`).
//! No scan past errors or lost sync.
//!
//! Within each ATB byte, bits `[3:0]` are the first protocol nibble and
//! bits `[7:4]` are the second. All multi-nibble protocol values and data
//! payloads (`M8`, `C8`, `C16`, `FREQ`, `TS`, `D8`–`D64`) arrive most
//! significant nibble first (Arm DDI 0528B §2.12, Table 2-6).
use super::{Payload, Result};

struct Nibbles<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Nibbles<'_> {
    fn nibble(&mut self) -> Result<u8> {
        let v = self
            .bytes
            .get(self.at / 2)
            .ok_or("truncated STPv2 packet")?;
        let n = (v >> (4 * (self.at & 1))) & 15;
        self.at += 1;
        Ok(n)
    }

    // Within each byte the low nibble is first. Within every multi-nibble
    // protocol value and data payload (`M8`, `C8`, `C16`, `FREQ`, `TS`,
    // `D8`–`D64`) the most significant nibble is first (Arm DDI 0528B §2.12).
    fn value(&mut self, n: u8) -> Result<u64> {
        let mut value = 0;
        for _ in 0..n {
            value = value << 4 | u64::from(self.nibble()?);
        }
        Ok(value)
    }

    fn sync(&mut self, hz: u64) -> Result<()> {
        for _ in 0..21 {
            if self.nibble()? != 15 {
                return Err("missing STPv2 alignment");
            }
        }
        if self.nibble()? != 0 || self.value(4)? != 0xf003 || self.value(3)? != 0xf08 {
            return Err("expected STPv2 natural binary VERSION and FREQ");
        }
        if self.value(8)? != hz {
            return Err("STPv2 frequency disagrees with calibrated source");
        }
        Ok(())
    }

    fn timestamp(&mut self, previous: Option<u64>, bits: u8) -> Result<u64> {
        let n = match self.nibble()? {
            13 => 14,
            14 => 16,
            15 => return Err("invalid STPv2 timestamp length"),
            n => n,
        };
        let value = self.value(n)?;
        if n == 16 {
            return Ok(value);
        }
        let prior = match previous {
            Some(previous) => previous,
            None if 4 * n >= bits => 0,
            None => return Err("incomplete timestamp after synchronization"),
        };
        Ok((prior & (u64::MAX << (4 * n))) | value)
    }
}

#[derive(Clone, Copy)]
pub(super) struct Profile {
    pub master: Option<u8>, // None selects hardware events, master 0x80.
    pub ports: [u8; 2],
    pub bits: u8,
    pub hz: u64,
}

impl Profile {
    fn port(&self, channel: u16, marked: bool, data: Payload) -> Result<(u8, Option<Payload>)> {
        if self.master.is_some() {
            // Extended stimulus port numbers are channel numbers. Preserve
            // payloads verbatim. No implied kernel or dispatch tags.
            let p = u8::try_from(channel).map_err(|_| "unsupported stimulus port")?;
            return Ok((p, Some(data)));
        }
        if channel >= 8 {
            return Err("invalid hardware event channel");
        }
        let event = if marked {
            if data.bits > 8 {
                return Err("invalid marked hardware event width");
            }
            data.value as u16
        } else {
            // A multi-bit assertion cannot resolve two distinct, positive
            // endpoints for this one-pair profile. Never choose one bit.
            if !data.value.is_power_of_two() {
                return Err("empty, simultaneous or merged hardware assertion");
            }
            channel * 32 + data.value.trailing_zeros() as u16
        };
        Ok((
            u8::try_from(event).map_err(|_| "hardware event outside profile")?,
            None,
        ))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Pending {
    None,
    Master,
    Channel,
}

/// Require timestamped data itself and an explicit `M8` master selection
/// after initial alignment and after every `ASYNC` resynchronization, even
/// when `profile.master == Some(0)`. A delayed `FLAG_TS` only gives an
/// approximation. Master/global errors, stale or unconsumed selections, and
/// trailing partial packets fail.
pub(super) fn decode(
    bytes: &[u8],
    profile: Profile,
    mut observe: impl FnMut(bool, u64, Option<Payload>) -> Result<()>,
) -> Result<()> {
    let mut wire = Nibbles { bytes, at: 0 };
    let expected = profile.master.unwrap_or(0x80);
    let mut master: Option<u8> = None;
    let mut channel: u16 = 0;
    let mut pending = Pending::None;
    let mut previous = None;
    wire.sync(profile.hz)?;
    while wire.at / 2 < bytes.len() {
        let packet = match wire.nibble()? {
            15 => 0xf0 | wire.nibble()?,
            n => n,
        };
        let (width, marked) = match packet {
            0 => continue, // NULL
            1 => {
                if pending != Pending::None {
                    return Err("dangling STPv2 selection before master");
                }
                let id = wire.value(2)? as u8;
                if id != expected {
                    return Err("unowned STM master");
                }
                master = Some(id);
                channel = 0;
                pending = Pending::Master;
                continue;
            }
            2 | 0xf2 => return Err("STPv2 master or global error"),
            3 => {
                if master != Some(expected) {
                    return Err("STPv2 channel selection without active master");
                }
                if pending == Pending::Channel {
                    return Err("dangling STPv2 channel selection");
                }
                channel = (channel & 0xff00) | wire.value(2)? as u16;
                pending = Pending::Channel;
                continue;
            }
            0xf3 => {
                if master != Some(expected) {
                    return Err("STPv2 channel selection without active master");
                }
                if pending == Pending::Channel {
                    return Err("dangling STPv2 channel selection");
                }
                channel = wire.value(4)? as u16;
                pending = Pending::Channel;
                continue;
            }
            0xff => {
                if pending != Pending::None {
                    return Err("dangling STPv2 selection before alignment");
                }
                wire.at -= 2;
                wire.sync(profile.hz)?;
                master = None;
                channel = 0;
                previous = None;
                continue;
            }
            8..=11 => (8 << (packet - 8), true), // D8/16/32/64MTS
            13 => (4, true),                     // D4MTS
            0xf4..=0xf7 => (8 << (packet - 0xf4), false), // D8/16/32/64TS
            0xfc => (4, false),                  // D4TS
            _ => return Err("unsupported, approximate or unstamped STPv2 packet"),
        };
        if master != Some(expected) {
            return Err("STPv2 data without active master");
        }
        let payload = Payload {
            bits: width,
            value: wire.value(width / 4)?,
            marked,
        };
        let (port, payload) = profile.port(channel, marked, payload)?;
        if !profile.ports.contains(&port) {
            return Err("unexpected event outside enabled pair");
        }
        let raw = wire.timestamp(previous, profile.bits)?;
        observe(port == profile.ports[0], raw, payload)?;
        pending = Pending::None;
        previous = Some(raw);
    }
    if pending != Pending::None {
        return Err("dangling STPv2 selection at end of stream");
    }
    Ok(())
}
