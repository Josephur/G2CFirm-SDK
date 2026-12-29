// SPDX-License-Identifier: MIT OR Apache-2.0
//! The size of a session: limits, private storage and what an open requests.
//!
//! Pure arithmetic on caller input. Every open, the offline
//! [DagReservation](super::DagReservation) and the resident state take their
//! sizes from here. Free space and contiguity are only known on a device.

use super::Result;
use crate::tpc::H6_BYTES;
use g2cf_proto::mme_indirect::G2CF_HBM_WINDOW_SIZE;

pub(super) const PAGE: u64 = 4096;
pub(super) const SETUP_PAGES: u64 = 2;
pub(super) const COMPACT_SETUP_PAGES: u64 = 3;

// Host-side capacity only. The ARCs see one immutable run table at a time.
pub(super) const COMPACT_TABLE_PAGES: usize = 128;
pub(super) const COMPACT_TABLE_BYTES: u64 = COMPACT_TABLE_PAGES as u64 * PAGE;
pub(super) const COMPACT_ROUTE_BYTES: u64 = 1 << 20;
pub(super) const COMPACT_WINDOW_NEED: u64 = COMPACT_TABLE_BYTES + COMPACT_ROUTE_BYTES;
/// Two full window needs guarantee a contiguous 256 MiB-boundary-free
/// `[table_pool, route_arena]` slice for any 4 KiB-aligned `global_hbm` base.
pub(super) const COMPACT_RESERVE_BYTES: u64 = 2 * COMPACT_WINDOW_NEED;

/// Architectural size of the Gaudi 2 user HBM VA aperture
/// (`0x1001_6000_0000_0000..0x1001_6100_0000_0000`, 1 TiB).
pub const HBM_APERTURE_BYTES: u64 = 1u64 << 40;
/// Minimum caller-selected global HBM data capacity (1 MiB).
pub const MIN_HBM_BYTES: u64 = 1 << 20;
/// Maximum caller-selected global HBM data capacity permitted offline
/// (the 1 TiB user HBM VA aperture minus the private H6 reservation).
/// Live [`DagSession::open`](super::DagSession::open) additionally checks against the card's actual
/// free `global_hbm` pool capacity and fails closed on over-capacity requests.
pub const MAX_HBM_BYTES: u64 = HBM_APERTURE_BYTES - H6_BYTES;
/// Minimum caller-selected shared HBM command/code capacity (256 KiB).
pub const MIN_SHARED_BYTES: u64 = 256 << 10;
/// Shared HBM command/code size accepted by every session, stock or Compact.
/// Each kind has a larger limit of its own, [MAX_STOCK_SHARED_BYTES] and
/// [MAX_COMPACT_SHARED_BYTES].
pub const MAX_SHARED_BYTES: u64 = 64 << 20;
/// Stock MME command/code limit. Request more than [MAX_SHARED_BYTES] only
/// when needed. This requires a larger contiguous allocation in `hbm_shared`
/// and leaves less space for other users of that pool. The default is 1 MiB.
/// The measured 128 MiB stock allocation includes the two private setup pages.
///
/// This is the whole `hbm_shared` pool of the default SCAL 1.24.2
/// configuration, which `full-sram.json` and `stock-sram.json` keep. It is
/// not a hardware limit. See [MAX_STOCK_WIDE_SHARED_BYTES] for more.
pub const MAX_STOCK_SHARED_BYTES: u64 = (128 << 20) - SETUP_PAGES * PAGE;
/// Largest stock MME command/code arena, 224 MiB with the two setup pages.
///
/// ARCs reach shared HBM through one 256 MiB window (region 5,
/// `0x5000_0000..0x6000_0000`). SCAL places its 32 MiB `hbm_binary` pool at
/// the start of that window and `hbm_shared` directly after it, so 224 MiB is
/// all that remains. A 256 MiB arena cannot be addressed.
///
/// Sizes above [MAX_STOCK_SHARED_BYTES] need `SCAL_CFG_OVERRIDE_PATH` to
/// select `full-sram-wide.json` for [DagSession::open](super::DagSession::open)
/// and its variants, or `stock-sram-wide.json` for
/// [DagSession::open_stock_sram](super::DagSession::open_stock_sram) and its variants.
/// They raise the pool to 224 MiB and are otherwise identical. They stay
/// optional because every session then has 96 MiB less `global_hbm`, whatever
/// arena it requests. Compact images have a wide override of their own, see
/// [MAX_COMPACT_WIDE_SHARED_BYTES].
pub const MAX_STOCK_WIDE_SHARED_BYTES: u64 = (224 << 20) - SETUP_PAGES * PAGE;
/// Compact, Reports and SRAM B MME command/code limit, one page below the
/// stock limit for a third private setup page. The whole allocation is again
/// 128 MiB, all of the `hbm_shared` pool in the pinned SCAL configurations.
///
/// The pool sets this limit, not the firmware. The MME ARCs reach commands
/// through their 256 MiB HBM1 window (region 5, `0x5000_0000..0x6000_0000`)
/// and use full 32-bit addresses in it. Only the run tables and route words
/// use the separate HBM2 window. See [MAX_COMPACT_WIDE_SHARED_BYTES] for more.
pub const MAX_COMPACT_SHARED_BYTES: u64 = (128 << 20) - COMPACT_SETUP_PAGES * PAGE;
/// Largest Compact, Reports and SRAM B MME command/code arena, 224 MiB with
/// the three setup pages.
///
/// As for [MAX_STOCK_WIDE_SHARED_BYTES], this is all of region 5 behind the
/// 32 MiB `hbm_binary` pool. Nothing else limits it. The firmware keeps full
/// 32-bit command addresses up to the end of the region at `0x6000_0000`. The
/// HBM2 window of the run tables and route words starts there, and those are
/// in `global_hbm`, so their capacity does not grow with this arena.
///
/// Sizes above [MAX_COMPACT_SHARED_BYTES] need `SCAL_CFG_OVERRIDE_PATH` to
/// select `mme-sram-wide.json`, which all three images accept. A deployment
/// for [crate::runtime::custom::open_dag] selects the same pool with
/// [crate::firmware::Overrides::set_wide_shared]. Both stay optional because
/// every session then has 96 MiB less `global_hbm`, whatever arena it requests.
pub const MAX_COMPACT_WIDE_SHARED_BYTES: u64 = (224 << 20) - COMPACT_SETUP_PAGES * PAGE;

/// What a session keeps for itself. It depends on the MME layout alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::runtime) enum Storage {
    Stock,
    Compact,
}

impl Storage {
    pub(in crate::runtime) const fn new(compact: bool) -> Self {
        if compact { Self::Compact } else { Self::Stock }
    }

    /// Run tables and route words, with the window boundary reserve.
    pub(super) const fn reserve_bytes(self) -> u64 {
        match self {
            Self::Stock => 0,
            Self::Compact => COMPACT_RESERVE_BYTES,
        }
    }

    /// The whole private allocation in `global_hbm`.
    pub(super) const fn private_bytes(self) -> u64 {
        H6_BYTES + self.reserve_bytes()
    }

    /// Largest caller data capacity beside the private allocation.
    pub(super) const fn data_limit(self) -> u64 {
        HBM_APERTURE_BYTES - self.private_bytes()
    }

    /// Private pages in front of the command arena in `hbm_shared`.
    pub(super) const fn setup_bytes(self) -> u64 {
        match self {
            Self::Stock => SETUP_PAGES * PAGE,
            Self::Compact => COMPACT_SETUP_PAGES * PAGE,
        }
    }

    /// Largest command arena in the default pool or behind a wide override.
    pub(in crate::runtime) const fn shared_limit(self, wide: bool) -> u64 {
        match (self, wide) {
            (Self::Stock, false) => MAX_STOCK_SHARED_BYTES,
            (Self::Stock, true) => MAX_STOCK_WIDE_SHARED_BYTES,
            (Self::Compact, false) => MAX_COMPACT_SHARED_BYTES,
            (Self::Compact, true) => MAX_COMPACT_WIDE_SHARED_BYTES,
        }
    }

    /// Keep the private storage of a segmented Compact session (H6, tables
    /// and routes) in one HBM2 window. Everything else is page aligned.
    pub(super) const fn alignment(self, segmented: bool) -> u64 {
        match self {
            Self::Compact if segmented => self.private_bytes().next_power_of_two(),
            _ => PAGE,
        }
    }
}

const _: () = {
    let align = Storage::Compact.alignment(true);
    assert!(align >= Storage::Compact.private_bytes() && align <= G2CF_HBM_WINDOW_SIZE as u64);
};

/// Caller-selected pool capacities for a persistent [`DagSession`](super::DagSession).
///
/// `hbm_bytes` sizes the caller-accessible global HBM data arena; the session
/// reserves private 4 KiB-aligned H6 coefficient storage separately so user
/// transfers can never access it. `shared_bytes` sizes the shared HBM pool for
/// staged TPC kernel code windows and prepared DAG command pages; private
/// setup and register-readback pages are reserved separately. Stock MME
/// sessions accept up to [MAX_STOCK_SHARED_BYTES], including when only the
/// NIC image changes. Compact, Reports and SRAM B sessions accept up to
/// [MAX_COMPACT_SHARED_BYTES]. A wide SCAL override raises both limits, see
/// [MAX_STOCK_WIDE_SHARED_BYTES] and [MAX_COMPACT_WIDE_SHARED_BYTES].
/// The SCAL pool must have room for the entire
/// allocation including setup, in one contiguous piece inside ARC region 5.
/// Other users of `hbm_shared` lose whatever a session takes.
///
/// To choose a size before opening, add up
/// [Dag::command_pages_upper_bound](crate::packets::dag::Dag::command_pages_upper_bound)
/// over the programs that will coexist and pass the total to
/// [CommandFootprint::shared_bytes](super::CommandFootprint::shared_bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DagConfig {
    pub hbm_bytes: u64,
    pub shared_bytes: u64,
}

impl Default for DagConfig {
    fn default() -> Self {
        Self {
            hbm_bytes: 32 << 20,
            shared_bytes: 1 << 20,
        }
    }
}

impl DagConfig {
    /// Validate alignment and stock MME capacity bounds offline. For a
    /// Compact, Reports or SRAM B MME use [Self::validate_compact].
    pub fn validate(self) -> Result<Self> {
        self.check(Storage::Stock, MAX_STOCK_SHARED_BYTES)
    }

    /// Like [Self::validate] with the [MAX_STOCK_WIDE_SHARED_BYTES] limit of
    /// the wide SCAL overrides. This does not check which one is selected.
    pub fn validate_wide(self) -> Result<Self> {
        self.check(Storage::Stock, MAX_STOCK_WIDE_SHARED_BYTES)
    }

    /// Check the Compact shared limit, [MAX_COMPACT_SHARED_BYTES], and the
    /// private HBM reserve.
    pub fn validate_compact(self) -> Result<Self> {
        self.check(Storage::Compact, MAX_COMPACT_SHARED_BYTES)
    }

    /// Like [Self::validate_compact] with the [MAX_COMPACT_WIDE_SHARED_BYTES]
    /// limit of the wide SCAL override. This does not check which override is
    /// selected. Opening does, before the device opens.
    pub fn validate_compact_wide(self) -> Result<Self> {
        self.check(Storage::Compact, MAX_COMPACT_WIDE_SHARED_BYTES)
    }

    /// The order of the checks is the order in which callers see refusals.
    /// Once they pass, data and private storage fit the aperture together,
    /// and so do the arena and its setup pages in the pool.
    pub(super) fn check(self, storage: Storage, shared_limit: u64) -> Result<Self> {
        if self.hbm_bytes < MIN_HBM_BYTES
            || self.hbm_bytes > MAX_HBM_BYTES
            || !self.hbm_bytes.is_multiple_of(PAGE)
        {
            return Err(format!(
                "invalid HBM data capacity {} (must be 4 KiB aligned in {}..={})",
                self.hbm_bytes, MIN_HBM_BYTES, MAX_HBM_BYTES
            )
            .into());
        }
        if self.shared_bytes < MIN_SHARED_BYTES
            || self.shared_bytes > shared_limit
            || !self.shared_bytes.is_multiple_of(PAGE)
        {
            return Err(format!(
                "invalid shared HBM capacity {} (must be 4 KiB aligned in {}..={})",
                self.shared_bytes, MIN_SHARED_BYTES, shared_limit
            )
            .into());
        }
        // Stock storage fits beside the largest data capacity by definition.
        if self.hbm_bytes > storage.data_limit() {
            return Err("compact HBM capacity exceeds aperture".into());
        }
        Ok(self)
    }
}

// Inspecting a candidate only needs the count. Materialize the vector when
// preparing a real session, even for a million minimum-size segments.
#[derive(Debug)]
pub(super) struct SegmentPlan {
    bytes: u64,
    limit: u64,
    count: usize,
}

impl SegmentPlan {
    pub(super) fn new(total_bytes: u64, max_segment_bytes: u64) -> Result<Self> {
        if !(MIN_HBM_BYTES..=MAX_HBM_BYTES).contains(&total_bytes)
            || !total_bytes.is_multiple_of(PAGE)
        {
            return Err(format!(
                "invalid HBM data capacity {total_bytes} (must be 4 KiB aligned in {MIN_HBM_BYTES}..={MAX_HBM_BYTES})"
            )
            .into());
        }
        if !(MIN_HBM_BYTES..=MAX_HBM_BYTES).contains(&max_segment_bytes)
            || !max_segment_bytes.is_multiple_of(PAGE)
        {
            return Err(format!(
                "invalid HBM segment size cap {max_segment_bytes} (must be 4 KiB aligned in {MIN_HBM_BYTES}..={MAX_HBM_BYTES})"
            )
            .into());
        }
        let count = total_bytes.div_ceil(max_segment_bytes);
        Ok(Self {
            bytes: total_bytes,
            limit: max_segment_bytes,
            count: usize::try_from(count).map_err(|_| "too many segments")?,
        })
    }

    pub(super) fn sizes(self) -> Vec<u64> {
        let mut segments = Vec::with_capacity(self.count);
        let mut remaining = self.bytes;
        while remaining > 0 {
            let seg = remaining.min(self.limit);
            segments.push(seg);
            remaining -= seg;
        }
        segments
    }
}
