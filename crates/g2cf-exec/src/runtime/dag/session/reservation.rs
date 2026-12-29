// SPDX-License-Identifier: MIT OR Apache-2.0
//! Account for both pools before opening a DAG session.

use super::*;

/// Command pool and private storage used by a session. Reports and SRAM B
/// have the same limits as Compact. A wide pool requires an explicit override.
///
/// These are the limits of an ordinary session. An exchange session also takes
/// 24 MiB of commands, 8 or 16 MiB of tables and its lease, so it can refuse
/// an arena accepted here. A planned open picks its shared size on the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DagProfile {
    Stock,
    StockWide,
    Compact,
    CompactWide,
}

/// Requirements of a single candidate, in bytes. The two pools are separate.
/// `need` already includes all the other fields. Never add them to it again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DagReservation {
    /// Caller-selected global storage, including any caller-owned tables.
    pub data: u64,
    /// Private H6 storage in global HBM.
    pub coefficients: u64,
    /// Private table and route storage, including the window boundary reserve.
    pub compact: u64,
    /// Worst-case additional loss aligning private global storage.
    pub alignment: u64,
    /// Caller-selected command and code storage, including code alignment.
    pub commands: u64,
    /// Private setup and register-readback space in the shared pool.
    pub setup: u64,
    /// Total demand on each pool, before any live availability check.
    pub need: PoolFree,
}

/// Limits of a [DagProfile], in bytes. These are capacities of the pinned
/// configurations, not free space on a card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct DagLimits {
    /// Largest [DagConfig::hbm_bytes].
    pub data: u64,
    /// Largest [DagConfig::shared_bytes].
    pub commands: u64,
    /// User HBM aperture. It bounds data and private storage. The alignment
    /// reserve counts against free `global_hbm` only.
    pub global_hbm: u64,
    /// Whole `hbm_shared` pool, including the private setup pages.
    pub hbm_shared: u64,
}

/// A [DagReservation] with the contents of the command arena and the limits
/// that apply. `commands + code + code_alignment + spare` is always
/// `reservation.commands`. Never add them to the reservation again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct DagBreakdown {
    /// Demand on both pools.
    pub reservation: DagReservation,
    /// Pages of the prepared commands.
    pub commands: u64,
    /// Kernel windows, each counted once.
    pub code: u64,
    /// Worst-case loss aligning the first kernel window.
    pub code_alignment: u64,
    /// Rest of the arena, which the caller asked for or the smallest arena
    /// [MIN_SHARED_BYTES] includes.
    pub spare: u64,
    /// Limits of the profile.
    pub limits: DagLimits,
}

impl DagProfile {
    /// Limits that [DagCandidate::reservation] enforces for this profile.
    pub const fn limits(self) -> DagLimits {
        let (storage, wide) = self.storage();
        let commands = storage.shared_limit(wide);
        DagLimits {
            data: storage.data_limit(),
            commands,
            global_hbm: HBM_APERTURE_BYTES,
            hbm_shared: commands + storage.setup_bytes(),
        }
    }

    /// The private layout, and whether the wide command pool is configured.
    const fn storage(self) -> (Storage, bool) {
        match self {
            Self::Stock => (Storage::Stock, false),
            Self::StockWide => (Storage::Stock, true),
            Self::Compact => (Storage::Compact, false),
            Self::CompactWide => (Storage::Compact, true),
        }
    }
}

impl DagCandidate {
    /// Compute the same pool requirements as session selection, offline.
    /// An explicit pool profile also checks its configured limit. This does
    /// not authenticate images, select an override or guarantee contiguity.
    ///
    /// ```
    /// use g2cf_exec::runtime::dag::{CommandFootprint, DagCandidate, DagConfig, DagProfile};
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let code = CommandFootprint { command_pages: 96, kernel_windows: 2 };
    /// let config = DagConfig { hbm_bytes: 8 << 20, shared_bytes: code.shared_bytes()? };
    /// let r = DagCandidate::from(config).reservation(DagProfile::Stock)?;
    /// assert_eq!(r.need.hbm_shared, config.shared_bytes + r.setup);
    /// assert_eq!(r.need.global_hbm, config.hbm_bytes + r.coefficients);
    /// # Ok(())
    /// # }
    /// ```
    pub fn reservation(self, profile: DagProfile) -> Result<DagReservation> {
        // The live candidate chooser accepts wide offers even on a smaller
        // pool, then tests measured space. Enforce the named pool here too.
        let (storage, wide) = profile.storage();
        let (reservation, _) = self.budget(storage, storage.shared_limit(wide))?;
        Ok(reservation)
    }

    /// Like [Self::reservation], and check that `resident` fits the command
    /// arena of this candidate at any page-aligned base. `resident` holds the
    /// programs and kernel windows that will coexist. Exchange sessions and
    /// planned opens differ, see [DagProfile].
    ///
    /// ```
    /// use g2cf_exec::runtime::dag::{CommandFootprint, DagCandidate, DagConfig, DagProfile};
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let resident = CommandFootprint { command_pages: 96, kernel_windows: 2 };
    /// let config = DagConfig { hbm_bytes: 8 << 20, shared_bytes: 1 << 20 };
    /// let b = DagCandidate::from(config).breakdown(DagProfile::Compact, resident)?;
    /// assert_eq!(b.commands + b.code + b.code_alignment + b.spare, config.shared_bytes);
    /// assert!(b.reservation.need.hbm_shared <= b.limits.hbm_shared);
    /// # Ok(())
    /// # }
    /// ```
    pub fn breakdown(
        self,
        profile: DagProfile,
        resident: CommandFootprint,
    ) -> Result<DagBreakdown> {
        let reservation = self.reservation(profile)?;
        let parts = resident.parts()?;
        let arena = reservation.commands;
        let spare = arena.checked_sub(parts.total).ok_or_else(|| {
            format!(
                "resident programs need {} bytes of a {arena} byte command arena",
                parts.total
            )
        })?;
        Ok(DagBreakdown {
            reservation,
            commands: parts.commands,
            code: parts.code,
            code_alignment: parts.alignment,
            spare,
            limits: profile.limits(),
        })
    }

    /// The one place that sizes a session. [Self::reservation] reports the
    /// result. Every open starts from it, and [DagProfile] names the two kinds
    /// that then allocate something else.
    pub(super) fn budget(
        self,
        storage: Storage,
        shared_limit: u64,
    ) -> Result<(DagReservation, Option<SegmentPlan>)> {
        let config = self.config.check(storage, shared_limit)?;
        let segments = self
            .max_segment_bytes
            .map(|limit| SegmentPlan::new(config.hbm_bytes, limit))
            .transpose()?;
        // SCAL reports free bytes without alignment losses. On HL-225 an
        // exact fit failed for a segmented Compact session, which aligns its
        // private storage to 4 MiB, so charge the worst page-aligned base.
        let alignment = storage.alignment(segments.is_some()) - PAGE;
        // The check bounds data and private storage by the aperture and the
        // arena by its pool, so none of these sums can overflow.
        let reservation = DagReservation {
            data: config.hbm_bytes,
            coefficients: H6_BYTES,
            compact: storage.reserve_bytes(),
            alignment,
            commands: config.shared_bytes,
            setup: storage.setup_bytes(),
            need: PoolFree {
                global_hbm: config.hbm_bytes + storage.private_bytes() + alignment,
                hbm_shared: config.shared_bytes + storage.setup_bytes(),
            },
        };
        Ok((reservation, segments))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_pool_charges_its_private_storage_exactly_once() {
        use DagProfile::*;
        let data = 18 << 20;
        for (profile, compact, pool) in [
            (Stock, false, 128 << 20),
            (StockWide, false, 224 << 20),
            (Compact, true, 128 << 20),
            (CompactWide, true, 224 << 20),
        ] {
            let setup = if compact { 3 * PAGE } else { 2 * PAGE };
            for max_segment_bytes in [None, Some(4 << 20)] {
                // One alignment loss for all code windows, even when full.
                let make = |extra| {
                    let commands = CommandFootprint {
                        command_pages: ((pool - setup) / PAGE) as usize - (3 * 16 + 15) + extra,
                        kernel_windows: 3,
                    };
                    DagCandidate {
                        config: DagConfig {
                            hbm_bytes: data,
                            shared_bytes: commands.shared_bytes().unwrap(),
                        },
                        max_segment_bytes,
                    }
                };
                let r = make(0).reservation(profile).unwrap();
                assert_eq!(r.data, data);
                assert_eq!(r.coefficients, 819_200);
                assert_eq!(r.compact, if compact { 3 << 20 } else { 0 });
                let aligned = compact && max_segment_bytes.is_some();
                assert_eq!(r.alignment, if aligned { (4 << 20) - PAGE } else { 0 });
                assert_eq!(r.setup, setup);
                assert_eq!(r.commands, pool - setup);
                assert_eq!(
                    r.need.global_hbm,
                    r.data + r.coefficients + r.compact + r.alignment
                );
                assert_eq!(r.need.hbm_shared, pool);
                assert!(make(1).reservation(profile).is_err());
            }
        }
    }

    #[test]
    fn bad_data_segment_or_code_is_refused_without_an_open() {
        // Checking the largest supported split must not allocate its vector.
        let segmented = DagCandidate {
            config: DagConfig {
                hbm_bytes: MAX_HBM_BYTES,
                ..DagConfig::default()
            },
            max_segment_bytes: Some(MIN_HBM_BYTES),
        };
        assert_eq!(
            segmented
                .reservation(DagProfile::Stock)
                .unwrap()
                .need
                .global_hbm,
            HBM_APERTURE_BYTES
        );
        let config = DagConfig::default();
        for data in [0, MIN_HBM_BYTES - PAGE, MIN_HBM_BYTES + 1, u64::MAX] {
            let bad = DagConfig {
                hbm_bytes: data,
                ..config
            };
            assert!(
                DagCandidate::from(bad)
                    .reservation(DagProfile::Stock)
                    .is_err()
            );
            let split = DagCandidate {
                config,
                max_segment_bytes: Some(data),
            };
            assert!(split.reservation(DagProfile::CompactWide).is_err());
        }
        let full = DagCandidate::from(DagConfig {
            hbm_bytes: MAX_HBM_BYTES,
            ..config
        });
        assert_eq!(
            full.reservation(DagProfile::Stock).unwrap().need.global_hbm,
            HBM_APERTURE_BYTES
        );
        assert!(full.reservation(DagProfile::Compact).is_err());
        let partial = DagConfig {
            shared_bytes: MIN_SHARED_BYTES + 1,
            ..config
        };
        assert!(
            DagCandidate::from(partial)
                .reservation(DagProfile::CompactWide)
                .is_err()
        );
    }
}
