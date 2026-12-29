// SPDX-License-Identifier: MIT OR Apache-2.0
//! Account for both pools before opening a DAG session.

use super::*;

/// Command pool and private storage used by a session. Reports and SRAM B
/// have the same limits as Compact. A wide pool requires an explicit override.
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
        let images = match profile {
            DagProfile::Stock => {
                self.config.validate()?;
                Images::Stock
            }
            DagProfile::StockWide => Images::Stock,
            DagProfile::Compact => {
                self.config.validate_compact()?;
                Images::DagCompactMme
            }
            DagProfile::CompactWide => Images::DagCompactMme,
        };
        self.budget(images).map(|(reservation, _)| reservation)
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
