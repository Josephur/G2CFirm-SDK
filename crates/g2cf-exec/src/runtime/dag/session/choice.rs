// SPDX-License-Identifier: MIT OR Apache-2.0
//! Choose one of several complete session sizes from the measured free pools,
//! after the only device open and before any session allocation.

use super::*;

/// One complete session size to offer to [DagSession::open_choosing].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DagCandidate {
    /// Caller HBM and shared command/code capacities.
    pub config: DagConfig,
    /// Split `config.hbm_bytes` into segments of at most this many bytes, as
    /// for [DagSession::open_segmented]. `None` prefers one contiguous
    /// segment, as for [DagSession::open].
    pub max_segment_bytes: Option<u64>,
}

impl From<DagConfig> for DagCandidate {
    fn from(config: DagConfig) -> Self {
        Self {
            config,
            max_segment_bytes: None,
        }
    }
}

/// Free bytes SCAL reported for the two device pools of a [`DagSession`],
/// read once after the device opened and before the session allocated anything.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolFree {
    /// Free `global_hbm`: caller data plus the private session storage.
    pub global_hbm: u64,
    /// Free `hbm_shared`: commands and code plus the private setup pages.
    pub hbm_shared: u64,
}

/// A validated candidate with its private storage included.
#[derive(Debug)]
pub(in crate::runtime) struct Request {
    pub private_bytes: u64,
    pub hbm_bytes: u64,
    pub segments: Option<Vec<u64>>,
    /// Entire allocation from each pool, including `padding`.
    pub need: PoolFree,
    /// Most `global_hbm` that aligning the private storage can lose.
    padding: u64,
}

impl DagCandidate {
    fn request(self, images: Images) -> Result<Request> {
        let (budget, segments) = self.budget(images)?;
        Ok(Request {
            private_bytes: budget.coefficients + budget.compact,
            hbm_bytes: budget.data,
            segments: segments.map(SegmentPlan::sizes),
            need: budget.need,
            padding: budget.alignment,
        })
    }

    pub(super) fn budget(self, images: Images) -> Result<(DagReservation, Option<SegmentPlan>)> {
        let compact = images.dag_mme().is_some();
        let config = self.config;
        let (total_hbm, hbm_shared) = if compact {
            (
                config.total_hbm_bytes_compact()?,
                config.total_shared_bytes_compact()?,
            )
        } else {
            let shared = config.total_shared_bytes()?;
            let total = config.hbm_bytes.checked_add(H6_BYTES);
            (total.ok_or("HBM capacity overflow")?, shared)
        };
        let segments = self
            .max_segment_bytes
            .map(|limit| SegmentPlan::new(config.hbm_bytes, limit))
            .transpose()?;
        // SCAL reports free bytes without alignment losses. On HL-225 an
        // exact fit failed for a segmented Compact session, which aligns its
        // private storage to 4 MiB, so charge the worst page-aligned base.
        let private_bytes = total_hbm - config.hbm_bytes;
        let align = Session::dag_private_alignment(images, private_bytes, segments.is_some())?;
        let padding = align - PAGE;
        let global_hbm = total_hbm
            .checked_add(padding)
            .ok_or("HBM capacity overflow")?;
        let reservation = DagReservation {
            data: config.hbm_bytes,
            coefficients: H6_BYTES,
            compact: private_bytes - H6_BYTES,
            alignment: padding,
            commands: config.shared_bytes,
            setup: hbm_shared - config.shared_bytes,
            need: PoolFree {
                global_hbm,
                hbm_shared,
            },
        };
        Ok((reservation, segments))
    }
}

impl PoolFree {
    fn holds(self, need: Self) -> bool {
        need.global_hbm <= self.global_hbm && need.hbm_shared <= self.hbm_shared
    }
}

/// Validate every candidate offline. A candidate that needs more than an
/// earlier one could never be chosen, so that order is a caller mistake.
fn requests(candidates: &[DagCandidate], images: Images) -> Result<Vec<Request>> {
    if candidates.is_empty() {
        return Err("no DAG session candidates".into());
    }
    let mut out: Vec<Request> = Vec::with_capacity(candidates.len());
    for (index, candidate) in candidates.iter().enumerate() {
        let request = candidate
            .request(images)
            .map_err(|e| format!("DAG session candidate {index}: {e}"))?;
        if let Some(first) = out
            .iter()
            .position(|r| r.need != request.need && request.need.holds(r.need))
        {
            return Err(format!(
                "DAG session candidate {index} needs more than candidate {first} and could never be chosen (order them largest first)"
            )
            .into());
        }
        out.push(request);
    }
    Ok(out)
}

/// Index of the first request that fits both pools.
pub(in crate::runtime) fn first_fit(requests: &[Request], free: PoolFree) -> Result<usize> {
    requests
        .iter()
        .position(|r| free.holds(r.need))
        .ok_or_else(|| {
            let needs: Vec<_> = requests
                .iter()
                .enumerate()
                .map(|(i, r)| {
                    format!(
                        "candidate {i} needs {} ({} user + {} private + {} alignment) and {}",
                        r.need.global_hbm,
                        r.hbm_bytes,
                        r.private_bytes,
                        r.padding,
                        r.need.hbm_shared
                    )
                })
                .collect();
            format!(
                "no DAG session candidate fits: free global_hbm {} bytes and hbm_shared {} bytes; {}",
                free.global_hbm,
                free.hbm_shared,
                needs.join(", ")
            )
            .into()
        })
}

impl DagSession {
    /// Like [Self::open], sized by the first of several complete candidates
    /// that fits the measured free pools. Order them by preference, largest
    /// first. Returns the session, the index of the chosen candidate and the
    /// free sizes that decided it.
    ///
    /// Every candidate is validated before the device opens. The device opens
    /// once. Free `global_hbm` and `hbm_shared` are then read once, before the
    /// session allocates anything, and only the chosen candidate is allocated.
    /// A candidate fits when both pools can hold its capacities plus the
    /// private storage of the session. A segmented Compact candidate also
    /// counts the padding, just under 4 MiB, that aligning that storage can
    /// lose. If none fits, the error lists the measured sizes and what each
    /// candidate needs.
    ///
    /// Shared capacities up to [MAX_STOCK_WIDE_SHARED_BYTES] may be offered
    /// under any stock override. Those above [MAX_STOCK_SHARED_BYTES] do not
    /// fit the default pool, so a smaller candidate is chosen there.
    ///
    /// Total free bytes cannot prove contiguity. A failed allocation of the chosen candidate is an error, as in
    /// [Self::open] and [Self::open_segmented]. No other candidate is tried.
    ///
    /// ```no_run
    /// use g2cf_exec::runtime::dag::{DagCandidate, DagConfig, DagSession};
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let sizes = [64_u64 << 30, 48 << 30, 32 << 30];
    /// let offers = sizes.map(|hbm_bytes| {
    ///     DagCandidate::from(DagConfig { hbm_bytes, ..DagConfig::default() })
    /// });
    /// let (session, chosen, free) = DagSession::open_choosing(&offers)?;
    /// assert_eq!(session.hbm_capacity(), sizes[chosen]);
    /// println!("candidate {chosen} of {} free bytes", free.global_hbm);
    /// # Ok(())
    /// # }
    /// ```
    pub fn open_choosing(candidates: &[DagCandidate]) -> Result<(Self, usize, PoolFree)> {
        Self::open_choosing_inner(candidates, Images::Stock)
    }

    /// Like [Self::open_choosing] for the image and limits of
    /// [Self::open_compact_mme_reports] and its segmented form. Capacities up
    /// to [MAX_COMPACT_WIDE_SHARED_BYTES] may be offered under either Compact
    /// override. On the default pool a smaller candidate is chosen.
    pub fn open_compact_mme_reports_choosing(
        candidates: &[DagCandidate],
    ) -> Result<(Self, usize, PoolFree)> {
        Self::open_choosing_inner(candidates, Images::DagCompactReports)
    }

    pub(in crate::runtime) fn open_choosing_inner(
        candidates: &[DagCandidate],
        images: Images,
    ) -> Result<(Self, usize, PoolFree)> {
        let requests = requests(candidates, images)?;
        let (acquired, index, free) = Session::acquire_dag_choosing(images, &requests)?;
        Ok((Self::from_acquired(acquired, images)?, index, free))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    fn offer(hbm_bytes: u64, shared_bytes: u64) -> DagCandidate {
        DagConfig {
            hbm_bytes,
            shared_bytes,
        }
        .into()
    }

    fn free(global_hbm: u64, hbm_shared: u64) -> PoolFree {
        PoolFree {
            global_hbm,
            hbm_shared,
        }
    }

    #[test]
    fn first_candidate_that_fits_both_pools_wins_at_exact_sizes() {
        let offers = [
            offer(94 * GIB, 64 << 20),
            offer(93 * GIB, 64 << 20),
            offer(93 * GIB, 32 << 20),
        ];
        for images in [Images::Stock, Images::DagCompactReports] {
            let compact = images.dag_mme().is_some();
            let r = requests(&offers, images).unwrap();
            let (private, setup) = if compact {
                (H6_BYTES + COMPACT_RESERVE_BYTES, COMPACT_SETUP_PAGES * PAGE)
            } else {
                (H6_BYTES, SETUP_PAGES * PAGE)
            };
            for (request, offer) in r.iter().zip(offers) {
                assert_eq!(request.private_bytes, private);
                assert_eq!(request.hbm_bytes, offer.config.hbm_bytes);
                assert_eq!(
                    request.need,
                    free(
                        offer.config.hbm_bytes + private,
                        offer.config.shared_bytes + setup
                    )
                );
            }
            let [a, b, c] = [r[0].need, r[1].need, r[2].need];
            assert_eq!(first_fit(&r, free(u64::MAX, u64::MAX)).unwrap(), 0);
            assert_eq!(first_fit(&r, a).unwrap(), 0);
            assert_eq!(
                first_fit(&r, free(a.global_hbm - 1, a.hbm_shared)).unwrap(),
                1
            );
            assert_eq!(first_fit(&r, b).unwrap(), 1);
            // Shared space alone can also rule out a candidate.
            assert_eq!(
                first_fit(&r, free(a.global_hbm, a.hbm_shared - 1)).unwrap(),
                2
            );
            assert_eq!(first_fit(&r, c).unwrap(), 2);
            for short in [
                free(c.global_hbm - 1, u64::MAX),
                free(u64::MAX, c.hbm_shared - 1),
                free(0, 0),
            ] {
                let e = first_fit(&r, short).unwrap_err().to_string();
                assert!(e.contains(&format!(
                    "free global_hbm {} bytes and hbm_shared {} bytes",
                    short.global_hbm, short.hbm_shared
                )));
                for (i, request) in r.iter().enumerate() {
                    assert!(
                        e.contains(&format!("candidate {i} needs {}", request.need.global_hbm))
                    );
                }
            }
        }
    }

    #[test]
    fn wide_stock_candidates_fall_back_on_the_default_pool() {
        let sizes = [MAX_STOCK_WIDE_SHARED_BYTES, MAX_STOCK_SHARED_BYTES];
        let offers = sizes.map(|shared| offer(8 << 20, shared));
        for images in [Images::Stock, Images::StockSram] {
            let r = requests(&offers, images).unwrap();
            for (pool, chosen) in [(256, 0), (224, 0), (223, 1), (128, 1)] {
                assert_eq!(first_fit(&r, free(u64::MAX, pool << 20)).unwrap(), chosen);
            }
            assert!(first_fit(&r, free(u64::MAX, (128 << 20) - PAGE)).is_err());
            let past = offer(8 << 20, MAX_STOCK_WIDE_SHARED_BYTES + PAGE);
            assert!(requests(&[past], images).is_err());
        }
        assert!(requests(&offers, Images::DagCompactReports).is_err());
    }

    #[test]
    fn wide_compact_candidates_fall_back_on_the_default_pool() {
        let sizes = [MAX_COMPACT_WIDE_SHARED_BYTES, MAX_COMPACT_SHARED_BYTES];
        let offers = sizes.map(|shared| offer(8 << 20, shared));
        for images in [
            Images::DagCompactMme,
            Images::DagCompactReports,
            Images::DagCompactSramB,
        ] {
            let r = requests(&offers, images).unwrap();
            for (pool, chosen) in [(256, 0), (224, 0), (223, 1), (128, 1)] {
                assert_eq!(first_fit(&r, free(u64::MAX, pool << 20)).unwrap(), chosen);
            }
            assert!(first_fit(&r, free(u64::MAX, (128 << 20) - PAGE)).is_err());
            let past = offer(8 << 20, MAX_COMPACT_WIDE_SHARED_BYTES + PAGE);
            assert!(requests(&[past], images).is_err());
        }
    }

    #[test]
    fn segment_caps_belong_to_their_candidate() {
        let capped = DagCandidate {
            max_segment_bytes: Some(4 << 20),
            ..offer(10 << 20, 1 << 20)
        };
        let r = requests(
            &[offer(16 << 20, 1 << 20), capped],
            Images::DagCompactReports,
        )
        .unwrap();
        assert_eq!(r[0].segments, None);
        assert_eq!(
            r[1].segments.as_deref(),
            Some(&[4 << 20, 4 << 20, 2 << 20][..])
        );
        // The same size again is harmless. The earlier one always wins.
        let r = requests(&[capped, capped], Images::DagCompactReports).unwrap();
        assert_eq!(first_fit(&r, r[1].need).unwrap(), 0);
    }

    #[test]
    fn segmented_compact_charges_its_private_alignment() {
        let plain = offer(10 << 20, 1 << 20);
        let capped = DagCandidate {
            max_segment_bytes: Some(4 << 20),
            ..plain
        };
        let need = |c: DagCandidate, images| c.request(images).unwrap().need.global_hbm;
        for images in [Images::Stock, Images::StockSram] {
            assert_eq!(need(capped, images), need(plain, images));
        }
        for images in [
            Images::DagCompactMme,
            Images::DagCompactReports,
            Images::DagCompactSramB,
        ] {
            assert_eq!(need(capped, images), need(plain, images) + (4 << 20) - PAGE);
            // Losing any page-aligned part of the padding still leaves room.
            let r = requests(&[capped, plain], images).unwrap();
            let exact = r[0].need;
            assert_eq!(first_fit(&r, exact).unwrap(), 0);
            let short = free(exact.global_hbm - 1, exact.hbm_shared);
            assert_eq!(first_fit(&r, short).unwrap(), 1);
        }
    }

    #[test]
    fn bad_offers_are_refused_before_the_device_opens() {
        let good = offer(8 << 20, 1 << 20);
        let too_large = MAX_HBM_BYTES + PAGE;
        let bad_cap = DagCandidate {
            max_segment_bytes: Some(PAGE),
            ..good
        };
        let open = |offers: &[DagCandidate], images| {
            DagSession::open_choosing_inner(offers, images)
                .err()
                .unwrap()
                .to_string()
        };
        for images in [Images::Stock, Images::DagCompactReports] {
            assert_eq!(open(&[], images), "no DAG session candidates");
            for (hbm, shared) in [
                (0, 1 << 20),
                ((8 << 20) + 1, 1 << 20),
                (too_large, 1 << 20),
                (u64::MAX, 1 << 20),
                (u64::MAX - PAGE + 1, 1 << 20),
                (8 << 20, 0),
                (8 << 20, u64::MAX),
                (8 << 20, u64::MAX - PAGE + 1),
            ] {
                let bad = offer(hbm, shared);
                assert!(open(&[bad, good], images).starts_with("DAG session candidate 0: "));
                // An invalid later entry refuses even if the first would fit.
                assert!(open(&[good, bad], images).starts_with("DAG session candidate 1: "));
            }
            assert!(open(&[good, bad_cap], images).starts_with("DAG session candidate 1: "));
            for larger in [offer(9 << 20, 1 << 20), offer(8 << 20, 2 << 20)] {
                assert!(open(&[good, larger], images).contains("could never be chosen"));
            }
        }
        // The Compact reserve and third setup page apply only to Compact images.
        for only_stock in [
            offer(MAX_HBM_BYTES, 1 << 20),
            offer(8 << 20, MAX_STOCK_WIDE_SHARED_BYTES),
        ] {
            assert!(requests(&[only_stock], Images::Stock).is_ok());
            assert!(requests(&[only_stock], Images::DagCompactReports).is_err());
        }
    }
}
