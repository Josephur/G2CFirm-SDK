// SPDX-License-Identifier: MIT OR Apache-2.0
//! Size a fresh command arena from the programs that will coexist.

use super::*;

/// Simultaneously resident resources, excluding setup and alignment padding.
/// Count each staged code window once even if several graphs use it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CommandFootprint {
    /// Total 4 KiB pages of prepared commands.
    pub command_pages: usize,
    /// Number of 64 KiB kernel windows, including any separately staged copies.
    pub kernel_windows: usize,
}

impl CommandFootprint {
    /// Smallest legal [DagConfig::shared_bytes] that holds this footprint at
    /// any page-aligned pool base, for a stock or a Compact MME session.
    /// Check the config with [DagConfig::validate], [DagConfig::validate_wide],
    /// [DagConfig::validate_compact] or [DagConfig::validate_compact_wide],
    /// which apply the limit of each kind.
    ///
    /// ```
    /// use g2cf_exec::runtime::dag::{CommandFootprint, DagConfig};
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// // Page bounds from Dag::command_pages_upper_bound, one per program.
    /// let bounds = [9_000, 9_500, 1_200];
    /// let need = CommandFootprint { command_pages: bounds.iter().sum(), kernel_windows: 3 };
    /// let cfg = DagConfig { shared_bytes: need.shared_bytes()?, ..DagConfig::default() };
    /// cfg.validate_compact()?;
    /// assert!(cfg.shared_bytes > 64 << 20);
    /// # Ok(())
    /// # }
    /// ```
    pub fn shared_bytes(self) -> Result<u64> {
        self.bytes()
    }

    fn bytes(self) -> Result<u64> {
        Ok(self.parts()?.total.max(MIN_SHARED_BYTES))
    }

    /// The one place that turns counts into bytes. `total` is the exact sum
    /// of the other fields, before the smallest legal arena applies.
    pub(super) fn parts(self) -> Result<ArenaParts> {
        let pages = u64::try_from(self.command_pages)?;
        let kernels = u64::try_from(self.kernel_windows)?;
        // Code grows down from a page-aligned end. Only the first window
        // can lose pages to alignment. Its base then aligns every successor.
        let alignment = if kernels == 0 { 0 } else { KERNEL_BYTES - PAGE };
        let commands = pages.checked_mul(PAGE).ok_or("command size overflow")?;
        let overflow = "shared command size overflow";
        let code = kernels.checked_mul(KERNEL_BYTES).ok_or(overflow)?;
        let total = code
            .checked_add(alignment)
            .and_then(|n| n.checked_add(commands))
            .ok_or(overflow)?;
        Ok(ArenaParts {
            commands,
            code,
            alignment,
            total,
        })
    }
}

/// Bytes of a [CommandFootprint] in the command arena.
#[derive(Clone, Copy, Debug)]
pub(super) struct ArenaParts {
    pub commands: u64,
    pub code: u64,
    /// Worst-case loss aligning the first code window.
    pub alignment: u64,
    pub total: u64,
}

/// A load-time budget for a **stock MME** session. Start with mandatory
/// programs and offer optional groups in caller priority order. Unused
/// budget does not increase the allocation. Existing sessions never resize.
///
/// Use measurements from [DagSession::command_footprint] for the same
/// encoding, addresses and options, or supply conservative upper bounds.
/// Recheck after changing the workload. Fragmentation and the availability
/// of a contiguous SCAL allocation are still checked at run time.
///
/// ```
/// use g2cf_exec::runtime::dag::{CommandFootprint, DagConfig, StockCommandPlan};
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let required = CommandFootprint { command_pages: 200, kernel_windows: 2 };
/// let mut plan = StockCommandPlan::new(required, 2 << 20)?;
/// let extra = CommandFootprint { command_pages: 120, kernel_windows: 0 };
/// let include_extra = plan.try_include(extra)?;
/// assert!(include_extra);
/// let cfg = DagConfig { shared_bytes: plan.shared_bytes(), ..DagConfig::default() };
/// cfg.validate()?;
/// assert!(plan.allocation_bytes() <= 2 << 20);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StockCommandPlan {
    demand: CommandFootprint,
    shared_bytes: u64,
    limit: u64,
}

impl StockCommandPlan {
    /// `pool_budget` is the caller's upper bound in bytes on the entire
    /// contiguous allocation, including the two private setup pages.
    /// [MAX_STOCK_SHARED_BYTES] independently caps the usable arena.
    /// The mandatory set must fit even at worst-case code alignment.
    pub fn new(required: CommandFootprint, pool_budget: u64) -> Result<Self> {
        Self::with_limit(required, pool_budget, Storage::Stock.shared_limit(false))
    }

    /// Like [Self::new], capped at [MAX_STOCK_WIDE_SHARED_BYTES] for sessions
    /// that may run with a wide SCAL override. Offer smaller plans as well to
    /// open on the default pool, where [Self::select] skips the larger ones.
    ///
    /// ```
    /// use g2cf_exec::runtime::dag::{CommandFootprint, StockCommandPlan};
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let pages = |command_pages| CommandFootprint { command_pages, kernel_windows: 0 };
    /// let small = StockCommandPlan::new_wide(pages(30_000), u64::MAX)?;
    /// let mut large = small;
    /// assert!(large.try_include(pages(25_500))?);
    /// let offers = [small, large];
    /// assert_eq!(StockCommandPlan::select(&offers, 128 << 20)?, small);
    /// assert_eq!(StockCommandPlan::select(&offers, 224 << 20)?, large);
    /// # Ok(())
    /// # }
    /// ```
    pub fn new_wide(required: CommandFootprint, pool_budget: u64) -> Result<Self> {
        Self::with_limit(required, pool_budget, Storage::Stock.shared_limit(true))
    }

    fn with_limit(required: CommandFootprint, pool_budget: u64, max: u64) -> Result<Self> {
        let limit = pool_budget
            .checked_sub(Storage::Stock.setup_bytes())
            .ok_or("stock budget cannot fit setup pages")?
            .min(max);
        let shared_bytes = required.bytes()?;
        if shared_bytes > limit {
            return Err("mandatory stock commands exceed shared budget".into());
        }
        Ok(Self {
            demand: required,
            shared_bytes,
            limit,
        })
    }

    /// Include all additional pages and new kernel windows together. Returns
    /// `Ok(false)` on insufficient capacity. On refusal or overflow, nothing
    /// changes and the caller can still try a smaller independent group.
    pub fn try_include(&mut self, extra: CommandFootprint) -> Result<bool> {
        let demand = CommandFootprint {
            command_pages: self
                .demand
                .command_pages
                .checked_add(extra.command_pages)
                .ok_or("command page count overflow")?,
            kernel_windows: self
                .demand
                .kernel_windows
                .checked_add(extra.kernel_windows)
                .ok_or("kernel window count overflow")?,
        };
        let shared_bytes = demand.bytes()?;
        if shared_bytes > self.limit {
            return Ok(false);
        }
        self.demand = demand;
        self.shared_bytes = shared_bytes;
        Ok(true)
    }

    /// Select the largest complete plan that fits the available bytes in
    /// `hbm_shared`, including setup. Supply a nonempty list with strictly
    /// increasing [Self::shared_bytes]. Each entry represents a complete,
    /// independently usable set. Space for omitted entries is never charged.
    /// Total free bytes cannot prove contiguity. A failed allocation remains
    /// an error, without any retry or additional device open.
    pub fn select(plans: &[Self], free_bytes: u64) -> Result<Self> {
        if plans.is_empty()
            || plans
                .windows(2)
                .any(|p| p[0].shared_bytes >= p[1].shared_bytes)
        {
            return Err("stock command plans must be nonempty and increase in size".into());
        }
        plans
            .iter()
            .rev()
            .copied()
            .find(|p| p.allocation_bytes() <= free_bytes)
            .ok_or_else(|| {
                "insufficient free hbm_shared for the smallest stock command plan".into()
            })
    }

    /// Accepted pages and code windows, without setup or padding.
    pub fn footprint(&self) -> CommandFootprint {
        self.demand
    }

    /// Copy this value into [DagConfig::shared_bytes]. This is the smallest
    /// legal arena for this demand over all page-aligned pool bases.
    pub fn shared_bytes(&self) -> u64 {
        self.shared_bytes
    }

    /// Entire SCAL allocation, including the two setup pages.
    pub fn allocation_bytes(&self) -> u64 {
        self.shared_bytes + Storage::Stock.setup_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::capacity::SETUP_PAGES;
    use super::*;

    fn counts(command_pages: usize, kernel_windows: usize) -> CommandFootprint {
        CommandFootprint {
            command_pages,
            kernel_windows,
        }
    }

    #[test]
    fn sparse_and_exact_fit_do_not_fill_spare_budget() {
        let mut plan = StockCommandPlan::new(counts(0, 0), u64::MAX).unwrap();
        assert_eq!(plan.shared_bytes(), MIN_SHARED_BYTES);
        assert!(plan.try_include(counts(16, 1)).unwrap());
        assert_eq!(plan.shared_bytes(), MIN_SHARED_BYTES);
        assert!(plan.try_include(counts(40, 0)).unwrap());
        assert_eq!(plan.shared_bytes(), (56 + 16 + 15) * PAGE);

        let limit = (56 + 32 + 15 + SETUP_PAGES) * PAGE;
        let mut tight = StockCommandPlan::new(plan.footprint(), limit).unwrap();
        let before = tight;
        assert!(!tight.try_include(counts(1, 1)).unwrap());
        assert_eq!(tight, before);
        assert!(tight.try_include(counts(0, 1)).unwrap());
        assert_eq!(tight.footprint(), counts(56, 2));
        assert_eq!(tight.allocation_bytes(), limit);
        assert!(StockCommandPlan::new(tight.footprint(), limit - 1).is_err());
    }

    #[test]
    fn saturates_at_stock_limit_and_refuses_bad_arithmetic() {
        let pages = (MAX_STOCK_SHARED_BYTES / PAGE) as usize;
        let mut plan = StockCommandPlan::new(counts(pages - 1, 0), u64::MAX).unwrap();
        assert!(plan.try_include(counts(1, 0)).unwrap());
        assert_eq!(plan.shared_bytes(), MAX_STOCK_SHARED_BYTES);
        let full = plan;
        assert!(!plan.try_include(counts(1, 0)).unwrap());
        assert!(plan.try_include(counts(usize::MAX, 0)).is_err());
        assert!(plan.try_include(counts(0, usize::MAX)).is_err());
        assert_eq!(plan, full);
        for bytes in [0, PAGE, SETUP_PAGES * PAGE + MIN_SHARED_BYTES - 1] {
            assert!(StockCommandPlan::new(counts(0, 0), bytes).is_err());
        }
        for bad in [
            counts(pages + 1, 0),
            counts(usize::MAX, 0),
            counts(0, usize::MAX),
        ] {
            assert!(StockCommandPlan::new(bad, u64::MAX).is_err());
        }
    }

    #[test]
    fn one_footprint_sizes_a_stock_or_a_compact_arena() {
        assert_eq!(counts(0, 0).shared_bytes().unwrap(), MIN_SHARED_BYTES);
        let demand = counts(20_000, 3);
        let shared_bytes = demand.shared_bytes().unwrap();
        let plan = StockCommandPlan::new(demand, u64::MAX).unwrap();
        assert_eq!(shared_bytes, plan.shared_bytes());
        assert!(shared_bytes > MAX_SHARED_BYTES);
        let config = |pages| DagConfig {
            hbm_bytes: MIN_HBM_BYTES,
            shared_bytes: counts(pages, 0).shared_bytes().unwrap(),
        };
        // One page less than stock, which has one setup page fewer.
        let limit = (MAX_COMPACT_SHARED_BYTES / PAGE) as usize;
        config(limit).validate_compact().unwrap();
        assert!(config(limit + 1).validate_compact().is_err());
        config(limit + 1).validate().unwrap();
        assert!(config(limit + 2).validate().is_err());
        config(limit + 1).validate_compact_wide().unwrap();
        let wide = (MAX_COMPACT_WIDE_SHARED_BYTES / PAGE) as usize;
        config(wide).validate_compact_wide().unwrap();
        assert!(config(wide + 1).validate_compact_wide().is_err());
        config(wide + 1).validate_wide().unwrap();
        for bad in [counts(usize::MAX, 0), counts(0, usize::MAX)] {
            assert!(bad.shared_bytes().is_err());
        }
    }

    #[test]
    fn only_whole_ordered_plans_are_admitted() {
        let a = StockCommandPlan::new(counts(128, 0), u64::MAX).unwrap();
        let mut b = a;
        assert!(b.try_include(counts(2, 1)).unwrap());
        let mut c = b;
        assert!(c.try_include(counts(10, 0)).unwrap());
        let plans = [a, b, c];
        for (index, plan) in plans.iter().enumerate() {
            let exact = plan.allocation_bytes();
            assert_eq!(StockCommandPlan::select(&plans, exact).unwrap(), *plan);
            let less = StockCommandPlan::select(&plans, exact - 1);
            if index == 0 {
                assert!(less.is_err());
            } else {
                assert_eq!(less.unwrap(), plans[index - 1]);
            }
        }
        assert_eq!(StockCommandPlan::select(&plans, u64::MAX).unwrap(), c);
        for invalid in [&[][..], &[a, a], &[b, a], &[a, c, b]] {
            assert!(StockCommandPlan::select(invalid, u64::MAX).is_err());
        }
    }

    #[test]
    fn planned_sessions_reject_bad_requests_before_device_open() {
        let valid = StockCommandPlan::new(counts(144, 1), u64::MAX).unwrap();
        for images in [
            Images::DagCompactMme,
            Images::DagCompactReports,
            Images::DagCompactSramB,
        ] {
            let result = DagSession::open_planned_inner(MIN_HBM_BYTES, &[valid], images);
            assert_eq!(
                result.err().unwrap().to_string(),
                "automatic command sizing requires stock MME"
            );
        }
        for invalid in [&[][..], &[valid, valid]] {
            let result = DagSession::open_stock_sram_planned(MIN_HBM_BYTES, invalid);
            assert_eq!(
                result.err().unwrap().to_string(),
                "stock command plans must be nonempty and increase in size"
            );
        }
        let bad = DagConfig {
            hbm_bytes: MIN_HBM_BYTES - PAGE,
            shared_bytes: valid.shared_bytes(),
        };
        assert_eq!(
            DagSession::open_planned(bad.hbm_bytes, &[valid])
                .err()
                .unwrap()
                .to_string(),
            bad.validate().unwrap_err().to_string()
        );
    }

    #[test]
    fn wide_plans_reach_the_larger_limit_and_fall_back() {
        let pages = (MAX_STOCK_SHARED_BYTES / PAGE) as usize;
        let wide_pages = (MAX_STOCK_WIDE_SHARED_BYTES / PAGE) as usize;
        let small = StockCommandPlan::new(counts(pages, 0), u64::MAX).unwrap();
        assert!(StockCommandPlan::new(counts(pages + 1, 0), u64::MAX).is_err());
        let mut wide = StockCommandPlan::new_wide(counts(pages, 0), u64::MAX).unwrap();
        assert_eq!(wide.shared_bytes(), small.shared_bytes());
        assert!(wide.try_include(counts(wide_pages - pages, 0)).unwrap());
        assert_eq!(wide.shared_bytes(), MAX_STOCK_WIDE_SHARED_BYTES);
        assert!(!wide.try_include(counts(1, 0)).unwrap());
        assert!(StockCommandPlan::new_wide(counts(wide_pages + 1, 0), u64::MAX).is_err());
        assert!(StockCommandPlan::new_wide(counts(pages + 1, 0), 128 << 20).is_err());

        let offers = [small, wide];
        for (free, plan) in [
            (128 << 20, small),
            ((224 << 20) - PAGE, small),
            (224 << 20, wide),
        ] {
            assert_eq!(StockCommandPlan::select(&offers, free).unwrap(), plan);
        }
        assert!(StockCommandPlan::select(&[wide], 128 << 20).is_err());
    }

    #[test]
    fn every_base_alignment_fits_the_real_allocator() {
        for demand in [counts(97, 0), counts(97, 1), counts(97, 3), counts(1, 0)] {
            let plan = StockCommandPlan::new(demand, 8 << 20).unwrap();
            let mut minimum = usize::MAX;
            for offset in 0..KERNEL_BYTES / PAGE {
                let span = Arena::hbm(0x1001_6000_0000_0000 + offset * PAGE, plan.shared_bytes())
                    .unwrap()
                    .backing();
                let mut pool = SharedPool::new(span).unwrap();
                for _ in 0..demand.kernel_windows {
                    let (code, limit) = pool.peek_code().unwrap();
                    pool.commit_code(code, limit).unwrap();
                }
                let (first, _) = pool.find_command_slot(demand.command_pages, false).unwrap();
                pool.commit_command_slot(first, demand.command_pages, 1)
                    .unwrap();
                minimum = minimum.min(pool.free_command_pages());
            }
            if plan.shared_bytes() > MIN_SHARED_BYTES {
                assert_eq!(minimum, 0);
            }
        }
    }
}
