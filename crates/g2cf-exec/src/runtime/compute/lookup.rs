// SPDX-License-Identifier: MIT OR Apache-2.0
//! Synchronous stock TPC context. Neither the installed state nor a raw
//! lookup command page can escape the owner of the backing allocations.
use super::*;
use crate::{
    packets::h6::{READBACK_BYTES, VerifiedH6},
    tpc::{Authenticated, Cache, Coefficients, H6_BYTES, IndexSpace, KERNEL_BYTES, Tensor},
};

struct Tables {
    reserved: Span,
    verified: Option<VerifiedH6>,
}

impl Tables {
    fn partition(hbm: Span) -> Result<(Self, Span)> {
        let table = hbm.subspan(0, H6_BYTES)?;
        let data = hbm.subspan(
            H6_BYTES,
            hbm.bytes().checked_sub(H6_BYTES).ok_or("short HBM")?,
        )?;
        Ok((
            Self {
                reserved: table,
                verified: None,
            },
            data,
        ))
    }

    fn launches(
        &self,
        kernel: &Authenticated<'_>,
        data: Span,
        code: Span,
        tensors: &[Tensor],
        scalars: &[u32],
        space: IndexSpace,
    ) -> Result<[crate::tpc::Launch; 2]> {
        self.admit(kernel.needs_h6())?;
        if self.reserved.overlaps(data)
            || self.reserved.overlaps(code)
            || tensors.iter().any(|t| !data.contains(t.buffer))
        {
            return Err("outside TPC data allocation".into());
        }
        let launch = |cache| kernel.bind(&[data, code], code, tensors, scalars, space, cache);
        Ok([launch(Cache::Prefetch)?, launch(Cache::Resident)?])
    }

    fn admit(&self, lookup: bool) -> Result<()> {
        if lookup
            && !self
                .verified
                .as_ref()
                .is_some_and(|v| v.matches(self.reserved))
        {
            return Err("missing or stale H6 installation".into());
        }
        Ok(())
    }
}

/// Exclusive, synchronous stock-SCAL TPC execution. Keep the card lease
/// through close. A fresh context always starts without coefficients.
/// For process signals on open, error and close, see
/// [crate::runtime::install_signal_restore_hook].
pub struct TpcContext {
    session: Session,
    tables: Tables,
    data: Span,
    windows: Vec<Span>,
}

impl TpcContext {
    pub fn open() -> Result<Self> {
        Self::with_shared(1 << 20)
    }

    // Large qualification matrices need a fresh immutable code window per job.
    pub(super) fn with_shared(bytes: u64) -> Result<Self> {
        let session = Session::acquire_sized(Images::Stock, 32 << 20, bytes)?;
        let (tables, data) = Tables::partition(session.hbm)?;
        let shared = session.shared_span()?;
        let mut code = Arena::hbm(shared.address(), shared.bytes())?;
        // Two command pages and one register readback page.
        code.persistent(3 * PAGE, PAGE)?;
        let windows =
            std::iter::from_fn(|| code.persistent(KERNEL_BYTES, KERNEL_BYTES).ok()).collect();
        Ok(Self {
            session,
            tables,
            data,
            windows,
        })
    }

    /// Allocate tensor views within this range. Code, table and command
    /// storage are private and outside this range.
    pub fn data(&self) -> Span {
        self.data
    }

    pub fn upload(&mut self, dst: Span, bytes: &[u8]) -> Result<()> {
        if !self.data.contains(dst) {
            return Err("outside TPC data allocation".into());
        }
        let result = self.session.upload(dst, bytes);
        if result.is_err() {
            self.tables.verified = None;
        }
        result
    }

    pub fn download(&mut self, src: Span) -> Result<Vec<u8>> {
        if !self.data.contains(src) {
            return Err("outside TPC data allocation".into());
        }
        let result = self.session.download(src);
        if result.is_err() {
            self.tables.verified = None;
        }
        result
    }

    /// Install once before preparing lookup work. A failed installation
    /// leaves the context unable to admit any lookup program.
    pub fn install(&mut self, data: &Coefficients<'_>) -> Result<()> {
        if self.tables.verified.is_some() {
            return Err("H6 already installed".into());
        }
        let readback = self
            .session
            .shared_span()?
            .subspan(2 * PAGE, READBACK_BYTES)?;
        let verified = self
            .session
            .install_h6(self.tables.reserved, readback, data, false)?;
        self.tables.verified = Some(verified);
        Ok(())
    }

    /// Verify and stage a new immutable instruction window and both command
    /// pages. A prepared job exclusively borrows this context until dropped.
    pub fn prepare(
        &mut self,
        kernel: &Authenticated<'_>,
        tensors: &[Tensor],
        scalars: &[u32],
        space: IndexSpace,
    ) -> Result<PreparedTpc<'_>> {
        let lookup = kernel.needs_h6();
        // Commit a new window only after admission and argument validation.
        let code = *self
            .windows
            .last()
            .ok_or("no unused TPC instruction window")?;
        let [cold, warm] = self
            .tables
            .launches(kernel, self.data, code, tensors, scalars, space)?;
        self.windows.pop();
        let image = kernel.image();
        let s = &mut self.session;
        s.upload(code, &image)?;
        if s.download(code)? != image {
            return Err("TPC code mismatch".into());
        }
        let first = s.tpc_page(0, &cold)?;
        let resident = s.tpc_page(1, &warm)?;
        Ok(PreparedTpc {
            owner: self,
            lookup,
            next: Some(first),
            resident,
        })
    }

    pub(super) fn completions(&self) -> [u64; 3] {
        let s = &self.session;
        [
            s.compute.state.current_value,
            s.tx.state.current_value,
            s.rx.state.current_value,
        ]
    }

    pub fn close(mut self) -> Result<()> {
        let result = self.session.dev.close();
        after_unload(self, result)
    }
}

/// No transferable readiness flag or resident handle. Every run drains
/// before returning. A compute failure retires the prepared work.
///
/// ```compile_fail
/// use g2cf_exec::{runtime::TpcContext, tpc::{Authenticated, IndexSpace, Tensor}};
/// fn close_early(mut ctx: TpcContext, kernel: &Authenticated, args: &[Tensor], space: IndexSpace) {
///     let mut work = ctx.prepare(kernel, args, &[], space).unwrap();
///     ctx.close().unwrap(); // cannot free the backing allocations while borrowed
///     work.run().unwrap();
/// }
/// ```
pub struct PreparedTpc<'a> {
    owner: &'a mut TpcContext,
    lookup: bool,
    next: Option<Job>,
    resident: Job,
}

impl PreparedTpc<'_> {
    pub fn upload(&mut self, dst: Span, bytes: &[u8]) -> Result<()> {
        self.owner.upload(dst, bytes)
    }
    pub fn download(&mut self, src: Span) -> Result<Vec<u8>> {
        self.owner.download(src)
    }

    /// Return host submit-to-drain time. The first run includes prefetch.
    pub fn run(&mut self) -> Result<Duration> {
        self.owner.tables.admit(self.lookup)?;
        let job = self.next.take().ok_or("retired TPC program")?;
        let result = self.owner.session.execute(&[job]);
        if result.is_err() {
            self.owner.tables.verified = None;
        }
        let timing = result?;
        self.next = Some(self.resident);
        Ok(timing.drained)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{kernel::Kernel, packets::h6::H6Plan, tpc::BF16_ADD};
    use g2cf_proto::crypto::sha384;

    #[test]
    fn admission_and_lifetime_are_local_to_one_allocation_owner() {
        let hbm = Arena::hbm(0x1001_6000_0000_0000, 2 << 20)
            .unwrap()
            .backing();
        let (mut tables, data) = Tables::partition(hbm).unwrap();
        assert!(!data.overlaps(tables.reserved));
        assert_eq!(tables.reserved.bytes(), H6_BYTES);
        let mut arena = Arena::hbm(data.address(), data.bytes()).unwrap();
        let code = Arena::hbm(0x1001_6000_5000_0000, KERNEL_BYTES)
            .unwrap()
            .backing();
        let tensors =
            [0, 1].map(|_| Tensor::dense(arena.persistent(256, 128).unwrap(), &[128]).unwrap());
        let space = IndexSpace {
            base: [0; 5],
            grid: [1; 5],
            box_size: [1; 5],
            first_tpc: 0,
        };
        tables.admit(false).unwrap();
        let proof = |table: Span| {
            let plan = H6Plan::new(table, std::array::from_fn(|i| i as u32 + 6)).unwrap();
            let one: Vec<_> = [0xb8000, 0x9c000, 0x68000, 0]
                .into_iter()
                .flat_map(|offset| (table.address() + offset).to_le_bytes())
                .collect();
            plan.verify(&one.repeat(24)).unwrap()
        };
        for id in [0, 0x81, 0x100] {
            let mut text = [0; 32];
            let load: u128 = (9 << 18) | (id << 23);
            text[16..].copy_from_slice(&load.to_le_bytes());
            let mut spec = BF16_ADD;
            spec.text_sha384 = sha384(&text);
            let lookup = spec.authenticate(Kernel::binary(&text).unwrap()).unwrap();
            assert!(lookup.needs_h6());
            for cache in [Cache::Prefetch, Cache::Resident] {
                assert!(matches!(
                    lookup.launch(&[data, code], code, &tensors, &[0], space, cache),
                    Err(packets::PacketError::Sync)
                ));
            }
            let launch =
                |state: &Tables| state.launches(&lookup, data, code, &tensors, &[0], space);
            assert!(launch(&tables).is_err());
            tables.verified = Some(proof(data.subspan(0, H6_BYTES).unwrap()));
            assert!(launch(&tables).is_err());
            tables.verified = Some(proof(tables.reserved));
            let [cold, warm] = launch(&tables).unwrap();
            for item in [&cold, &warm] {
                assert!(item.needs_h6());
                assert!(item.small_vlm());
                let cfg = item
                    .program()
                    .windows(2)
                    .find(|w| w[1] == 0x81bb_1400)
                    .unwrap()[0];
                assert_eq!(cfg, 0x0106_2007);
            }
            // Table-free launches on the same verified context keep small_vlm clear.
            let mut tf_spec = BF16_ADD;
            let tf_text = [0u8; 32];
            tf_spec.text_sha384 = sha384(&tf_text);
            let tf_kernel = tf_spec
                .authenticate(Kernel::binary(&tf_text).unwrap())
                .unwrap();
            let [tf_cold, tf_warm] = tables
                .launches(&tf_kernel, data, code, &tensors, &[0], space)
                .unwrap();
            for item in [&tf_cold, &tf_warm] {
                assert!(!item.needs_h6());
                assert!(!item.small_vlm());
                let cfg = item
                    .program()
                    .windows(2)
                    .find(|w| w[1] == 0x81bb_1400)
                    .unwrap()[0];
                assert_eq!(cfg, 0x0106_2006);
            }
            assert!(
                tables
                    .launches(&lookup, hbm, code, &tensors, &[0], space)
                    .is_err()
            );
            // A new context cannot inherit proof even at the exact same VA.
            let (fresh, _) = Tables::partition(hbm).unwrap();
            assert!(launch(&fresh).is_err());
            tables.verified = None;
            assert!(launch(&tables).is_err());
        }
    }
}
