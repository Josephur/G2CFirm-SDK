// SPDX-License-Identifier: MIT OR Apache-2.0
//! Explicit trust boundary for compatible V5 workers or independent NICs.
//! Normal runtime entry points still require the published release hashes.
//! An independent ABI uses [crate::firmware::Deployment::configure] and
//! its own host implementation instead of this V5 adapter.

use super::{Images, Result, check_libraries, scheduler_program};
use crate::firmware::{Abi, Deployment, Layout, Plan, Role, Source};
use g2cf_proto::{edma, mme_indirect as mme, sched, sched_loop, tpc_indirect as tpc};

mod adapter;
pub(super) use adapter::TrustedDag;
pub use adapter::{
    NicBinding, dag_preflight, open_dag, open_dag_choosing, open_stock_dag_planned,
};

/// This private constructor is only reached after explicit acknowledgement
/// of the external firmware safety contract.
pub(super) struct Trusted<'a>(&'a Deployment<'a>);

impl Trusted<'_> {
    pub(super) fn check(&self) -> Result<()> {
        profile(self.0.plan())?;
        self.0.check_active()?;
        Ok(())
    }
}

fn contract(role: Role, caps: u32) -> Option<Abi> {
    let (magic, version, expected, control_offset) = match role {
        Role::Compute => (
            sched::MAGIC,
            sched::ABI,
            match caps {
                sched_loop::PROGRAM_CAPS | sched_loop::PREFIX_CAPS => caps,
                _ => return None,
            },
            sched::CTRL_OFFSET,
        ),
        Role::Tpc => (tpc::MAGIC, tpc::ABI, tpc::PROGRAM_CAPS, tpc::CTRL_OFFSET),
        Role::Edma => (edma::MAGIC, edma::ABI, edma::STREAM_CAPS, edma::CTRL_OFFSET),
        Role::Mme => (
            mme::G2CF_MME_MAGIC,
            mme::G2CF_MME_ABI_VERSION,
            mme::CAP_ALL,
            mme::G2CF_MME_CTRL_DCCM_OFF,
        ),
        _ => return None,
    };
    Some(Abi {
        magic,
        version,
        caps: expected,
        control_offset,
    })
}

fn profile(plan: &Plan) -> Result<u32> {
    // The catalog also contains MME alternatives for the stock scheduler.
    // A shared basename is insufficient to select the V5 decoder.
    let base = crate::firmware::Overrides::new(crate::firmware::Base::G2cfCompute);
    for image in plan.files() {
        if image.guarded_tag().is_some()
            || (image.source() == Source::G2cf && *image != base.image(image.role())?)
        {
            return Err("image or discovery tag is incompatible with the V5 adapter".into());
        }
    }
    if plan.wide_shared() {
        return Err("custom V5 requires the default shared pool".into());
    }
    validate(plan.layout(), |role| plan.image(role).source())
}

fn validate(layout: Layout, source: impl Fn(Role) -> Source) -> Result<u32> {
    if layout != Layout::FullSram {
        return Err("custom V5 requires the full SRAM resource layout".into());
    }
    let mut scheduler = sched_loop::PREFIX_CAPS;
    for role in Role::ALL {
        let compute = matches!(role, Role::Compute | Role::Mme | Role::Tpc | Role::Edma);
        match source(role) {
            Source::G2cf if compute => (),
            Source::Stock if !compute => (),
            Source::External(abi) if contract(role, abi.caps) == Some(abi) => {
                if role == Role::Compute {
                    scheduler = abi.caps;
                }
            }
            _ => {
                return Err(
                    format!("role {} is incompatible with the V5 adapter", role.key()).into(),
                );
            }
        }
    }
    Ok(scheduler)
}

/// Verify the independently pinned deployment, process environment, V5
/// contract and local shared libraries. Never opens a device or trusts an
/// arbitrary manifest as proof of a compatible implementation.
/// See [crate::runtime::install_signal_restore_hook] before loading SCAL.
pub fn preflight(deployment: &Deployment<'_>) -> Result<()> {
    profile(deployment.plan())?;
    deployment.check_active()?;
    check_libraries()
}

/// Open the checked V5 owner in a fresh process with explicitly trusted
/// external firmware for any subset of the four compute roles. The other
/// thirteen slots must use stock images. Supports both V5 scheduler ABIs.
/// The normal idle, generation, live ABI and DMA retirement checks apply.
/// Register [crate::runtime::install_signal_restore_hook] before preflight
/// to restore shutdown and SIGPIPE handling before the callback, on failed
/// opens and during teardown.
///
/// # Safety
///
/// The caller must independently audit and authenticate **every** external
/// image and ensure it obeys the complete V5 protocol, including all address,
/// queue, ordering and DMA retirement guarantees of the replaced role. A
/// malicious or incompatible worker can access host memory or signal early.
/// An ABI tag and a matching hash prove identity only. Use a fresh process
/// with an exclusive lease, trusted loader, protected deployment and stock
/// tree. Keep those files and the environment fixed until the owner closes.
pub unsafe fn with_program_owner<T>(
    deployment: &Deployment<'_>,
    shared_bytes: u64,
    with_h6: bool,
    f: impl FnOnce(&mut scheduler_program::ProgramOwner<'_>) -> Result<T>,
) -> Result<T> {
    let expected = profile(deployment.plan())?;
    let trusted = Trusted(deployment);
    scheduler_program::with_profile(
        shared_bytes,
        with_h6,
        Images::CustomProgram(&trusted),
        |owner| {
            if owner.scheduler_caps() != expected {
                return Err("live scheduler capabilities differ from the selected ABI".into());
            }
            f(owner)
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::firmware::{Base, Overrides};

    #[test]
    fn accepts_only_matching_v5_combinations() {
        let standard = Overrides::new(Base::G2cfCompute);
        let origin = |role| standard.image(role).unwrap().source();
        assert_eq!(
            validate(Layout::FullSram, origin).unwrap(),
            sched_loop::PREFIX_CAPS
        );
        for setup in [Layout::Stock, Layout::PrivateSync] {
            assert!(validate(setup, origin).is_err());
        }
        for v in [sched_loop::PROGRAM_CAPS, sched_loop::PREFIX_CAPS] {
            let selected = |r| contract(r, v).map_or(Source::Stock, Source::External);
            assert_eq!(validate(Layout::FullSram, selected).unwrap(), v);
            for r in Role::ALL {
                let replace =
                    |s| validate(Layout::FullSram, |x| if x == r { s } else { selected(x) });
                if let Some(abi) = contract(r, v) {
                    assert!(replace(Source::Stock).is_err());
                    for bit in 0..32 {
                        for field in 0..4 {
                            let mut mutated = abi;
                            let word = match field {
                                0 => &mut mutated.magic,
                                1 => &mut mutated.version,
                                2 => &mut mutated.caps,
                                _ => &mut mutated.control_offset,
                            };
                            *word ^= 1 << bit;
                            let outcome = replace(Source::External(mutated));
                            if r == Role::Compute && field == 2 && bit == 7 {
                                assert_eq!(outcome.unwrap(), mutated.caps);
                            } else {
                                assert!(outcome.is_err(), "{r:?} accepted {mutated:x?}");
                            }
                        }
                    }
                } else {
                    assert!(replace(Source::G2cf).is_err());
                    assert!(replace(selected(Role::Tpc)).is_err());
                }
            }
        }
    }
}
