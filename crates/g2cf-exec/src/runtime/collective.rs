// SPDX-License-Identifier: MIT OR Apache-2.0
//! Local SCAL profiles and opt-in card-to-card exchanges.
//! The local profiles use stock NIC images without a peer. [ExchangeSession]
//! owns live scale-up connections. [ExchangeGraph::replay] runs offline.
//! See [prog_exchange::session] for publishing and consuming a shard.
use super::{Device, Images, Result, check_libraries, pdma, rot, topology, validate_environment};
use super::{Session, control::RoleMapping, scheduler_program as v5, sync::Resources};
use g2cf_proto::{collective as c, network as n, topology::ArcCore};
use std::fmt::Debug;
use std::time::{Duration, Instant};
mod engine;
#[cfg(test)]
mod exchange_model;
#[cfg(test)]
mod missing_sender_model;
mod group;
pub use group::ExchangeQueue;
pub mod collectives;
mod images;
pub mod nic_card;
pub mod nic_wtd;
pub mod order_stress;
pub mod ownership;
pub mod prog_check;
pub mod prog_exchange;
mod post;
mod probe;
pub mod qprobe;
mod retire;
mod scheduler;
pub mod sm2;
pub mod uverbs;
mod wire;

const WAIT: Duration = Duration::from_secs(2);

fn checked<T, E: Debug>(v: std::result::Result<T, E>) -> Result<T> {
    v.map_err(|e| format!("collective protocol {e:?}").into())
}

fn open(dev: &Device, id: u32) -> Result<RoleMapping> {
    RoleMapping::open(dev, checked(ArcCore::new(id))?)
}

fn poll<T: Debug>(read: impl Fn() -> T, done: impl Fn(&T) -> bool) -> Result<T> {
    let start = Instant::now();
    loop {
        let v = read();
        if done(&v) {
            return Ok(v);
        }
        if start.elapsed() >= WAIT {
            return Err(format!("collective command timeout {v:x?}").into());
        }
        std::hint::spin_loop();
    }
}

/// Each trial uses a new SCAL context, always with stock NICs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trial {
    /// Bind, check progress and verify local fence and SOB commands.
    Audit,
    /// Include one local ROT pair and one three-way eDMA request when present.
    Single,
    /// Vary data while rotating producers and wrapping all three physical queues.
    Sweep,
}

/// Each setting selects one complete image set. A group without `copy`
/// can stage and validate eDMA requests but cannot execute them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    /// Replace local compute, ROT and PDMA. Retain the entire network group.
    StockNetwork,
    /// Isolate the five collective schedulers and three network eDMAs.
    Collective { copy: bool },
    /// Combine both groups, keeping both NIC images unchanged.
    StockNic { copy: bool },
}

impl Profile {
    pub(super) fn local(self) -> bool {
        !matches!(self, Self::Collective { .. })
    }
    fn group(self) -> bool {
        self != Self::StockNetwork
    }
    fn copy(self) -> bool {
        matches!(
            self,
            Self::StockNic { copy: true } | Self::Collective { copy: true }
        )
    }

    /// Verify the JSON, all image pins and the loader without opening hardware.
    pub fn preflight(self) -> Result<()> {
        validate_environment(Images::Collective(self))?;
        check_libraries()?;
        Ok(())
    }

    /// Read SCAL placement and status twice without submitting any commands.
    pub fn boot(self) -> Result<()> {
        Device::scoped(Images::Collective(self), |dev| self.discover(dev))
    }

    fn discover(self, dev: &Device) -> Result<()> {
        inventory(dev)?;
        if self.local() {
            pdma::Workers::Pair.verify(dev)?;
            rot::verify(dev)?;
        }
        if self.group() {
            group::Cluster::discover(dev, self.copy())?;
        }
        Ok(())
    }

    /// Require an exclusive lease. Only local transfers are admitted.
    pub fn run(self, trial: Trial) -> Result<()> {
        let mut s = Session::acquire_sized(Images::Collective(self), 256 << 10, v5::SHARED_BYTES)?;
        let result = self.exercise(&mut s, trial);
        s.dev.finish(result)
    }

    fn exercise(self, s: &mut Session, trial: Trial) -> Result<()> {
        self.discover(&s.dev)?;
        let mut io = if self.local() {
            pdma::Transfers::direct(s)?
        } else {
            pdma::Transfers::Stock
        };
        if self.local() && trial != Trial::Audit {
            let (jobs, pixels) = rot::exercise(s, &mut io, rot::Trial::Single)?;
            println!("ROT verified through PDMA rings, jobs={jobs} pixels={pixels}");
        }
        if self.group() {
            group::Cluster::discover(&s.dev, self.copy())?.run(s, &mut io, trial)?;
        }
        drop(io);
        // Do not install compute monitors until every other worker has
        // drained and returned the complete private SOB range to zero.
        if self.local() {
            v5::combined(
                s,
                match trial {
                    Trial::Audit => 0,
                    Trial::Single => 1,
                    Trial::Sweep => 128,
                },
            )?;
        }
        inventory(&s.dev)
    }
}

// Use only the common status window for vendor cores. In particular,
// the role-specific host interface admits no access to ARC IDs 45..68.
fn inventory(dev: &Device) -> Result<()> {
    let after = live_inventory(dev, topology::ZeroNicKinds::default())?;
    println!(
        "{} SCAL cores progressing, {} vendor NICs",
        after.len(),
        after.len() - 44
    );
    Ok(())
}

pub(super) fn live_inventory(
    dev: &Device,
    zero: topology::ZeroNicKinds,
) -> Result<Vec<topology::ArcStatus>> {
    let before = topology::collect(dev, zero)?;
    let start = Instant::now();
    loop {
        let after = topology::collect(dev, zero)?;
        if moving(&before, &after)? {
            return Ok(after);
        }
        if start.elapsed() >= WAIT {
            let stuck: Vec<_> = before
                .iter()
                .zip(&after)
                .filter(|(a, b)| a.heartbeat == b.heartbeat)
                .map(|(a, _)| a.core.id())
                .collect();
            return Err(format!("missing SCAL heartbeats on {stuck:?}").into());
        }
        std::thread::sleep(Duration::from_millis(2));
    }
}

fn moving(before: &[topology::ArcStatus], after: &[topology::ArcStatus]) -> Result<bool> {
    if before.len() != after.len() {
        return Err("unstable SCAL topology".into());
    }
    let mut all = true;
    for (a, b) in before.iter().zip(after) {
        let mut prior = a.clone();
        prior.heartbeat = b.heartbeat;
        if prior != *b {
            return Err(format!("changed SCAL status {a:?} -> {b:?}").into());
        }
        all &= a.heartbeat != b.heartbeat;
    }
    Ok(all)
}

pub use prog_exchange::ExchangeScale;
pub use prog_exchange::session::{
    ExchangeGraph, ExchangeLayout, ExchangeMemory, ExchangeParticipant, ExchangeQueueStats,
    ExchangeRunReport, ExchangeSession, RANK_CONNECT_INFO_BYTES, RANK_CONNECT_INFO_MAGIC,
    RANK_CONNECT_INFO_VERSION, RankConnectInfo,
};
