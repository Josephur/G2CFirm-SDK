// SPDX-License-Identifier: MIT OR Apache-2.0
//! Four modeled cards where one keeps its part of an exchange back.
//!
//! The production executor and teardown run on the packet-executing fabric. This
//! file only decides when a trigger write or a wire delivery happens. The fabric
//! has no in-flight packets after QP destruction and no driver or link faults,
//! so a pass here says nothing about how real cards drain.
use super::*;

const STEPS: u32 = 12;
const BYTES: u32 = 4096;
const CARDS: usize = 4;
/// Three stripes from each of three peers.
const FULL: u32 = 9;
/// The same count without one peer.
const SHORT: u32 = 6;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum HoldAt {
    /// Compute stops before it raises its three triggers. No send is issued.
    Signal,
    /// The NIC issues the sends and nothing arrives at `to` (`None`: at any peer).
    /// Later sends on the same connections stay behind them.
    Wire { to: Option<usize> },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Release {
    Never,
    /// Late, but well inside the deadline.
    AfterPolls(u32),
    /// Too late. Teardown has begun and the connections still exist.
    DuringTeardown,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Withhold {
    pub(super) card: usize,
    pub(super) step: u32,
    pub(super) at: HoldAt,
    pub(super) release: Release,
}

/// What one card shows just before the contribution is released or torn down.
#[derive(Clone)]
struct View {
    arrivals: [u32; 2],
    open: bool,
    /// `completed_exchanges` of each active port. Firmware clears it when an
    /// abort finishes, so a live tool must also read it first.
    sent: Vec<u32>,
    /// Only the snapshots. Copying all memory here takes long enough to use up
    /// the 50 ms that teardown allows for halting the NIC cores.
    snaps: Vec<u8>,
}

#[derive(Default)]
pub(super) struct Hold {
    began: bool,
    released: bool,
    aborting: bool,
    polls: u32,
    raised: u32,
    snaps: std::ops::Range<usize>,
    wire: VecDeque<WireWrite>,
    before: Option<Vec<View>>,
}

impl FakeMultiCardFabric {
    fn withhold(&self) -> Option<Withhold> {
        match self.fault {
            FabricFaultMode::Withhold(w) => Some(w),
            _ => None,
        }
    }

    pub(super) fn hold_signal(&mut self, card: usize, word: u32, lo: u32, hi: u32) -> bool {
        let Some(w) = self.withhold() else { return false };
        let base = SM2_BASE_64 + 4 * u64::from(NET_SOB_BASE + NET_TRIG_OFFSET);
        let end = base + 4 * u64::from(NET_ARR_OFFSET - NET_TRIG_OFFSET);
        let addr = u64::from(hi) << 32 | u64::from(lo);
        if card != w.card || w.at != HoldAt::Signal || word != SOB_ADD_ONE
            || !(base..end).contains(&addr)
        {
            return false;
        }
        if self.hold.raised == 3 * w.step && !self.hold.released {
            self.hold.began = true;
            return true;
        }
        self.hold.raised += 1;
        false
    }

    pub(super) fn hold_wire(&mut self, wire: &WireWrite) -> bool {
        let Some(w) = self.withhold() else { return false };
        let HoldAt::Wire { to } = w.at else { return false };
        if wire.is_wtd_probe || self.hold.released || wire.src_card != w.card
            || wire.step_hint < w.step || to.is_some_and(|dst| dst != wire.dst_card)
        {
            return false;
        }
        self.hold.began = true;
        self.hold.wire.push_back(wire.clone());
        true
    }

    /// Keep the last state in which no reader could have been released by hand.
    pub(super) fn observe_hold(&mut self, aborting: bool) {
        if self.withhold().is_none() {
            return;
        }
        self.hold.aborting |= aborting;
        if self.hold.before.is_none() {
            self.hold.before = Some(self.cards.iter().map(|c| View {
                arrivals: [SOB_ARR0_IDX, SOB_ARR1_IDX].map(|i| u32::from(c.sobs[i as usize])),
                open: c.cg_done != c.cg_seq,
                sent: c.arcs.values().map(|a| a.prog_ctrl.completed_exchanges).collect(),
                snaps: c.hbm[self.hold.snaps.clone()].to_vec(),
            }).collect());
        }
    }

    pub(super) fn poll_hold(&mut self) -> Result<()> {
        let Some(w) = self.withhold() else { return Ok(()) };
        if !self.hold.began || self.hold.released {
            return Ok(());
        }
        self.hold.polls += 1;
        let due = match w.release {
            Release::Never => false,
            Release::AfterPolls(n) => self.hold.polls >= n,
            Release::DuringTeardown => self.hold.aborting,
        };
        if due { self.release_hold() } else { Ok(()) }
    }

    fn release_hold(&mut self) -> Result<()> {
        self.observe_hold(false);
        self.hold.released = true;
        let held = std::mem::take(&mut self.hold.wire);
        // Either way the oldest packet of a connection has to leave first.
        match self.order {
            WireDeliveryOrder::Fifo => self.wire_queue.extend(held),
            WireDeliveryOrder::Reversed => self.wire_queue.extend(held.into_iter().rev()),
        }
        self.step_all()
    }
}

fn plan(timeout_secs: u64) -> ProgExchangePlan {
    let mut plan = ProgExchangePlan::build(&ProgExchangeConfig {
        mode: ExchangeMode::AllToAll,
        modules: vec![0, 1, 2, 3],
        sizes: vec![BYTES],
        steps: STEPS,
        ..ProgExchangeConfig::default()
    }).unwrap();
    // The live tool accepts 5..=120 s. A shorter limit takes the same path.
    plan.timeout_secs = timeout_secs;
    plan
}

fn run(plan: &ProgExchangePlan, order: WireDeliveryOrder, w: Withhold)
    -> (ProgExchangeOutcome, FakeMultiCardFabric)
{
    let mut fab = FakeMultiCardFabric::new(plan, order, FabricFaultMode::Withhold(w));
    fab.hold.snaps = snaps(plan);
    let out = execute_prog_exchange(plan, &mut fab);
    assert!(fab.hold.began, "{w:?} never took effect");
    assert!(fab.sob_reset_fault.is_none(), "{w:?}: {:?}", fab.sob_reset_fault);
    (out, fab)
}

/// Where readers copy what they received, for all exchanges and peers.
fn snaps(plan: &ProgExchangePlan) -> std::ops::Range<usize> {
    let h = &plan.hbm_layout;
    h.snap_off as usize..h.snap_addr(0, STEPS, 0, plan.max_rx_peers) as usize
}

/// The copy a reader made of one peer's bytes for one exchange.
fn copied<'a>(plan: &ProgExchangePlan, snaps: &'a [u8], card: usize, step: u32, src: usize) -> &'a [u8] {
    let slot = plan.rx_senders[card].iter().position(|&s| s == src).unwrap();
    let h = &plan.hbm_layout;
    let at = (h.snap_addr(0, step, slot, plan.max_rx_peers) - h.snap_off) as usize;
    &snaps[at..at + BYTES as usize]
}

fn sent_bytes(src: usize, step: u32) -> Vec<u8> {
    build_tx_buffer(0, src as u8, step, BYTES as usize)
}

fn untouched(src: usize) -> Vec<u8> {
    build_rx_poison_buffer(0, src as u8, BYTES as usize)
}

/// Per-card `(arrival counts, still waiting)` from the text production returns.
fn reported(out: &ProgExchangeOutcome) -> Vec<([u32; 2], bool)> {
    let text = out.hw_error.as_deref().unwrap();
    assert!(text.starts_with("timeout after "), "{text}");
    (0..CARDS).map(|c| {
        let tail = text.split_once(&format!("card{c}(arr=")).unwrap().1.split_once(')').unwrap().0;
        let mut f = tail.split(',');
        let mut arr = || f.next().unwrap().parse().unwrap();
        let counts = [arr(), arr()];
        (counts, f.next().unwrap() == "cg_open=true")
    }).collect()
}

/// Proposed reading of existing counters. It names a card only if that card has
/// every input and has not sent, while all others sent and lack one peer.
fn never_signaled(view: &[View]) -> Option<usize> {
    let least = view.iter().flat_map(|v| &v.sent).min().copied()?;
    let bank = (least & 1) as usize;
    let mut quiet = view.iter().enumerate().filter(|(_, v)| v.sent.iter().all(|&n| n == least));
    let (card, v) = quiet.next()?;
    (quiet.next().is_none() && v.arrivals[bank] == FULL && view.iter().enumerate().all(|(c, v)|
        c == card || v.arrivals[bank] == SHORT && v.sent.iter().all(|&n| n == least + 1)))
        .then_some(card)
}

fn assert_no_result(out: &ProgExchangeOutcome) {
    assert_ne!(out.exit_code(), EXIT_PASS, "{out:?}");
    assert!(out.cases.is_empty() && out.total_exchanges == 0 && out.total_bytes_checked == 0, "{out:?}");
}

/// A new owner after a clean drain. Queues, connections and counters start over.
/// Memory does not, so the leftovers of the failed run are still there.
fn reopen(plan: &ProgExchangePlan, failed: FakeMultiCardFabric, order: WireDeliveryOrder)
    -> FakeMultiCardFabric
{
    let mut fab = FakeMultiCardFabric::new(plan, order, FabricFaultMode::None);
    for (new, old) in fab.cards.iter_mut().zip(failed.cards) {
        assert!(old.edma_jobs.is_empty() && old.cg_done == old.cg_seq && old.sobs == [0; 64]);
        assert!(old.mon_armed.iter().all(Option::is_none));
        new.hbm = old.hbm;
    }
    fab
}

fn assert_exact(out: &ProgExchangeOutcome) {
    assert_eq!(out.exit_code(), EXIT_PASS, "{out:?}");
    assert_eq!(out.total_byte_mismatches, 0);
    assert_eq!(out.total_bytes_checked, u64::from(STEPS) * u64::from(BYTES) * (CARDS * (CARDS - 1)) as u64);
}

#[test]
fn late_contribution_holds_readers_then_completes_exactly() {
    let plan = plan(120);
    for card in 0..CARDS {
        for (at, step, order) in [
            (HoldAt::Signal, 0, WireDeliveryOrder::Reversed),
            (HoldAt::Signal, 5, WireDeliveryOrder::Fifo),
            (HoldAt::Wire { to: None }, 4, WireDeliveryOrder::Reversed),
            (HoldAt::Wire { to: None }, STEPS - 1, WireDeliveryOrder::Fifo),
        ] {
            let w = Withhold { card, step, at, release: Release::AfterPolls(40) };
            let (out, fab) = run(&plan, order, w);
            assert!(fab.hold.released);
            assert_exact(&out);
            assert_eq!(out.drain, DrainState::NotNeeded);
            let view = fab.hold.before.as_ref().unwrap();
            for dst in (0..CARDS).filter(|&c| c != card) {
                assert_eq!(view[dst].arrivals[(step & 1) as usize], SHORT, "{w:?} card {dst}");
                for src in (0..CARDS).filter(|&c| c != dst) {
                    assert_eq!(copied(&plan, &view[dst].snaps, dst, step, src), untouched(src));
                }
            }
        }
    }
}

/// Nothing arrives, the queues drain, and a new owner exchanges exact bytes.
#[test]
fn missing_contribution_times_out_drains_and_recovers() {
    let plan = &plan(1);
    std::thread::scope(|s| for card in 0..CARDS {
        s.spawn(move || for (step, order) in [
            (0, WireDeliveryOrder::Fifo),
            (5, WireDeliveryOrder::Reversed),
            (STEPS - 1, WireDeliveryOrder::Fifo),
        ] {
            let w = Withhold { card, step, at: HoldAt::Wire { to: None }, release: Release::Never };
            let (out, mut fab) = run(plan, order, w);
            assert_eq!(out.exit_code(), EXIT_HW_ERROR, "{w:?} {out:?}");
            assert_eq!(out.drain, DrainState::Drained);
            assert_no_result(&out);
            // A second of deadline plus teardown, with room for a busy test host.
            assert!((1.0..20.0).contains(&out.elapsed.as_secs_f64()), "{:?}", out.elapsed);

            let bank = (step & 1) as usize;
            let view = fab.hold.before.take().unwrap();
            for (c, (arrivals, waiting)) in reported(&out).into_iter().enumerate() {
                let missing = c != card;
                let mut expected = [0; 2];
                if missing { expected[bank] = SHORT; }
                assert_eq!(arrivals, expected, "{w:?} card {c}");
                assert_eq!(waiting, missing || step + 1 < STEPS, "{w:?} card {c}");
                assert_eq!((view[c].arrivals, view[c].open), (arrivals, waiting));
            }
            for dst in (0..CARDS).filter(|&c| c != card) {
                for src in (0..CARDS).filter(|&c| c != dst) {
                    // No reader ran before teardown, not even for the peers that arrived.
                    assert_eq!(copied(plan, &view[dst].snaps, dst, step, src), untouched(src));
                    // Teardown releases the readers. They copy what is there, which
                    // for the missing peer is the bank's previous contents.
                    let now = copied(plan, &fab.cards[dst].hbm[snaps(plan)], dst, step, src);
                    if src != card {
                        assert_eq!(now, sent_bytes(src, step));
                    } else if step >= 2 {
                        assert_eq!(now, sent_bytes(src, step - 2), "expected stale bytes");
                    } else {
                        assert_eq!(now, untouched(src));
                    }
                }
            }
            for c in &fab.cards { assert_eq!(c.clear_all_sobs_calls, 2); }

            // The torn-down owner cannot run again.
            assert_no_result(&execute_prog_exchange(plan, &mut fab));
            assert_exact(&execute_prog_exchange(plan, &mut reopen(plan, fab, order)));
        });
    });
}

#[test]
fn stalled_sender_is_never_drained_or_cleared() {
    let plan = &plan(1);
    std::thread::scope(|s| for card in 0..CARDS {
        s.spawn(move || {
            let step = 3 + card as u32;
            let bank = (step & 1) as usize;
            let w = Withhold { card, step, at: HoldAt::Signal, release: Release::Never };
            let (out, mut fab) = run(plan, WireDeliveryOrder::Fifo, w);
            assert_eq!(out.exit_code(), EXIT_NOT_DRAINED, "{out:?}");
            assert_no_result(&out);
            for (c, (arrivals, waiting)) in reported(&out).into_iter().enumerate() {
                assert!(waiting);
                assert_eq!(arrivals[bank], if c == card { FULL } else { SHORT });
                assert_eq!(arrivals[bank ^ 1], 0);
            }
            assert_eq!(never_signaled(fab.hold.before.as_ref().unwrap()), Some(card));

            // The other three queues are empty. One open queue still keeps the
            // counters of every card.
            for (c, state) in fab.cards.iter().enumerate() {
                assert_eq!(
                    state.edma_jobs.is_empty(),
                    c != card,
                    "stalled card {card}, checked card {c}: edma_jobs={:?}, sobs={:?}, port_states={:?}",
                    fab.cards.iter().map(|s| s.edma_jobs.len()).collect::<Vec<_>>(),
                    fab.cards
                        .iter()
                        .map(|s| (s.sobs[SOB_ARR0_IDX as usize], s.sobs[SOB_ARR1_IDX as usize]))
                        .collect::<Vec<_>>(),
                    fab.cards
                        .iter()
                        .enumerate()
                        .flat_map(|(ci, s)| s.arcs.iter().map(move |(&hw, a)| (
                            ci,
                            hw,
                            a.prog_ctrl.state,
                            a.prog_ctrl.arm,
                            a.prog_ctrl.issued,
                            a.prog_ctrl.complete,
                        )))
                        .collect::<Vec<_>>(),
                );
                assert_eq!(state.clear_all_sobs_calls, 1);
                assert!(state.sobs[SOB_ARR0_IDX as usize] > 0 && state.sobs[SOB_ARR1_IDX as usize] > 0);
            }

            // If the sender wakes up after teardown, its sends go nowhere and
            // its own decrements stay in range because nothing was cleared.
            let peers: Vec<_> = (0..CARDS).filter(|&c| c != card)
                .map(|c| (c, fab.cards[c].hbm.clone())).collect();
            fab.release_hold().unwrap();
            assert!(fab.cards[card].edma_jobs.is_empty() && fab.sob_reset_fault.is_none());
            for (c, hbm) in peers { assert!(fab.cards[c].hbm == hbm, "card {c} memory changed"); }
        });
    });
}

/// Control for the rule above: with cleared counters the same wake-up underflows.
#[test]
fn clearing_an_undrained_sender_resets_the_modeled_card() {
    let w = Withhold { card: 2, step: 5, at: HoldAt::Signal, release: Release::Never };
    let (out, mut fab) = run(&plan(1), WireDeliveryOrder::Fifo, w);
    assert_eq!(out.drain, DrainState::NotDrained);
    fab.clear_all_sobs(2).unwrap();
    let err = fab.release_hold().unwrap_err().to_string();
    assert!(err.contains("card reset") && err.contains("card 2"), "{err}");
}

#[test]
fn contribution_after_the_deadline_cannot_turn_failure_into_success() {
    let plan = plan(1);
    for at in [HoldAt::Wire { to: None }, HoldAt::Signal] {
        let w = Withhold { card: 1, step: 4, at, release: Release::DuringTeardown };
        let (out, fab) = run(&plan, WireDeliveryOrder::Reversed, w);
        assert!(fab.hold.released);
        assert_eq!(out.exit_code(), EXIT_HW_ERROR, "{w:?} {out:?}");
        assert_eq!(out.drain, DrainState::Drained);
        assert_no_result(&out);
        // This time the bytes did arrive, and the run is still a failure.
        assert_eq!(copied(&plan, &fab.cards[0].hbm[snaps(&plan)], 0, 4, 1), sent_bytes(1, 4));
        assert_exact(&execute_prog_exchange(&plan, &mut reopen(&plan, fab, WireDeliveryOrder::Fifo)));
    }
}

/// Two different senders, the same victim: every count the owner has is equal.
#[test]
fn counters_cannot_name_the_sender_of_one_lost_part() {
    let plan = plan(1);
    let victim = 3;
    let seen = [1, 2].map(|card| {
        let w = Withhold { card, step: 5, at: HoldAt::Wire { to: Some(victim) }, release: Release::Never };
        let (out, fab) = run(&plan, WireDeliveryOrder::Fifo, w);
        assert_eq!((out.exit_code(), out.drain), (EXIT_HW_ERROR, DrainState::Drained));
        assert_no_result(&out);
        let view = fab.hold.before.unwrap();
        assert_eq!(never_signaled(&view), None);
        // Going by the fewest sends would accuse the card that is waiting.
        let fewest = (0..CARDS).min_by_key(|&c| view[c].sent.iter().sum::<u32>());
        assert_eq!(fewest, Some(victim));
        let counts: Vec<_> = view.into_iter().map(|v| (v.arrivals, v.open, v.sent)).collect();
        (reported(&out), counts)
    });
    assert_eq!(seen[0], seen[1]);
}

/// The standalone command used to close every run as if drained.
#[test]
fn only_an_undrained_run_keeps_its_device_mappings() {
    let hold = |at, release| Withhold { card: 2, step: 5, at, release };
    for (w, drain, exit) in [
        (hold(HoldAt::Wire { to: None }, Release::Never), DrainState::Drained, EXIT_HW_ERROR),
        (hold(HoldAt::Signal, Release::DuringTeardown), DrainState::Drained, EXIT_HW_ERROR),
        (hold(HoldAt::Signal, Release::Never), DrainState::NotDrained, EXIT_NOT_DRAINED),
    ] {
        let (mut out, _) = run(&plan(1), WireDeliveryOrder::Fifo, w);
        assert_eq!((out.drain, out.exit_code()), (drain, exit), "{w:?}");
        assert_eq!(out.retains_mappings(), drain == DrainState::NotDrained, "{w:?}");

        // A close error follows the first one and never changes the exit code.
        let first = out.hw_error.clone().unwrap();
        out.add_hw_error("close failed".into());
        assert_eq!(out.hw_error.as_deref(), Some(format!("{first}; close failed").as_str()));
        assert_eq!(out.exit_code(), exit);
    }
}

#[test]
fn a_close_error_alone_fails_a_passing_run() {
    let w = Withhold { card: 2, step: 5, at: HoldAt::Signal, release: Release::DuringTeardown };
    let (_, fab) = run(&plan(1), WireDeliveryOrder::Fifo, w);
    let plan = plan(1);
    let mut out = execute_prog_exchange(&plan, &mut reopen(&plan, fab, WireDeliveryOrder::Fifo));
    assert!(out.exit_code() == EXIT_PASS && !out.retains_mappings());
    out.add_hw_error("close failed".into());
    assert_eq!((out.exit_code(), out.hw_error.as_deref()), (EXIT_HW_ERROR, Some("close failed")));
}

#[test]
fn a_held_card_is_left_to_the_runner() {
    // No such card exists here, so a health check would fail after its wait.
    let held = CardHealthSnapshot {
        accel_index: u32::MAX, module_id: 0, status: "Operational".into(), hard_reset_cnt: 0,
    };
    check_released(&[held], true).unwrap();
}
