// SPDX-License-Identifier: MIT OR Apache-2.0
//! Exhaustive offline BFS model checker for Gaudi 2 card-started multi-card
//! exchanges.
//!
//! Models pipelined NIC `ARC_CQ` slots, per-lane 3-bank trigger SOBs
//! (`trig[lane][0..3]`), 2-bank alternating arrival SOBs (`arr[0..2]`), on-card
//! signed-subtract clears, arbitrary per-port delivery interleavings across
//! peers and across the 3 `sub_nic` lanes (strictly FIFO per single `(from, to,
//! lane)` QP), delayed RoCE ACK / `local_ack_sob` retirement at program drain,
//! send/receive buffer lifetimes, and back-to-back program switches (`N = 0`,
//! `N = 1`, odd `N`, even `N`, mixed 1-port and 3-port sizes).
//!
//! Uses exact card-permutation symmetry reduction (`S_C` quotient: 2!/3!/4!)
//! with zero loss of soundness or reachability.
//!
//! Asserts across EVERY reachable interleaving:
//! 1. No early send (NIC port never fires before its own `ExternalSignal`).
//! 2. No lost or misattributed arrival (`arr` never receives a wrong-exchange
//!    or wrong-program arrival and never loses a valid early arrival to a clear).
//! 3. No send buffer overwritten while still unread by local NIC or awaiting
//!    `local_ack_sob` retirement.
//! 4. No receive buffer overwritten while in use by local compute.
//! 5. No deadlock (every non-terminal state has an enabled step, and every
//!    terminal state finishes all programs cleanly with `arr == [0, 0]`).
//!
//! Negative tests deliberately re-enable the original A1, A2, A3, A4, and
//! cross-step receive-buffer bugs and assert that the model checker catches
//! each one with the exact expected violation.

use g2cf_proto::network::sm2::{SOB_ADD_ONE, SobHwError, sob_apply_write, sob_set, sob_sub};
use std::collections::{HashSet, VecDeque};

const MAX_CARDS: usize = 4;
const MAX_LANES: usize = 3;
const MAX_BUFS: usize = 4;

/// One prepared exchange inside a program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ExchangeSpec {
    /// Bitmask of active `sub_nic` lanes in `{0, 1, 2}` (e.g. `0b001` 1-port, `0b111` 3-port).
    lane_mask: u8,
    /// Local send buffer slot index (`0..MAX_BUFS`).
    tx_buf: u8,
    /// Local receive buffer slot index (`0..MAX_BUFS`).
    rx_buf: u8,
    /// Whether this is an auto-appended signal-only closing exchange (`E_close`).
    is_closing: bool,
}

/// One prepared program in a sequence of back-to-back launches.
#[derive(Clone, Debug)]
struct ProgramSpec {
    /// User exchanges (`N` may be `0`, `1`, odd, or even).
    exchanges: Vec<ExchangeSpec>,
    /// Optional buffer read/written by an `N = 0` compute-only program.
    zero_exch_buf: Option<u8>,
}

/// Compiled (immutable) per-program exchange table after applying the boundary rule.
#[derive(Clone, Debug)]
struct CompiledProgram {
    exchanges: Vec<ExchangeSpec>,
    /// For each exchange `k` and lane `s`, the trigger bank `(trig_lane, trig_bank)` it uses.
    trig_slot: Vec<[(u8, u8); MAX_LANES]>,
    /// For each lane `s`, the ordered list of exchange indices `k` where lane `s` is active.
    lane_active_exchanges: [Vec<u8>; MAX_LANES],
    /// Optional buffer accessed when `exchanges.is_empty()` (`N == 0`).
    zero_exch_buf: Option<u8>,
}

#[derive(Clone, Copy, Debug)]
struct ModelConfig {
    num_cards: usize,
    /// `true` = fixed per-lane 3-bank `trig[lane][a(lane) % 3]`;
    /// `false` = old buggy global 3-bank `trig[k % 3]` with SKIP (A1).
    per_lane_trig: bool,
    /// `true` = buggy A1 alternative where skipping ports ALSO wait on global `trig[k % 3]`
    /// (deadlocks because `ExternalWait(k+1)` clears `trig[k]` without waiting for skipping ports!).
    buggy_skip_waits_global_trig: bool,
    /// `true` = append 1 signal-only closing exchange on odd `N >= 1` (A2 fix);
    /// `false` = allow odd `N` without closing exchange (A2 bug).
    even_closing: bool,
    /// `false` = fixed (host never clears `arr[0..1]` between programs, A3 fix);
    /// `true` = old buggy drain clears `arr[0..1] = 0` between programs (A3 bug).
    buggy_clear_arr_at_drain: bool,
    /// `true` = host waits for `local_ack_sob` (all `TXE` sends retired) before next launch (A4 fix);
    /// `false` = next program launches immediately after `ARC_CQ` idle without waiting for ACKs (A4 bug).
    wait_local_ack_at_drain: bool,
    /// `true` = buggy compute overwrites `tx_buf[k]` right after `ExternalWait(k)` before `ExternalWait(k+1)` (A4 bug).
    buggy_overwrite_tx_after_wait_k: bool,
    /// Optional faulty SOB decrement word (e.g. `Some(0x8000_7fff)` from the HL-225 Run 2 hard reset).
    buggy_arr_dec_word: Option<u32>,
    /// `true` = simulate a premature host clear of `arr[bank] = 0` immediately before a parked `-T_k` executes (underflow -> card reset).
    buggy_premature_clear_arr_before_dec: bool,
    /// `true` = omit host clearing of `local_ack_sob` at program drain (overflow across sessions -> card reset).
    buggy_skip_clear_local_ack: bool,
    /// Initial `local_ack_sob` value (normally 0; set near `32_767` in wrap/overflow tests).
    initial_local_ack_sob: u16,
    /// Initial `arr[0]` value (normally 0; set to `32_767` to model a buggy high drain write with late arrival).
    initial_arr0: u16,
    /// Hard cap on canonical BFS states.
    max_states: usize,
}

impl ModelConfig {
    fn fixed(num_cards: usize) -> Self {
        Self {
            num_cards,
            per_lane_trig: true,
            buggy_skip_waits_global_trig: false,
            even_closing: true,
            buggy_clear_arr_at_drain: false,
            wait_local_ack_at_drain: true,
            buggy_overwrite_tx_after_wait_k: false,
            buggy_arr_dec_word: None,
            buggy_premature_clear_arr_before_dec: false,
            buggy_skip_clear_local_ack: false,
            initial_local_ack_sob: 0,
            initial_arr0: 0,
            max_states: 300_000,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Violation {
    EarlySend {
        card: usize,
        peer: usize,
        lane: usize,
        prog: u8,
        exchange: u8,
        signaled_so_far: u8,
    },
    MisattributedArrival {
        to: usize,
        from: usize,
        lane: usize,
        bank: usize,
        pkt: (u8, u8),
        expected: Option<(u8, u8)>,
    },
    LostArrival {
        card: usize,
        prog: u8,
        bank: usize,
        wiped_count: u16,
    },
    SobCardReset {
        card: usize,
        sob: &'static str,
        err: SobHwError,
    },
    TxBufferOverwrite {
        card: usize,
        buf: u8,
        reason: &'static str,
    },
    RxBufferOverwrite {
        to: usize,
        from: usize,
        buf: u8,
        prog: u8,
        exchange: u8,
    },
    StaleRxRead {
        card: usize,
        buf: u8,
        expected: (u8, u8),
        found: (u8, u8),
    },
    UnexpectedOddBankResidual {
        card: usize,
        prog: u8,
        arr1: u16,
    },
    Deadlock {
        states_explored: usize,
    },
    StateCapExceeded {
        max_states: usize,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum ComputePhase {
    /// Ready to launch `prog_idx` (or done if `prog_idx == num_progs`).
    Idle,
    /// Running an `N = 0` compute-only program.
    ZeroExchBody,
    /// Preparing `tx_buf[k]` and emitting `ExternalSignal(k)` (raises `trig` SOBs).
    ExtSignal(u8),
    /// Waiting on `ExternalWait(k)` (`arr[k & 1] >= T_k`).
    ExtWait(u8),
    /// Running post-exchange compute reading `rx_buf[k]`.
    PostLayer(u8),
    /// Program compute finished; waiting for local NIC ARCs + ACKs before next program.
    Drain,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct CardState {
    prog_idx: u8,
    phase: ComputePhase,
    /// Count of `ExternalSignal`s already emitted in `prog_idx` (`0..=M`).
    signaled: u8,
    /// Per-lane 3-bank trigger SOBs (`trig[lane][bank]`, 15-bit hardware counter `0..=32_767`).
    /// In old global buggy mode, only `trig[0][0..3]` is used.
    trig: [[u16; 3]; MAX_LANES],
    /// 2-bank alternating arrival SOBs (`arr[0]`, `arr[1]`, 15-bit hardware counter `0..=32_767`).
    arr: [u16; 2],
    /// Representative per-card `local_ack_sob` counter (`0..=32_767`), incremented on
    /// `LOCAL_SOB`-tagged final sends and cleared to 0 by the host at program drain.
    local_ack_sob: u16,
    /// Pipelined NIC `ARC_CQ` cursor per `(peer, lane)` into `lane_active_exchanges`.
    port_cursor: [[u8; MAX_LANES]; MAX_CARDS],
    /// Bitmask of `tx_buf` slots whose final-exchange RoCE ACK (`local_ack_sob`)
    /// has not yet retired at program drain.
    final_tx_ack_pending: u8,
    /// Generation `(prog_idx, exchange_idx)` currently held in each `rx_buf` slot.
    rx_gen: [(u8, u8); MAX_BUFS],
    /// Receive buffer slot currently being read by compute (`0xff` = none).
    rx_reading_buf: u8,
}

impl CardState {
    fn new() -> Self {
        Self {
            prog_idx: 0,
            phase: ComputePhase::Idle,
            signaled: 0,
            trig: [[0; 3]; MAX_LANES],
            arr: [0; 2],
            local_ack_sob: 0,
            port_cursor: [[0; MAX_LANES]; MAX_CARDS],
            final_tx_ack_pending: 0,
            rx_gen: [(0xff, 0xff); MAX_BUFS],
            rx_reading_buf: 0xff,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct GlobalState {
    cards: [CardState; MAX_CARDS],
}

/// Exact symmetry reduction over identical cards (all `n_cards` cards execute the
/// same symmetric all-to-all program sequence). Maps `st` to its lexicographically
/// smallest card-permutation representative (`2! / 3! / 4!` quotient) with zero
/// loss of soundness or reachability.
fn canonicalize(st: &GlobalState, n_cards: usize) -> GlobalState {
    const PERMS_2: [[usize; 4]; 2] = [[0, 1, 2, 3], [1, 0, 2, 3]];
    const PERMS_3: [[usize; 4]; 6] = [
        [0, 1, 2, 3],
        [0, 2, 1, 3],
        [1, 0, 2, 3],
        [1, 2, 0, 3],
        [2, 0, 1, 3],
        [2, 1, 0, 3],
    ];
    const PERMS_4: [[usize; 4]; 24] = [
        [0, 1, 2, 3], [0, 1, 3, 2], [0, 2, 1, 3], [0, 2, 3, 1], [0, 3, 1, 2], [0, 3, 2, 1],
        [1, 0, 2, 3], [1, 0, 3, 2], [1, 2, 0, 3], [1, 2, 3, 0], [1, 3, 0, 2], [1, 3, 2, 0],
        [2, 0, 1, 3], [2, 0, 3, 1], [2, 1, 0, 3], [2, 1, 3, 0], [2, 3, 0, 1], [2, 3, 1, 0],
        [3, 0, 1, 2], [3, 0, 2, 1], [3, 1, 0, 2], [3, 1, 2, 0], [3, 2, 0, 1], [3, 2, 1, 0],
    ];
    let perms: &[[usize; 4]] = match n_cards {
        2 => &PERMS_2,
        3 => &PERMS_3,
        4 => &PERMS_4,
        _ => unreachable!(),
    };
    let mut best = *st;
    for perm in &perms[1..] {
        let mut cand = GlobalState {
            cards: [CardState::new(); MAX_CARDS],
        };
        for new_c in 0..n_cards {
            let old_c = perm[new_c];
            let mut cs = st.cards[old_c];
            let mut new_cur = [[0u8; MAX_LANES]; MAX_CARDS];
            for new_p in 0..n_cards {
                new_cur[new_p] = cs.port_cursor[perm[new_p]];
            }
            cs.port_cursor = new_cur;
            cand.cards[new_c] = cs;
        }
        if cand < best {
            best = cand;
        }
    }
    best
}

fn compile_programs(specs: &[ProgramSpec], cfg: &ModelConfig) -> Vec<CompiledProgram> {
    specs
        .iter()
        .map(|spec| {
            let mut ex = spec.exchanges.clone();
            if cfg.even_closing && !ex.is_empty() && (ex.len() % 2 == 1) {
                // Append 1 signal-only closing exchange on lane 0 using dedicated
                // dummy scratch slot 3 so parity M is even.
                ex.push(ExchangeSpec {
                    lane_mask: 0b001,
                    tx_buf: 3,
                    rx_buf: 3,
                    is_closing: true,
                });
            }
            let mut lane_cnt = [0u8; MAX_LANES];
            let mut trig_slot = Vec::with_capacity(ex.len());
            let mut lane_active: [Vec<u8>; MAX_LANES] = [Vec::new(), Vec::new(), Vec::new()];
            for (k, e) in ex.iter().enumerate() {
                assert!(e.lane_mask != 0 && (e.lane_mask & !0b111) == 0);
                let mut slots = [(0u8, 0u8); MAX_LANES];
                for lane in 0..MAX_LANES {
                    if (e.lane_mask & (1u8 << lane)) != 0 {
                        lane_active[lane].push(k as u8);
                        if cfg.per_lane_trig {
                            slots[lane] = (lane as u8, lane_cnt[lane] % 3);
                            lane_cnt[lane] += 1;
                        } else {
                            // Old buggy A1 scheme: global trig[k % 3].
                            slots[lane] = (0, (k % 3) as u8);
                        }
                    } else if cfg.buggy_skip_waits_global_trig {
                        // Buggy A1 alternative: skipping port also waits on global trig[k % 3].
                        lane_active[lane].push(k as u8);
                        slots[lane] = (0, (k % 3) as u8);
                    }
                }
                trig_slot.push(slots);
            }
            CompiledProgram {
                exchanges: ex,
                trig_slot,
                lane_active_exchanges: lane_active,
                zero_exch_buf: spec.zero_exch_buf,
            }
        })
        .collect()
}

/// Return the next unconsumed `(prog_idx, exchange_idx)` on `card` that uses
/// arrival bank `bank` (`exchange_idx & 1 == bank`). Any incoming packet into
/// `arr[bank]` with a different `(prog, k)` is a misattributed arrival!
fn next_expected_on_bank(
    card: &CardState,
    progs: &[CompiledProgram],
    bank: usize,
) -> Option<(u8, u8)> {
    let mut p = usize::from(card.prog_idx);
    let mut k_start: usize = match card.phase {
        ComputePhase::Idle | ComputePhase::ZeroExchBody => 0,
        ComputePhase::ExtSignal(k) | ComputePhase::ExtWait(k) => usize::from(k),
        ComputePhase::PostLayer(k) => usize::from(k) + 1,
        ComputePhase::Drain => {
            p += 1;
            0
        }
    };
    while p < progs.len() {
        let m = progs[p].exchanges.len();
        for k in k_start..m {
            if (k & 1) == bank {
                return Some((p as u8, k as u8));
            }
        }
        p += 1;
        k_start = 0;
    }
    None
}

/// True if any local NIC port on `card` still has an already-signaled but not-yet-delivered
/// exchange reading `buf` (catches A4 overwrites before `TXE` finishes reading `buf`).
fn has_unread_local_tx(
    card: &CardState,
    prog: &CompiledProgram,
    card_idx: usize,
    num_cards: usize,
    buf: u8,
) -> bool {
    for peer in 0..num_cards {
        if peer == card_idx {
            continue;
        }
        for lane in 0..MAX_LANES {
            let cur = usize::from(card.port_cursor[peer][lane]);
            let active = &prog.lane_active_exchanges[lane];
            for &k in active.get(cur..).unwrap_or(&[]) {
                if k < card.signaled && prog.exchanges[usize::from(k)].tx_buf == buf {
                    return true;
                }
            }
        }
    }
    false
}

fn all_ports_finished_program(
    card: &CardState,
    prog: &CompiledProgram,
    card_idx: usize,
    num_cards: usize,
) -> bool {
    for (peer, cursors) in card.port_cursor.iter().enumerate().take(num_cards) {
        if peer == card_idx {
            continue;
        }
        for (lane, &cur) in cursors.iter().enumerate() {
            if usize::from(cur) < prog.lane_active_exchanges[lane].len() {
                return false;
            }
        }
    }
    true
}

fn apply_sob(
    slot: &mut u16,
    raw: u32,
    card: usize,
    sob: &'static str,
) -> Result<(), Violation> {
    match sob_apply_write(*slot, raw) {
        Ok(next) => {
            *slot = next;
            Ok(())
        }
        Err(err) => Err(Violation::SobCardReset { card, sob, err }),
    }
}

/// Exhaustively explore ALL reachable interleavings of `specs` under `cfg`.
/// Returns `Ok(canonical_states_explored)` if zero violations and zero deadlocks exist.
fn explore_exhaustive(specs: &[ProgramSpec], cfg: &ModelConfig) -> Result<usize, Violation> {
    assert!((2..=MAX_CARDS).contains(&cfg.num_cards));
    let progs = compile_programs(specs, cfg);
    let mut init_raw = GlobalState {
        cards: [CardState::new(); MAX_CARDS],
    };
    for card in init_raw.cards.iter_mut().take(cfg.num_cards) {
        card.local_ack_sob = cfg.initial_local_ack_sob;
        card.arr[0] = cfg.initial_arr0;
    }
    let init = canonicalize(&init_raw, cfg.num_cards);

    let mut visited: HashSet<GlobalState> = HashSet::new();
    let mut queue: VecDeque<GlobalState> = VecDeque::new();
    visited.insert(init);
    queue.push_back(init);

    let n_cards = cfg.num_cards;
    let n_progs = progs.len() as u8;
    let enqueue = |next: GlobalState,
                   visited: &mut HashSet<GlobalState>,
                   queue: &mut VecDeque<GlobalState>|
     -> Result<(), Violation> {
        let canon = canonicalize(&next, n_cards);
        if visited.insert(canon) {
            if visited.len() > cfg.max_states {
                return Err(Violation::StateCapExceeded {
                    max_states: cfg.max_states,
                });
            }
            queue.push_back(canon);
        }
        Ok(())
    };

    while let Some(st) = queue.pop_front() {
        let all_done = (0..n_cards).all(|c| {
            st.cards[c].prog_idx == n_progs && st.cards[c].phase == ComputePhase::Idle
        });
        if all_done {
            for (c, cs) in st.cards.iter().enumerate().take(n_cards) {
                if cs.arr != [0, 0] {
                    return Err(Violation::UnexpectedOddBankResidual {
                        card: c,
                        prog: n_progs,
                        arr1: cs.arr[0] | cs.arr[1],
                    });
                }
            }
            continue;
        }

        let mut progressed = false;

        // 1. Compute / host transitions per card.
        for c in 0..n_cards {
            let cs = st.cards[c];
            if cs.prog_idx == n_progs {
                continue;
            }
            let prog = &progs[usize::from(cs.prog_idx)];
            match cs.phase {
                ComputePhase::Idle => {
                    let mut next = st;
                    let nc = &mut next.cards[c];
                    nc.signaled = 0;
                    nc.port_cursor = [[0; MAX_LANES]; MAX_CARDS];
                    if prog.exchanges.is_empty() {
                        // N = 0 compute-only program: touches ZERO network state.
                        nc.rx_reading_buf = prog.zero_exch_buf.unwrap_or(0xff);
                        nc.phase = ComputePhase::ZeroExchBody;
                    } else {
                        nc.phase = ComputePhase::ExtSignal(0);
                    }
                    progressed = true;
                    enqueue(next, &mut visited, &mut queue)?;
                }
                ComputePhase::ZeroExchBody => {
                    let mut next = st;
                    let nc = &mut next.cards[c];
                    nc.rx_reading_buf = 0xff;
                    nc.prog_idx += 1;
                    nc.phase = ComputePhase::Idle;
                    progressed = true;
                    enqueue(next, &mut visited, &mut queue)?;
                }
                ComputePhase::ExtSignal(k) => {
                    let ex = prog.exchanges[usize::from(k)];
                    let buf = ex.tx_buf;
                    if (cs.final_tx_ack_pending & (1u8 << buf)) != 0 {
                        return Err(Violation::TxBufferOverwrite {
                            card: c,
                            buf,
                            reason: "ExtSignal overwrote tx_buf before prior program's local_ack_sob retired TXE",
                        });
                    }
                    if has_unread_local_tx(&cs, prog, c, n_cards, buf) {
                        return Err(Violation::TxBufferOverwrite {
                            card: c,
                            buf,
                            reason: "ExtSignal overwrote tx_buf while prior local send was still unread by TXE",
                        });
                    }
                    let mut next = st;
                    let nc = &mut next.cards[c];
                    for (lane, &(tl, tb)) in prog.trig_slot[usize::from(k)].iter().enumerate() {
                        if (ex.lane_mask & (1u8 << lane)) != 0 {
                            apply_sob(
                                &mut nc.trig[usize::from(tl)][usize::from(tb)],
                                SOB_ADD_ONE,
                                c,
                                "trig",
                            )?;
                        }
                    }
                    nc.signaled = k + 1;
                    nc.phase = ComputePhase::ExtWait(k);
                    progressed = true;
                    enqueue(next, &mut visited, &mut queue)?;
                }
                ComputePhase::ExtWait(k) => {
                    let ex = prog.exchanges[usize::from(k)];
                    let bank = usize::from(k & 1);
                    let stripes = ex.lane_mask.count_ones() as u16;
                    let target = stripes * ((n_cards - 1) as u16);
                    if cs.arr[bank] >= target {
                        let mut next = st;
                        let nc = &mut next.cards[c];
                        // Optional negative test: host clears arr[bank]=0 right before parked -T_k runs!
                        if cfg.buggy_premature_clear_arr_before_dec {
                            apply_sob(&mut nc.arr[bank], sob_set(0).unwrap(), c, "arr")?;
                        }
                        // Signed 16-bit subtraction of exact T_k (never blind zeroing).
                        let dec_word = cfg
                            .buggy_arr_dec_word
                            .unwrap_or_else(|| sob_sub(target).unwrap());
                        apply_sob(&mut nc.arr[bank], dec_word, c, "arr")?;
                        // Clear trigger SOBs of exchange k - 1 (if k >= 1).
                        if k >= 1 {
                            let prev = prog.exchanges[usize::from(k - 1)];
                            for (lane, &(tl, tb)) in
                                prog.trig_slot[usize::from(k - 1)].iter().enumerate()
                            {
                                if (prev.lane_mask & (1u8 << lane)) != 0 {
                                    apply_sob(
                                        &mut nc.trig[usize::from(tl)][usize::from(tb)],
                                        sob_set(0).unwrap(),
                                        c,
                                        "trig",
                                    )?;
                                }
                            }
                        }
                        if !ex.is_closing {
                            nc.rx_reading_buf = ex.rx_buf;
                        }
                        nc.phase = ComputePhase::PostLayer(k);
                        progressed = true;
                        enqueue(next, &mut visited, &mut queue)?;
                    }
                }
                ComputePhase::PostLayer(k) => {
                    let ex = prog.exchanges[usize::from(k)];
                    if !ex.is_closing {
                        let got = cs.rx_gen[usize::from(ex.rx_buf)];
                        if got != (cs.prog_idx, k) {
                            return Err(Violation::StaleRxRead {
                                card: c,
                                buf: ex.rx_buf,
                                expected: (cs.prog_idx, k),
                                found: got,
                            });
                        }
                    }
                    // Optional negative-test injection for A4: overwrite tx_buf[k] right after ExtWait(k).
                    if cfg.buggy_overwrite_tx_after_wait_k && !ex.is_closing {
                        let buf = ex.tx_buf;
                        if has_unread_local_tx(&cs, prog, c, n_cards, buf) {
                            return Err(Violation::TxBufferOverwrite {
                                card: c,
                                buf,
                                reason: "PostLayer(k) overwrote tx_buf[k] before ExternalWait(k+1)",
                            });
                        }
                    }
                    let mut next = st;
                    let nc = &mut next.cards[c];
                    nc.rx_reading_buf = 0xff;
                    if usize::from(k) + 1 < prog.exchanges.len() {
                        nc.phase = ComputePhase::ExtSignal(k + 1);
                    } else {
                        nc.phase = ComputePhase::Drain;
                    }
                    progressed = true;
                    enqueue(next, &mut visited, &mut queue)?;
                }
                ComputePhase::Drain => {
                    let ports_done = all_ports_finished_program(&cs, prog, c, n_cards);
                    // Delayed RoCE ACK / local_ack_sob retirement transition once all ports fired.
                    if ports_done && cs.final_tx_ack_pending != 0 {
                        let mut acked = st;
                        apply_sob(
                            &mut acked.cards[c].local_ack_sob,
                            SOB_ADD_ONE,
                            c,
                            "local_ack_sob",
                        )?;
                        acked.cards[c].final_tx_ack_pending = 0;
                        progressed = true;
                        enqueue(acked, &mut visited, &mut queue)?;
                    }
                    let acks_done = !cfg.wait_local_ack_at_drain || cs.final_tx_ack_pending == 0;
                    if ports_done && acks_done {
                        if cfg.even_closing && cs.arr[1] != 0 {
                            return Err(Violation::UnexpectedOddBankResidual {
                                card: c,
                                prog: cs.prog_idx,
                                arr1: cs.arr[1],
                            });
                        }
                        let mut next = st;
                        let nc = &mut next.cards[c];
                        if cfg.buggy_clear_arr_at_drain {
                            for (b, slot) in nc.arr.iter_mut().enumerate() {
                                if *slot != 0 {
                                    return Err(Violation::LostArrival {
                                        card: c,
                                        prog: cs.prog_idx,
                                        bank: b,
                                        wiped_count: *slot,
                                    });
                                }
                                apply_sob(slot, sob_set(0).unwrap(), c, "arr")?;
                            }
                        }
                        // Clear card-local trigger SOBs only (never arr!), and clear local_ack_sob
                        // after all sends drained so multi-million-exchange sessions never overflow.
                        for lane_arr in &mut nc.trig {
                            for slot in lane_arr {
                                apply_sob(slot, sob_set(0).unwrap(), c, "trig")?;
                            }
                        }
                        if !cfg.buggy_skip_clear_local_ack {
                            apply_sob(&mut nc.local_ack_sob, sob_set(0).unwrap(), c, "local_ack_sob")?;
                        }
                        nc.prog_idx += 1;
                        nc.phase = ComputePhase::Idle;
                        progressed = true;
                        enqueue(next, &mut visited, &mut queue)?;
                    }
                }
            }
        }

        // 2. Pipelined NIC QMAN fire + per-port FIFO wire delivery per (card, peer, lane).
        for c in 0..n_cards {
            let cs = st.cards[c];
            if cs.prog_idx == n_progs
                || matches!(cs.phase, ComputePhase::Idle | ComputePhase::ZeroExchBody)
            {
                continue;
            }
            let prog = &progs[usize::from(cs.prog_idx)];
            for peer in 0..n_cards {
                if peer == c {
                    continue;
                }
                for lane in 0..MAX_LANES {
                    let cur = usize::from(cs.port_cursor[peer][lane]);
                    let active = &prog.lane_active_exchanges[lane];
                    if cur >= active.len() {
                        continue;
                    }
                    let k = active[cur];
                    let (tl, tb) = prog.trig_slot[usize::from(k)][lane];
                    if cs.trig[usize::from(tl)][usize::from(tb)] == 0 {
                        continue;
                    }
                    // Assert no early send (catches A1!).
                    if k >= cs.signaled {
                        return Err(Violation::EarlySend {
                            card: c,
                            peer,
                            lane,
                            prog: cs.prog_idx,
                            exchange: k,
                            signaled_so_far: cs.signaled,
                        });
                    }
                    let ex = prog.exchanges[usize::from(k)];
                    let is_skip = (ex.lane_mask & (1u8 << lane)) == 0;
                    if is_skip {
                        // Buggy skip-waits-on-global-trig: port consumes trigger without sending.
                        let mut next = st;
                        next.cards[c].port_cursor[peer][lane] += 1;
                        progressed = true;
                        enqueue(next, &mut visited, &mut queue)?;
                        continue;
                    }
                    let bank = usize::from(k & 1);
                    // Assert receive buffer on `peer` is not currently read by compute.
                    if !ex.is_closing && st.cards[peer].rx_reading_buf == ex.rx_buf {
                        return Err(Violation::RxBufferOverwrite {
                            to: peer,
                            from: c,
                            buf: ex.rx_buf,
                            prog: cs.prog_idx,
                            exchange: k,
                        });
                    }
                    // Assert arrival matches exact next unconsumed exchange on `peer.arr[bank]` (catches A2!).
                    let expected = next_expected_on_bank(&st.cards[peer], &progs, bank);
                    if expected != Some((cs.prog_idx, k)) {
                        return Err(Violation::MisattributedArrival {
                            to: peer,
                            from: c,
                            lane,
                            bank,
                            pkt: (cs.prog_idx, k),
                            expected,
                        });
                    }

                    let mut next = st;
                    next.cards[c].port_cursor[peer][lane] += 1;
                    // Track program's final exchange send buffer (no subsequent ExternalWait
                    // inside this program!) until local_ack_sob retires at Drain.
                    if usize::from(k) + 1 == prog.exchanges.len() && !ex.is_closing {
                        next.cards[c].final_tx_ack_pending |= 1u8 << ex.tx_buf;
                    }
                    if !ex.is_closing {
                        next.cards[peer].rx_gen[usize::from(ex.rx_buf)] = (cs.prog_idx, k);
                    }
                    apply_sob(&mut next.cards[peer].arr[bank], SOB_ADD_ONE, peer, "arr")?;
                    progressed = true;
                    enqueue(next, &mut visited, &mut queue)?;
                }
            }
        }

        if !progressed {
            return Err(Violation::Deadlock {
                states_explored: visited.len(),
            });
        }
    }

    Ok(visited.len())
}

fn ex(lane_mask: u8, tx_buf: u8, rx_buf: u8) -> ExchangeSpec {
    ExchangeSpec {
        lane_mask,
        tx_buf,
        rx_buf,
        is_closing: false,
    }
}

// ==================== NEGATIVE TESTS (OLD BUGS MUST FAIL) ====================

#[test]
fn negative_a1_global_trig_with_skip_causes_early_send() {
    // Default <= 8 KiB round-robin (lane 0, 1, 2, 0): port on lane 0 skips k=1,2
    // and arms k=3 on global trig[0] while trig[0] is still non-zero from k=0!
    let progs = vec![ProgramSpec {
        exchanges: vec![
            ex(0b001, 0, 0),
            ex(0b010, 1, 1),
            ex(0b100, 0, 0),
            ex(0b001, 1, 1),
        ],
        zero_exch_buf: None,
    }];
    let mut cfg = ModelConfig::fixed(2);
    cfg.per_lane_trig = false;
    let err = explore_exhaustive(&progs, &cfg).unwrap_err();
    assert!(
        matches!(err, Violation::EarlySend { exchange: 3, .. }),
        "expected EarlySend on exchange 3 for A1 bug, got {err:?}"
    );
}

#[test]
fn negative_a1_skip_waiting_on_global_trig_deadlocks() {
    // Even if skipping ports wait on global trig[k % 3], ExternalWait(k+1) clears
    // trig[k % 3] as soon as active ports finish k, before a slow skipping port
    // wakes — causing the skipping port to miss the trigger and deadlock!
    let progs = vec![ProgramSpec {
        exchanges: vec![ex(0b001, 0, 0), ex(0b010, 1, 1)],
        zero_exch_buf: None,
    }];
    let mut cfg = ModelConfig::fixed(2);
    cfg.per_lane_trig = false;
    cfg.buggy_skip_waits_global_trig = true;
    let err = explore_exhaustive(&progs, &cfg).unwrap_err();
    assert!(
        matches!(err, Violation::Deadlock { .. }),
        "expected Deadlock when SKIP waits on global trig, got {err:?}"
    );
}

#[test]
fn negative_a2_odd_n_without_closing_exchange_fails_on_2_and_3_cards() {
    let progs = vec![
        ProgramSpec {
            exchanges: vec![ex(0b001, 0, 0)],
            zero_exch_buf: None,
        },
        ProgramSpec {
            exchanges: vec![ex(0b001, 1, 1), ex(0b010, 0, 0)],
            zero_exch_buf: None,
        },
    ];
    for num_cards in [2usize, 3] {
        let mut cfg = ModelConfig::fixed(num_cards);
        cfg.even_closing = false;
        let err = explore_exhaustive(&progs, &cfg).unwrap_err();
        assert!(
            matches!(err, Violation::MisattributedArrival { bank: 0, .. }),
            "expected MisattributedArrival on bank 0 for A2 bug ({num_cards} cards), got {err:?}"
        );
    }
}

#[test]
fn negative_a3_clearing_arr_between_programs_loses_early_arrival() {
    let progs = vec![
        ProgramSpec {
            exchanges: vec![ex(0b001, 0, 0), ex(0b010, 1, 1)],
            zero_exch_buf: None,
        },
        ProgramSpec {
            exchanges: vec![ex(0b001, 0, 0), ex(0b010, 1, 1)],
            zero_exch_buf: None,
        },
    ];
    let mut cfg = ModelConfig::fixed(2);
    cfg.buggy_clear_arr_at_drain = true;
    let err = explore_exhaustive(&progs, &cfg).unwrap_err();
    assert!(
        matches!(err, Violation::LostArrival { bank: 0, .. }),
        "expected LostArrival on bank 0 for A3 bug, got {err:?}"
    );
}

#[test]
fn negative_a4_overwriting_tx_buf_after_wait_k_and_without_drain_ack_fails() {
    // Intra-program A4: PostLayer(0) overwrites tx_buf[0] after ExternalWait(0)
    // before ExternalWait(1) proves our own NIC finished sending exchange 0.
    let progs = vec![ProgramSpec {
        exchanges: vec![ex(0b001, 0, 0), ex(0b010, 1, 1)],
        zero_exch_buf: None,
    }];
    let mut cfg = ModelConfig::fixed(2);
    cfg.buggy_overwrite_tx_after_wait_k = true;
    let err = explore_exhaustive(&progs, &cfg).unwrap_err();
    assert!(
        matches!(err, Violation::TxBufferOverwrite { buf: 0, .. }),
        "expected TxBufferOverwrite on buf 0 for intra-program A4 bug, got {err:?}"
    );

    // Cross-program A4: launching next program without waiting for local_ack_sob
    // lets ExtSignal(0) overwrite tx_buf of previous program's final exchange while TXE/ACK pending.
    let progs_cross = vec![
        ProgramSpec {
            exchanges: vec![ex(0b001, 0, 0), ex(0b010, 1, 1)],
            zero_exch_buf: None,
        },
        ProgramSpec {
            exchanges: vec![ex(0b001, 1, 0), ex(0b010, 0, 1)],
            zero_exch_buf: None,
        },
    ];
    let mut cfg2 = ModelConfig::fixed(2);
    cfg2.wait_local_ack_at_drain = false;
    let err2 = explore_exhaustive(&progs_cross, &cfg2).unwrap_err();
    assert!(
        matches!(err2, Violation::TxBufferOverwrite { buf: 1, .. }),
        "expected TxBufferOverwrite on buf 1 for cross-program A4 bug, got {err2:?}"
    );
}

#[test]
fn negative_d5_cross_step_rx_alias_and_zero_n_alias_overwrite_buffers() {
    // Case 1: Program 0's tail reads rx_buf=1; Program 1 exchange 0 targets rx_buf=1.
    let progs = vec![
        ProgramSpec {
            exchanges: vec![ex(0b001, 0, 0), ex(0b010, 1, 1)],
            zero_exch_buf: None,
        },
        ProgramSpec {
            exchanges: vec![ex(0b001, 0, 1), ex(0b010, 1, 0)],
            zero_exch_buf: None,
        },
    ];
    let err = explore_exhaustive(&progs, &ModelConfig::fixed(2)).unwrap_err();
    assert!(
        matches!(err, Violation::RxBufferOverwrite { buf: 1, .. }),
        "expected RxBufferOverwrite on buf 1 for cross-step alias, got {err:?}"
    );

    // Case 2: Intervening N=0 program accesses buf 0 while next program's exchange 0 targets rx_buf=0!
    let progs_zero = vec![
        ProgramSpec {
            exchanges: vec![ex(0b001, 0, 0), ex(0b010, 1, 1)],
            zero_exch_buf: None,
        },
        ProgramSpec {
            exchanges: vec![],
            zero_exch_buf: Some(0),
        },
        ProgramSpec {
            exchanges: vec![ex(0b001, 0, 0), ex(0b010, 1, 1)],
            zero_exch_buf: None,
        },
    ];
    let err2 = explore_exhaustive(&progs_zero, &ModelConfig::fixed(2)).unwrap_err();
    assert!(
        matches!(err2, Violation::RxBufferOverwrite { buf: 0, .. }),
        "expected RxBufferOverwrite on buf 0 across N=0 program, got {err2:?}"
    );
}

#[test]
fn negative_sob_overflow_and_underflow_cause_card_reset() {
    let progs = vec![ProgramSpec {
        exchanges: vec![ex(0b001, 0, 0), ex(0b010, 1, 1)],
        zero_exch_buf: None,
    }];

    // 1. HL-225 Run 2 bug: 0x8000_7fff adds +32,767 instead of -1 -> Overflow card reset!
    let mut cfg_7fff = ModelConfig::fixed(2);
    cfg_7fff.buggy_arr_dec_word = Some(0x8000_7fff);
    let err = explore_exhaustive(&progs, &cfg_7fff).unwrap_err();
    assert!(
        matches!(
            err,
            Violation::SobCardReset {
                sob: "arr",
                err: SobHwError::Overflow { .. },
                ..
            }
        ),
        "expected SobCardReset(Overflow) for 0x8000_7fff, got {err:?}"
    );

    // 2. Premature clear of arr[bank]=0 while parked -T_k executes -> Underflow card reset!
    let mut cfg_under = ModelConfig::fixed(2);
    cfg_under.buggy_premature_clear_arr_before_dec = true;
    let err = explore_exhaustive(&progs, &cfg_under).unwrap_err();
    assert!(
        matches!(
            err,
            Violation::SobCardReset {
                sob: "arr",
                err: SobHwError::Underflow { .. },
                ..
            }
        ),
        "expected SobCardReset(Underflow) for premature arr clear, got {err:?}"
    );

    // 3. Uncleared local_ack_sob across sessions overflows at 32,767 + 1 -> Overflow card reset!
    let progs_two = vec![
        ProgramSpec {
            exchanges: vec![ex(0b001, 0, 0), ex(0b010, 1, 1)],
            zero_exch_buf: None,
        },
        ProgramSpec {
            exchanges: vec![ex(0b001, 0, 0), ex(0b010, 1, 1)],
            zero_exch_buf: None,
        },
    ];
    let mut cfg_lsob = ModelConfig::fixed(2);
    cfg_lsob.initial_local_ack_sob = 32_766;
    cfg_lsob.buggy_skip_clear_local_ack = true;
    let err = explore_exhaustive(&progs_two, &cfg_lsob).unwrap_err();
    assert!(
        matches!(
            err,
            Violation::SobCardReset {
                sob: "local_ack_sob",
                err: SobHwError::Overflow { .. },
                ..
            }
        ),
        "expected SobCardReset(Overflow) on uncleared local_ack_sob, got {err:?}"
    );
    // With host clearing at drain, even starting at 32,766 succeeds across back-to-back programs!
    cfg_lsob.buggy_skip_clear_local_ack = false;
    assert!(explore_exhaustive(&progs_two, &cfg_lsob).is_ok());

    // 4. Buggy high drain write (32,767) + late arrival (+1) -> Overflow card reset!
    let mut cfg_high = ModelConfig::fixed(2);
    cfg_high.initial_arr0 = 32_767;
    let err = explore_exhaustive(&progs, &cfg_high).unwrap_err();
    assert!(
        matches!(
            err,
            Violation::SobCardReset {
                sob: "arr",
                err: SobHwError::Overflow { .. },
                ..
            }
        ),
        "expected SobCardReset(Overflow) on high drain write + late arrival, got {err:?}"
    );
}

// ==================== POSITIVE EXHAUSTIVE PROOFS (FIXED PROTOCOL) ====================

#[test]
fn positive_2cards_4_programs_mixed_1port_3port_odd_even_and_zero_n() {
    // 4 back-to-back programs on 2 cards:
    //   P0: N=1 (odd, 1-port lane 0 -> auto-closed to M=2)
    //   P1: N=0 (compute-only, accesses buf 2 disjoint from P2's rx_buf[0]=0)
    //   P2: N=3 (odd, mixed 1-port + full 3-port 0b111 + 1-port -> auto-closed to M=4)
    //   P3: N=4 (even, mixed 1-port round-robin 0,1,2,0 — the exact A1 killer case!)
    let progs = vec![
        ProgramSpec {
            exchanges: vec![ex(0b001, 0, 0)],
            zero_exch_buf: None,
        },
        ProgramSpec {
            exchanges: vec![],
            zero_exch_buf: Some(2),
        },
        ProgramSpec {
            exchanges: vec![ex(0b001, 0, 0), ex(0b111, 1, 1), ex(0b010, 0, 0)],
            zero_exch_buf: None,
        },
        ProgramSpec {
            exchanges: vec![
                ex(0b001, 0, 0),
                ex(0b010, 1, 1),
                ex(0b100, 0, 0),
                ex(0b001, 1, 1),
            ],
            zero_exch_buf: None,
        },
    ];
    let states = explore_exhaustive(&progs, &ModelConfig::fixed(2)).unwrap();
    eprintln!("  [model] 2-card 4-prog (N=1,0,3,4 mixed 1p+3p): {states} canonical states PASS");
    assert!(states > 200);
}

#[test]
fn positive_3cards_3_programs_mixed_odd_zero_and_full_3port() {
    // 3 back-to-back programs on 3 cards:
    //   P0: N=1 (odd, 1-port lane 0 -> auto-closed to M=2)
    //   P1: N=0 (compute-only, disjoint buf 2)
    //   P2: N=2 (even, mixed 1-port lane 1 + full 3-port 0b111)
    let progs = vec![
        ProgramSpec {
            exchanges: vec![ex(0b001, 0, 0)],
            zero_exch_buf: None,
        },
        ProgramSpec {
            exchanges: vec![],
            zero_exch_buf: Some(2),
        },
        ProgramSpec {
            exchanges: vec![ex(0b010, 0, 0), ex(0b111, 1, 1)],
            zero_exch_buf: None,
        },
    ];
    let states = explore_exhaustive(&progs, &ModelConfig::fixed(3)).unwrap();
    eprintln!("  [model] 3-card 3-prog (N=1,0,2 with full 3-port): {states} canonical states PASS");
    assert!(states > 1000);
}

#[test]
fn positive_3cards_3_programs_a1_round_robin_and_odd_3port() {
    // 3 back-to-back programs on 3 cards:
    //   P0: N=4 (even, A1 killer round-robin 0,1,2,0)
    //   P1: N=1 (odd, full 3-port 0b111 -> auto-closed to M=2)
    //   P2: N=2 (even, consecutive same lane 0,0 -> tests 3-bank trig rotation)
    let progs = vec![
        ProgramSpec {
            exchanges: vec![
                ex(0b001, 0, 0),
                ex(0b010, 1, 1),
                ex(0b100, 0, 0),
                ex(0b001, 1, 1),
            ],
            zero_exch_buf: None,
        },
        ProgramSpec {
            exchanges: vec![ex(0b111, 0, 0)],
            zero_exch_buf: None,
        },
        ProgramSpec {
            exchanges: vec![ex(0b001, 0, 0), ex(0b001, 1, 1)],
            zero_exch_buf: None,
        },
    ];
    let states = explore_exhaustive(&progs, &ModelConfig::fixed(3)).unwrap();
    eprintln!("  [model] 3-card 3-prog (A1 round-robin + odd 3-port): {states} canonical states PASS");
    assert!(states > 1000);
}

#[test]
fn positive_4cards_3_programs_odd_zero_even_mixed_lanes() {
    // 3 back-to-back programs on 4 cards (exhaustive over all 4 cards' interleavings):
    //   P0: N=1 (odd, 1-port lane 0 -> auto-closed to M=2)
    //   P1: N=0 (compute-only, disjoint buf 2)
    //   P2: N=4 (even, A1 killer round-robin 0,1,2,0 across 4 cards!)
    let progs = vec![
        ProgramSpec {
            exchanges: vec![ex(0b001, 0, 0)],
            zero_exch_buf: None,
        },
        ProgramSpec {
            exchanges: vec![],
            zero_exch_buf: Some(2),
        },
        ProgramSpec {
            exchanges: vec![
                ex(0b001, 0, 0),
                ex(0b010, 1, 1),
                ex(0b100, 0, 0),
                ex(0b001, 1, 1),
            ],
            zero_exch_buf: None,
        },
    ];
    let states = explore_exhaustive(&progs, &ModelConfig::fixed(4)).unwrap();
    eprintln!("  [model] 4-card 3-prog (N=1,0,4 A1 round-robin): {states} canonical states PASS");
    assert!(states > 1000);
}
