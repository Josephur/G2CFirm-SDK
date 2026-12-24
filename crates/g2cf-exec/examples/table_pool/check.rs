// SPDX-License-Identifier: MIT OR Apache-2.0
//! Exact outputs with several tables in one page, reused slots and a full pool.
use crate::live::{BANKS, Data, Program, Result, data, switch_ns};
use g2cf_exec::{
    packets::PacketError,
    runtime::dag::{CompactSetupPolicy, DagSession},
};

/// Seven tables of 58 records in one page of 64.
const LENGTHS: [usize; 7] = [1, 2, 3, 20, 7, 5, 16];
const ROUNDS: usize = 40;
const REUSES: usize = 60;
const LONG: usize = 34;

fn space(records: usize) -> usize {
    records.next_multiple_of(2)
}

/// Table address that both ARCs accepted for the program that ran last.
fn table(s: &DagSession, p: &Program) -> Result<u64> {
    let [x, y] = s.mme_counters()?.ok_or("no Compact MME pair")?;
    let at = x.table_hbm_addr();
    if at != y.table_hbm_addr()
        || [x.table_entries, y.table_entries] != [p.slots as u32; 2]
        || [x.fault_code, y.fault_code] != [0; 2]
        || !at.is_multiple_of(128)
    {
        return Err("the ARCs did not install the expected table".into());
    }
    Ok(at)
}

/// Every table in the pool still has the bytes that its owner wrote.
fn verify(s: &mut DagSession, programs: &[Program]) -> Result<()> {
    programs.iter().try_for_each(|p| s.verify_program(&p.dag))
}

fn alternate(s: &mut DagSession, data: &Data, programs: &[Program], rounds: usize) -> Result<()> {
    let n = programs.len();
    for round in 0..rounds {
        // Other neighbors follow each other in each round.
        let step = 1 + round % (n - 1);
        let mut at = round % n;
        for _ in 0..n {
            data.check(s, &programs[at])?;
            at = (at + step) % n;
        }
    }
    Ok(())
}

pub fn run(s: &mut DagSession) -> Result<()> {
    let data = data(s)?;
    let [total, pages] = [s.total_compact_table_runs(), s.free_command_pages()];
    if total != 8192 || s.free_compact_table_runs() != total {
        return Err("unexpected table pool".into());
    }
    let mut programs = vec![];
    for (bank, slots) in LENGTHS.into_iter().enumerate() {
        programs.push(data.prepare(s, bank, slots)?);
    }
    let held: usize = LENGTHS.into_iter().map(space).sum();
    if s.free_compact_table_runs() != total - held {
        return Err("unexpected free table space".into());
    }
    let mut places = vec![];
    for p in &programs {
        data.check(s, p)?;
        places.push(table(s, p)?);
    }
    let mut sorted = places.clone();
    sorted.sort_unstable();
    sorted.dedup();
    if sorted.len() != places.len() || places.iter().any(|a| a >> 12 != places[0] >> 12) {
        return Err(format!("tables do not share one page: {places:x?}").into());
    }
    alternate(s, &data, &programs, ROUNDS)?;
    verify(s, &programs)?;
    println!(
        "CHECKED {} runs of {} tables in one page",
        ROUNDS * programs.len(),
        programs.len()
    );

    // Release the active table and prepare other records in its place. The
    // address and length stay, so only a new installation can be right.
    let mut spare = LENGTHS.len();
    for i in 0..REUSES {
        let at = i % programs.len();
        data.check(s, &programs[at])?;
        let old = programs.swap_remove(at);
        let place = table(s, &old)?;
        let slots = old.slots;
        s.release(old.dag)?;
        let p = data.prepare(s, spare, slots)?;
        spare = old.bank;
        data.check(s, &p)?;
        if table(s, &p)? != place {
            return Err("the freed slot was not reused".into());
        }
        programs.push(p);
        verify(s, &programs)?;
        alternate(s, &data, &programs, 1)?;
    }
    println!(
        "CHECKED {REUSES} reused slots, {} tables live",
        programs.len()
    );

    let all: Vec<_> = programs.iter().map(|p| &p.dag).collect();
    s.install_compact_profiles(&all)?;
    alternate(s, &data, &programs, ROUNDS)?;
    s.evict_compact_profiles()?;
    println!("CHECKED {} profile runs", ROUNDS * programs.len());

    // Fill the pool, with a table across most page ends. Each program gets
    // its own table, even where another has the same records.
    s.set_compact_setup_policy(CompactSetupPolicy {
        share_identical_tables: false,
        ..CompactSetupPolicy::default()
    })?;
    let mut long = vec![];
    let error = loop {
        let bank = LENGTHS.len() + 1 + long.len() % (BANKS - LENGTHS.len() - 1);
        match data.prepare(s, bank, LONG) {
            Ok(p) => long.push(p),
            Err(e) => break e,
        }
    };
    if error.downcast_ref() != Some(&PacketError::CompactTableSpace) {
        return Err(error);
    }
    let free = s.free_compact_table_runs();
    println!(
        "FULL {} more programs of {LONG} runs, {free} records free, largest {}",
        long.len(),
        s.largest_compact_table_runs()
    );
    if s.largest_compact_table_runs() >= LONG {
        return Err("a program that fits was refused".into());
    }
    // An identical table still needs no space.
    s.set_compact_setup_policy(CompactSetupPolicy::default())?;
    let twin = data.prepare(s, long[0].bank, LONG)?;
    if !twin.dag.shares_compact_table(&long[0].dag) || s.free_compact_table_runs() != free {
        return Err("an identical table took space".into());
    }
    data.check(s, &twin)?;
    s.release(twin.dag)?;
    let mut crossed = 0;
    for p in &long {
        data.check(s, p)?;
        let at = table(s, p)?;
        crossed += usize::from(at >> 12 != (at + 64 * LONG as u64 - 1) >> 12);
    }
    alternate(s, &data, &programs, 2)?;
    verify(s, &long)?;
    verify(s, &programs)?;
    println!("CHECKED {} programs, {crossed} cross a page", long.len());
    for p in long.into_iter().chain(programs) {
        s.release(p.dag)?;
    }
    if s.free_compact_table_runs() != total || s.free_command_pages() != pages {
        return Err("space retained".into());
    }
    s.restore_mme_passthrough()?;
    Ok(())
}

/// Same programs in both layouts. One bank stays free for the padding.
const RING: usize = BANKS - 1;
const PLACE_ROUNDS: usize = 100;

/// Time switches between tables that each have a page to themselves and
/// the same tables packed behind each other, both resident at once.
pub fn places(s: &mut DagSession, reverse: bool) -> Result<()> {
    let data = data(s)?;
    s.set_compact_setup_policy(CompactSetupPolicy {
        share_identical_tables: false,
        ..CompactSetupPolicy::default()
    })?;
    for slots in [1, 20, 34, 64] {
        let [mut paged, mut packed, mut padding] = [vec![], vec![], vec![]];
        for bank in 0..RING {
            paged.push(data.prepare(s, bank, slots)?);
            if space(slots) < 64 {
                padding.push(data.prepare(s, RING, 64 - space(slots))?);
            }
        }
        padding.push(data.prepare(s, RING, 3)?);
        for bank in 0..RING {
            packed.push(data.prepare(s, bank, slots)?);
        }
        let mut aligned = [0; 2];
        for (programs, aligned) in [&paged, &packed].into_iter().zip(&mut aligned) {
            for p in programs {
                data.check(s, p)?;
                *aligned += usize::from(table(s, p)?.is_multiple_of(4096));
            }
        }
        if aligned[0] != RING || aligned[1] > 1 {
            return Err(format!("unexpected layouts {aligned:?}").into());
        }
        let rings = [&paged, &packed].map(|v| v.iter().map(|p| &p.dag).collect::<Vec<_>>());
        for round in 0..PLACE_ROUNDS {
            for pos in 0..2 {
                let layout = pos ^ usize::from(reverse ^ (round % 2 == 1));
                let r = s.run_sequence_profiled(&rings[layout])?;
                println!(
                    "PLACE {},{slots},{},{round},{pos},{},{},{}",
                    if reverse { "reverse" } else { "forward" },
                    ["page", "packed"][layout],
                    switch_ns(&r),
                    r.wall.as_nanos(),
                    r.validation.as_nanos()
                );
            }
        }
        for p in paged.into_iter().chain(packed).chain(padding) {
            data.check(s, &p)?;
            s.verify_program(&p.dag)?;
            s.release(p.dag)?;
        }
        println!("PLACED {slots} runs, outputs match");
    }
    s.restore_mme_passthrough()?;
    Ok(())
}
