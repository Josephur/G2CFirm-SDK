// SPDX-License-Identifier: MIT OR Apache-2.0
//! Passive analysis of Gaudi 2 compute scheduler PDMA queue 0. No command
//! observed here can be submitted or used as an address by the live probe.

use crate::{
    firmware::{Base, Overrides, Role as ImageRole, digest},
    packets::{Ccb, Completion, Direction as Dma, Transfer},
};
use g2cf_proto::{
    arc_engine::{ENGINE_ARC_CONTAINER_HDR_SIZE, ENGINE_ARC_DCCM_SIZE},
    pdma::{self as p, Direction, PdmaWindow, QueueBatch, QueueBatchHdr, QueueTransfer, Role},
    read_u32_le,
};
use std::{fs::File, io::Read, path::Path};

pub const WORDS: usize = 512;
pub const PREFIX: usize = 64;
/// Three preceding single-transfer commands consume 3*8 words on the
/// pinned wire or 3*9 on the experimental wire. Include a poison guard
/// after either complete terminal two-transfer command.
pub const TAIL_FIRST: usize = 24;
pub const TAIL: usize = 18;
const _: () = assert!(p::DCCM_QUEUE_SIZE as usize == WORDS * 4);

/// Tier C. The pinned RX and TX queue tables use different layouts.
/// These offsets are specific to the stock SHAs in the firmware catalog.
pub const fn q0_offset(role: Role) -> u32 {
    match role {
        Role::Rx => 0x1140,
        Role::Tx => 0x1e48,
    }
}

// A future catalog pin needs its own queue-map and scheduler-wire review.
const PINNED: [(ImageRole, &str); 3] = [
    (
        ImageRole::Compute,
        "abad562f2a0ab9e8bd91310dd68ae0799ef1be18194449174914ce41717a25d3",
    ),
    (
        ImageRole::PdmaRx,
        "f232252ef8c7025e4b005ffa9d367b9b0958352e7749434106797a8c0efdd275",
    ),
    (
        ImageRole::PdmaTx,
        "e5f780a2d0065baeee357b705bdc48f0dc8d30f061100d0683d3e259ffb5fca8",
    ),
];

/// Verify the stock compute scheduler and both engines without loading any
/// executable code. Refuse an unreviewed catalog update.
pub fn check_stock(root: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let stock = Overrides::new(Base::Stock);
    for (name, pin) in PINNED {
        let image = stock.image(name)?;
        if image.sha256() != digest(pin)? {
            return Err("PDMA capture requires the reviewed 1.24.2 stock catalog".into());
        }
        let path = root.join(image.filename());
        let metadata = path.metadata()?;
        if !metadata.is_file() || metadata.len() != image.size() as u64 {
            return Err("expected regular, complete stock ARC images".into());
        }
        let mut bytes = Vec::with_capacity(image.size() + 1);
        File::open(path)?
            .take(image.size() as u64 + 1)
            .read_to_end(&mut bytes)?;
        image.check(&bytes)?;
        let role = match name {
            ImageRole::PdmaRx => Role::Rx,
            ImageRole::PdmaTx => Role::Tx,
            _ => continue,
        };
        // The ARC boot loop sets AUX queue base and size from this HBM
        // table, with a 48-byte stride. Only Q0 can ever be sampled.
        let table = ENGINE_ARC_CONTAINER_HDR_SIZE + ENGINE_ARC_DCCM_SIZE as usize + 0x3a000;
        for q in 0..role.max_queues() {
            let record = table + 48 * q as usize;
            let offset = q0_offset(role) + q * p::DCCM_QUEUE_SIZE;
            if read_u32_le(&bytes, record) != 0x8000_0000 + offset
                || read_u32_le(&bytes, record + 4) != p::DCCM_QUEUE_SIZE
                || offset + p::DCCM_QUEUE_SIZE > ENGINE_ARC_DCCM_SIZE
            {
                return Err("stock PDMA queue map mismatch".into());
            }
        }
    }
    Ok(())
}

/// The two forms must be selected independently of the bytes being checked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// Tier C pinned scheduler forwards W1, resolved payload and transfers.
    Stock1242,
    /// The experimental G2CF queue includes its own routing word.
    Experimental,
}

impl Layout {
    fn header(self) -> usize {
        match self {
            Self::Stock1242 => 3,
            Self::Experimental => 4,
        }
    }
}

/// Diagnostics deliberately contain no addresses or captured words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    Poison,
    Reduction,
    Unresolved,
    Invalid,
    Bounds,
    Group,
    Dirty,
    Torn,
    Transient,
    Invisible,
    Unmatched,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Shape => "invalid command length or transfer count",
            Self::Poison => "queue still contains unpublished words",
            Self::Reduction => "reduction or castup is outside the ordinary copy scope",
            Self::Unresolved => "queue command contains an unresolved completion group",
            Self::Invalid => "unsupported queue opcode, payload, direction or transfer",
            Self::Bounds => "probe exceeds its exclusive allocations",
            Self::Group => "unsupported queue or completion group",
            Self::Dirty => "inconclusive, queue was not empty before and after the trial",
            Self::Torn => "inconclusive, repeated queue samples disagree",
            Self::Transient => "inconclusive, only a single matching terminal sample",
            Self::Invisible => "inconclusive, no command remained visible",
            Self::Unmatched => "inconclusive, no complete owned command sequence matched",
        })
    }
}

impl std::error::Error for Error {}

/// Decode exactly one command from a caller's offline data, with no trailing
/// words. For the three-word form only, infer opcode and route from the
/// ordinary Q0 host-copy workload and explicit queue identity. The normalized object is diagnostic.
/// It cannot establish allocation ownership, publication or completion.
pub fn decode(role: Role, queue: u32, layout: Layout, words: &[u32]) -> Result<QueueBatch, Error> {
    let header = layout.header();
    let group = role.expected_group_for_queue(queue).ok_or(Error::Group)?;
    if words.len() < header {
        return Err(Error::Shape);
    }
    let word1 = words[header - 3];
    let count = (word1 >> 18 & 7) as usize;
    if !(1..=p::MAX_BATCH_COUNT).contains(&count) || words.len() != header + 5 * count {
        return Err(Error::Shape);
    }
    if words.contains(&p::DCCM_QUEUE_POISON) {
        return Err(Error::Poison);
    }
    let word0 = match layout {
        Layout::Stock1242 => (word1 & 15) | group << 5,
        Layout::Experimental => words[0],
    };
    if matches!(word0 & 31, 4 | 5) || matches!(word1 & 15, 4 | 5) || word1 >> 22 & 127 != 0 {
        return Err(Error::Reduction);
    }
    if word0 & (1 << 10) != 0 {
        return Err(Error::Unresolved);
    }
    if layout == Layout::Stock1242 {
        // Restrict the inferred wire to the ordinary host CCB produced
        // by Ccb::pdma. No alternate workload, stream tag, API, explicit
        // payload, memset, D2D direction or reserved field is inferred.
        let direction = u32::from(role == Role::Tx);
        if queue != 0 {
            return Err(Error::Group);
        }
        if word1 != (count as u32) << 18 | (1 << 17) | direction << 4
            || words[1] != p::SOB_ADD_FLAG | 1
        {
            return Err(Error::Invalid);
        }
    }
    let mut batch = QueueBatch {
        hdr: QueueBatchHdr {
            word0,
            word1,
            pay_data: words[header - 2],
            pay_addr: words[header - 1],
        },
        transfers: [QueueTransfer::default(); p::MAX_BATCH_COUNT],
    };
    for (x, v) in batch
        .transfers
        .iter_mut()
        .zip(words[header..].chunks_exact(5))
    {
        *x = QueueTransfer {
            transfer_size: v[0],
            src_lo: v[1],
            src_hi: v[2],
            dst_lo: v[3],
            dst_hi: v[4],
        };
    }
    batch.validate(role, queue).map_err(|_| Error::Invalid)?;
    Ok(batch)
}

/// SCAL info V3, read immediately before an isolated Q0 burst. Each
/// force-ordered command increments the group once, including a batch of two.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Group {
    pub index: u32,
    pub sm: u32,
    /// Local short SOB index within the selected sync manager.
    pub first: u32,
    pub depth: u32,
    pub current: u64,
    pub watchdog: bool,
}

pub const COMMANDS: usize = 3;
pub const BYTES: usize = 8 << 20;
// One large lead transfer followed by two recognizable commands. The last
// command contains two transfers. Every interval has nonempty surrounding
// guards, and all host and HBM offsets are independently bounds checked.
pub const RANGES: [(usize, usize); 4] = [
    (4096, 7 << 20),
    (0x720000, 65536),
    (0x750000, 32768),
    (0x790000, 16384),
];
const PARTS: [(usize, usize); COMMANDS] = [(0, 1), (1, 2), (2, 4)];

/// A verification plan derived entirely from the controlled allocations and
/// CG. Packet contents never supply a range, slot, submission or MMIO address.
pub struct Trial {
    role: Role,
    group: Group,
    transfers: [QueueTransfer; 4],
}

/// Provenance of a complete, attributed suffix of the controlled burst.
/// The consumed prefix can already have been re-poisoned by firmware.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Evidence {
    pub role: Role,
    pub layout: Layout,
    pub first_word: usize,
    pub commands: usize,
    pub transfers: usize,
    pub group: u32,
    pub first_slot: u32,
}

impl Trial {
    pub fn new(role: Role, group: Group, host: PdmaWindow, hbm: PdmaWindow) -> Result<Self, Error> {
        if group.index != (if role == Role::Tx { 6 } else { 3 })
            || group.sm >= 4
            || group.depth != 4
            || group.first > 8192 - group.depth
            || group.current.checked_add(COMMANDS as u64).is_none()
        {
            return Err(Error::Group);
        }
        if !host.valid(p::WIN_HOST)
            || !hbm.valid(p::WIN_HBM)
            || !host.contains(host.base, BYTES as u32)
            || !hbm.contains(hbm.base, BYTES as u32)
        {
            return Err(Error::Bounds);
        }
        let mut transfers = [QueueTransfer::default(); 4];
        let mut end = 0;
        for (item, (offset, len)) in transfers.iter_mut().zip(RANGES) {
            if offset <= end || offset + len >= BYTES {
                return Err(Error::Bounds);
            }
            end = offset + len;
            let h = host.base + offset as u64;
            let d = hbm.base + offset as u64;
            if !host.contains(h, len as u32) || !hbm.contains(d, len as u32) {
                return Err(Error::Bounds);
            }
            let (src, dst) = if role == Role::Tx { (h, d) } else { (d, h) };
            *item = QueueTransfer::new(src, dst, len as u32);
            if item.words().contains(&p::DCCM_QUEUE_POISON) {
                return Err(Error::Poison);
            }
        }
        Ok(Self {
            role,
            group,
            transfers,
        })
    }

    /// Check the exact ordinary host CCB before publication. No engine words
    /// are submitted. The normal engine-independent PDMA serializer supplies
    /// the opcode, CG index, user-data workload and stream direction.
    pub fn scheduler_words(&self, mut ccb: Ccb) -> Result<Vec<u32>, Error> {
        let dir = match self.role {
            Role::Rx => Dma::DeviceToHost,
            Role::Tx => Dma::HostToDevice,
        };
        let cg = Completion {
            index: self.group.index,
            tdr: self.group.watchdog,
            force_order_inc: 1,
        };
        let items = self.transfers.map(|t| Transfer {
            src: t.src(),
            dst: t.dst(),
            bytes: t.transfer_size,
        });
        for (first, end) in PARTS {
            ccb.pdma(dir, cg, &items[first..end])
                .map_err(|_| Error::Invalid)?;
        }
        let words = ccb.finish().map_err(|_| Error::Invalid)?;
        let mut host = words.as_slice();
        for j in 0..COMMANDS {
            let packet = self.expected(j, Layout::Stock1242)?;
            let n = packet.word_len();
            let group = packet.group();
            let header = [
                8 | (group << 5) | (u32::from(self.group.watchdog) << 9) | (1 << 10),
                packet.hdr.word1 & !(1 << 17),
                0,
                self.group.index,
            ];
            if host.len() < n
                || host[..4] != header
                || !host[4..n]
                    .iter()
                    .copied()
                    .eq(packet.transfers[..packet.batch_count()]
                        .iter()
                        .flat_map(|v| v.words()))
            {
                return Err(Error::Invalid);
            }
            host = &host[n..];
        }
        // This exact probe starts within one 256-byte fetch and has no NOPs.
        if !host.is_empty() {
            return Err(Error::Invalid);
        }
        Ok(words)
    }

    fn slot(&self, j: usize) -> u32 {
        ((self.group.current + j as u64) % u64::from(self.group.depth)) as u32
    }

    fn expected(&self, j: usize, layout: Layout) -> Result<QueueBatch, Error> {
        let (first, end) = PARTS[j];
        let dir = if self.role == Role::Tx {
            Direction::Host2Dev
        } else {
            Direction::Dev2Host
        };
        let group = self.role.expected_group_for_queue(0).ok_or(Error::Group)?;
        let sob = 8192 * self.group.sm + self.group.first + self.slot(j);
        let addr = p::sob_id_to_lbw_lo(sob).ok_or(Error::Group)?;
        // The pinned compute scheduler handles its watchdog before the DUP
        // push. A separate routing word would be needed for the G2CF format.
        let watchdog = (layout == Layout::Experimental && self.group.watchdog)
            .then_some(self.group.index as u8);
        QueueBatch::build(
            0,
            group,
            dir,
            0,
            0,
            false,
            addr,
            p::SOB_ADD_FLAG | 1,
            watchdog,
            &self.transfers[first..end],
        )
        .map_err(|_| Error::Invalid)
    }

    /// Validate an idle / two live samples / idle trace. Both live copies
    /// must cover the same complete, contiguous sequence ending in the last
    /// planned command. An erased or torn sample provides no wire evidence.
    pub fn verify(
        &self,
        before: &[u32; WORDS],
        a: &[u32; PREFIX],
        b: &[u32; PREFIX],
        after: &[u32; WORDS],
    ) -> Result<Evidence, Error> {
        if before
            .iter()
            .chain(after)
            .any(|&w| w != p::DCCM_QUEUE_POISON)
        {
            return Err(Error::Dirty);
        }
        if a != b {
            return Err(Error::Torn);
        }
        let used = |&w: &u32| w != p::DCCM_QUEUE_POISON;
        let first_word = a.iter().position(used).ok_or(Error::Invisible)?;
        let end = a.iter().rposition(used).ok_or(Error::Invisible)? + 1;
        if end == PREFIX || a[first_word..end].contains(&p::DCCM_QUEUE_POISON) {
            return Err(Error::Unmatched);
        }
        for layout in [Layout::Stock1242, Layout::Experimental] {
            for (start, (first, _)) in PARTS.into_iter().enumerate() {
                let mut pos = first_word;
                let mut complete = true;
                for j in start..COMMANDS {
                    let expected = self.expected(j, layout)?;
                    let next = pos + layout.header() + 5 * expected.batch_count();
                    if next > end || decode(self.role, 0, layout, &a[pos..next]) != Ok(expected) {
                        complete = false;
                        break;
                    }
                    pos = next;
                }
                if complete && pos == end {
                    return Ok(Evidence {
                        role: self.role,
                        layout,
                        first_word,
                        commands: COMMANDS - start,
                        transfers: self.transfers.len() - first,
                        group: self.group.index,
                        first_slot: self.slot(start),
                    });
                }
            }
        }
        Err(Error::Unmatched)
    }

    /// A lower-traffic probe of Q0 words 24..42. The first command on the
    /// fresh stream is a single-transfer setup copy. The burst adds two
    /// singles and one two-transfer terminal command. A complete pair must
    /// match the same predicted layout, offset, slot, addresses and lengths.
    /// A single observation, even a perfect one, never establishes evidence.
    pub fn verify_tail(
        &self,
        before: &[u32; WORDS],
        a: &[u32; TAIL],
        b: &[u32; TAIL],
        after: &[u32; WORDS],
    ) -> Result<Evidence, Error> {
        if before
            .iter()
            .chain(after)
            .any(|&w| w != p::DCCM_QUEUE_POISON)
        {
            return Err(Error::Dirty);
        }
        if a.iter().chain(b).all(|&w| w == p::DCCM_QUEUE_POISON) {
            return Err(Error::Invisible);
        }
        let last = COMMANDS - 1;
        let mut matched = false;
        for layout in [Layout::Stock1242, Layout::Experimental] {
            let terminal = self.expected(last, layout)?;
            let first_word = 3 * (layout.header() + 5);
            let start = first_word - TAIL_FIRST;
            let end = start + layout.header() + 5 * terminal.batch_count();
            // For the experimental layout only, the first three words
            // can still contain the end of the preceding single transfer.
            let prior = self.transfers[1].words();
            let exact = |sample: &[u32; TAIL]| {
                sample[..start]
                    .iter()
                    .zip(&prior[5 - start..])
                    .all(|(&v, &old)| v == p::DCCM_QUEUE_POISON || v == old)
                    && sample[end..].iter().all(|&v| v == p::DCCM_QUEUE_POISON)
                    && decode(self.role, 0, layout, &sample[start..end]) == Ok(terminal)
            };
            let left = exact(a);
            let right = exact(b);
            matched |= left || right;
            if left && right && a == b {
                return Ok(Evidence {
                    role: self.role,
                    layout,
                    first_word,
                    commands: 1,
                    transfers: terminal.batch_count(),
                    group: self.group.index,
                    first_slot: self.slot(last),
                });
            }
        }
        Err(if matched {
            Error::Transient
        } else if a != b {
            Error::Torn
        } else {
            Error::Unmatched
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EMPTY: [u32; WORDS] = [p::DCCM_QUEUE_POISON; WORDS];
    const BLANK: [u32; PREFIX] = [p::DCCM_QUEUE_POISON; PREFIX];
    const HOST: PdmaWindow = PdmaWindow {
        base: 0xfff0_0060_ffc0_0000,
        bytes: BYTES as u32,
        alignment: 4096,
    };
    const HBM: PdmaWindow = PdmaWindow {
        base: 0x1001_6002_ffe0_0000,
        ..HOST
    };

    fn binding(role: Role, current: u64) -> Group {
        let (index, first) = if role == Role::Tx {
            (6, 6144)
        } else {
            (3, 6168)
        };
        Group {
            index,
            first,
            current,
            sm: 3,
            depth: 4,
            watchdog: true,
        }
    }

    // Independent of QueueBatch and Trial::expected. Route the public host
    // packets through a small model of each distinct queue wire. The first
    // ordinary copy has already advanced Q0 before this burst.
    fn trace(
        role: Role,
        layout: Layout,
        current: u64,
        start: usize,
    ) -> (Trial, [u32; PREFIX], usize) {
        let group = binding(role, current);
        let trial = Trial::new(role, group, HOST, HBM).unwrap();
        let ccb = trial
            .scheduler_words(Ccb::new(36, 256, 1).unwrap())
            .unwrap();
        assert_eq!(ccb.len(), 32);
        let mut input = &ccb[..];
        let mut trace = BLANK;
        let mut pos = if layout == Layout::Stock1242 { 8 } else { 9 };
        let mut first = 0;
        for j in 0..3 {
            let n = if j == 2 { 2 } else { 1 };
            let count = n as usize * 5;
            assert_eq!(input[0], if role == Role::Tx { 0x6a8 } else { 0x6c8 });
            assert_eq!(input[1], n << 18 | if role == Role::Tx { 16 } else { 0 });
            assert_eq!(input[2], 0);
            assert_eq!(input[3], group.index);
            let end = pos + count + layout.header();
            if j >= start {
                if j == start {
                    first = pos;
                }
                let slot = (current as u32).wrapping_add(j as u32) & 3;
                if layout == Layout::Experimental {
                    trace[pos] = (input[0] & 0x3e0) | input[3] << 11;
                    pos += 1;
                }
                trace[pos] = input[1] | 0x20000;
                trace[pos + 1] = 0x8000_0001;
                trace[pos + 2] = 0xfc70_0000 + (group.first + slot) * 4;
                trace[pos + 3..end].copy_from_slice(&input[4..4 + count]);
            }
            pos = end;
            input = &input[4 + count..];
        }
        assert!(input.is_empty());
        (trial, trace, first)
    }

    #[test]
    fn predicted_terminal_needs_two_complete_identical_samples() {
        let blank = [p::DCCM_QUEUE_POISON; TAIL];
        for role in [Role::Rx, Role::Tx] {
            for layout in [Layout::Stock1242, Layout::Experimental] {
                for current in 0..4 {
                    for start in [0, 2] {
                        let (trial, sample, _) = trace(role, layout, current, start);
                        let tail: [u32; TAIL] =
                            sample[TAIL_FIRST..TAIL_FIRST + TAIL].try_into().unwrap();
                        let result = trial.verify_tail(&EMPTY, &tail, &tail, &EMPTY).unwrap();
                        assert_eq!(
                            result.first_word,
                            if layout == Layout::Stock1242 { 24 } else { 27 }
                        );
                        assert_eq!((result.role, result.layout), (role, layout));
                        assert_eq!((result.commands, result.transfers), (1, 2));
                        assert_eq!(result.first_slot, ((current + 2) % 4) as u32);
                        assert_eq!(
                            trial.verify_tail(&EMPTY, &blank, &tail, &EMPTY),
                            Err(Error::Transient)
                        );
                        assert_eq!(
                            trial.verify_tail(&EMPTY, &blank, &blank, &EMPTY),
                            Err(Error::Invisible)
                        );
                        let mut dirty = EMPTY;
                        dirty[0] = 0;
                        assert_eq!(
                            trial.verify_tail(&dirty, &tail, &tail, &EMPTY),
                            Err(Error::Dirty)
                        );
                        assert_eq!(
                            trial.verify_tail(&EMPTY, &tail, &tail, &dirty),
                            Err(Error::Dirty)
                        );
                        for bit in 0..TAIL * 32 {
                            let mut bad = tail;
                            bad[bit / 32] ^= 1 << (bit % 32);
                            assert!(trial.verify_tail(&EMPTY, &tail, &bad, &EMPTY).is_err());
                            assert!(trial.verify_tail(&EMPTY, &bad, &bad, &EMPTY).is_err());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn scoped_pins_map_each_reviewed_queue_to_its_own_aperture() {
        let stock = Overrides::new(Base::Stock);
        for (name, pin) in PINNED {
            assert_eq!(stock.image(name).unwrap().sha256(), digest(pin).unwrap());
        }
        assert_eq!(q0_offset(Role::Rx), 0x1140);
        assert_eq!(q0_offset(Role::Tx), 0x1e48);
        for role in [Role::Rx, Role::Tx] {
            assert!(
                (q0_offset(role) + role.max_queues() * WORDS as u32 * 4) <= ENGINE_ARC_DCCM_SIZE
            );
        }
    }

    #[test]
    fn exact_owned_suffix_both_layouts_cg_wrap_and_64_bit_carries() {
        for role in [Role::Tx, Role::Rx] {
            for layout in [Layout::Stock1242, Layout::Experimental] {
                for current in [0, 1, 2, 3, u64::MAX - 3] {
                    for start in 0..3 {
                        let (trial, sample, first_word) = trace(role, layout, current, start);
                        let want = Evidence {
                            role,
                            layout,
                            first_word,
                            commands: 3 - start,
                            transfers: 4 - start,
                            group: binding(role, current).index,
                            first_slot: ((current + start as u64) % 4) as u32,
                        };
                        assert_eq!(trial.verify(&EMPTY, &sample, &sample, &EMPTY), Ok(want));
                        let opposite = if role == Role::Tx { Role::Rx } else { Role::Tx };
                        let foreign =
                            Trial::new(opposite, binding(opposite, current), HOST, HBM).unwrap();
                        assert!(foreign.verify(&EMPTY, &sample, &sample, &EMPTY).is_err());
                    }
                }
            }
        }
    }

    #[test]
    fn exact_matching_rejects_every_bit_change_and_all_partial_evidence() {
        for role in [Role::Rx, Role::Tx] {
            for layout in [Layout::Stock1242, Layout::Experimental] {
                let (trial, sample, _) = trace(role, layout, 3, 0);
                let verify = |trace: &[u32; PREFIX]| trial.verify(&EMPTY, trace, trace, &EMPTY);
                for i in 0..PREFIX {
                    for bit in 0..32 {
                        let mut bad = sample;
                        bad[i] ^= 1 << bit;
                        assert!(verify(&bad).is_err(), "word {i} bit {bit}");
                    }
                }
                let mut dirty = EMPTY;
                dirty[WORDS - 1] = 0;
                assert_eq!(
                    trial.verify(&dirty, &sample, &sample, &EMPTY),
                    Err(Error::Dirty)
                );
                assert_eq!(
                    trial.verify(&EMPTY, &sample, &sample, &dirty),
                    Err(Error::Dirty)
                );
                assert_eq!(
                    trial.verify(&EMPTY, &BLANK, &sample, &EMPTY),
                    Err(Error::Torn)
                );
                assert_eq!(verify(&BLANK), Err(Error::Invisible));
                let mut partial = sample;
                partial[16] = p::DCCM_QUEUE_POISON;
                assert_eq!(verify(&partial), Err(Error::Unmatched));
                let mut clipped = sample;
                clipped[24..].fill(p::DCCM_QUEUE_POISON);
                assert_eq!(verify(&clipped), Err(Error::Unmatched));
                let other_slot = Trial::new(role, binding(role, 2), HOST, HBM).unwrap();
                assert_eq!(
                    other_slot.verify(&EMPTY, &sample, &sample, &EMPTY),
                    Err(Error::Unmatched)
                );
            }
        }
    }

    #[test]
    fn owned_windows_group_identity_and_unpadded_ccb_are_mandatory() {
        let role = Role::Tx;
        let cg = binding(role, 0);
        for bad in [
            Group { index: 3, ..cg },
            Group { sm: 4, ..cg },
            Group { first: 8189, ..cg },
            Group { depth: 3, ..cg },
            Group {
                current: u64::MAX - 2,
                ..cg
            },
        ] {
            assert!(matches!(
                Trial::new(role, bad, HOST, HBM),
                Err(Error::Group)
            ));
        }
        for bad in [
            PdmaWindow {
                base: p::HOST_MSIX_HOLE_BASE - 4096,
                ..HOST
            },
            PdmaWindow {
                base: HOST.base + 1,
                ..HOST
            },
            PdmaWindow {
                bytes: HOST.bytes - 1,
                ..HOST
            },
            PdmaWindow {
                base: u64::MAX - 4095,
                ..HOST
            },
            HBM,
        ] {
            assert!(matches!(Trial::new(role, cg, bad, HBM), Err(Error::Bounds)));
        }
        for bad in [
            PdmaWindow {
                base: p::HBM_USER_END - 4096,
                ..HBM
            },
            PdmaWindow {
                bytes: HBM.bytes - 4096,
                ..HBM
            },
            HOST,
        ] {
            assert!(matches!(
                Trial::new(role, cg, HOST, bad),
                Err(Error::Bounds)
            ));
        }
        let trial = Trial::new(role, cg, HOST, HBM).unwrap();
        let padded = Ccb::new(252, 256, 1).unwrap();
        assert_eq!(trial.scheduler_words(padded), Err(Error::Invalid));
        let mut extra = Ccb::new(0, 256, 1).unwrap();
        extra
            .pdma(
                Dma::HostToDevice,
                Completion {
                    index: 6,
                    tdr: true,
                    force_order_inc: 1,
                },
                &[Transfer {
                    src: HOST.base,
                    dst: HBM.base,
                    bytes: 4096,
                }],
            )
            .unwrap();
        assert_eq!(trial.scheduler_words(extra), Err(Error::Invalid));
    }

    #[test]
    fn stock_syntax_requires_ordinary_resolved_host_copy() {
        let mut valid = [
            0x60010,
            0x8000_0001,
            0xfc70_6000,
            4096,
            0,
            0xfff0_0000,
            0,
            0x1001_6000,
        ];
        let stock = |w: &[u32]| decode(Role::Tx, 0, Layout::Stock1242, w);
        assert!(stock(&valid).is_ok());
        assert_eq!(
            decode(Role::Tx, 1, Layout::Stock1242, &valid),
            Err(Error::Group)
        );
        for bit in 0..32 {
            let mut bad = valid;
            bad[0] ^= 1 << bit;
            assert!(stock(&bad).is_err());
        }
        for opcode in [4, 5] {
            let mut bad = valid;
            bad[0] |= opcode;
            assert_eq!(stock(&bad), Err(Error::Reduction));
        }
        for (index, value) in [
            (1, 0x8000_0002),
            (2, 0xfc70_8000),
            (2, 6),
            (3, 0),
            (5, 0xfff1_0000),
        ] {
            let mut bad = valid;
            bad[index] = value;
            assert!(stock(&bad).is_err());
        }
        valid[3] = p::DCCM_QUEUE_POISON;
        assert_eq!(stock(&valid), Err(Error::Poison));
    }
}
