// SPDX-License-Identifier: MIT OR Apache-2.0
//! Host encoder. Tier B sources and the supported subset are in STAGE5_ROT.
use super::*;

const GROUP: u32 = 3; // SCAL_RTR_COMPUTE_GROUP
const PROGRAM: usize = PROGRAM_BYTES as usize / 4;

fn wreg(reg: u32) -> u32 {
    (1 << 31) | (1 << 24) | (reg << 8)
}

fn static_program(b: Binding, r: Request) -> [u32; PROGRAM] {
    let lane = b.pool_lo + b.lane_bytes * r.rank;
    let (w, h) = (r.width, r.height);
    let cw = matches!(r.turn, CW90 | TRANSVERSE);
    let mut regs = [0; 65];
    regs[1..5].copy_from_slice(&[lane + r.src, b.pool_hi, lane + r.dst, b.pool_hi]);
    regs[5] = 4 | u32::from(cw);
    regs[7] = (if cw { 1i32 } else { -1 } << 21) as u32;
    let center = if cw { (h - 1) << 16 } else { w - 1 };
    let dimensions = (h << 16) | w;
    regs[9..16].copy_from_slice(&[
        dimensions,
        r.src_stride,
        w,
        center * 2,
        dimensions,
        r.dst_stride,
        h,
    ]);
    regs[18] = 1;
    regs[25] = if cw { 0 } else { (w - 3) << 17 };
    regs[27] = h;
    regs[28] = w * h;
    regs[29] = 13;
    regs[35] = 3;
    regs[36] = (8 << 24) | (1 << 20) | (3 << 16);
    regs[37] = u8::MAX.into();
    regs[38] = (31 - 21) << 8;
    regs[39] = u8::MAX.into();
    regs[52] = (1.0f32 / 7.0).to_bits();
    regs[61] = 13;
    regs[63] = 8 | (8 << 8);
    regs[64] = 1;
    match r.turn {
        TRANSPOSE | TRANSVERSE => regs[5] |= 2,
        IDENTITY | MIRROR_X | HALF | MIRROR_Y => {
            let flip_x = matches!(r.turn, MIRROR_X | HALF);
            let flip_y = matches!(r.turn, MIRROR_Y | HALF);
            regs[5] = 1 | (u32::from(flip_x) << 1) | (u32::from(flip_y) << 4);
            regs[7] = 0;
            regs[8] = 1 << 21;
            regs[11] = w + 2;
            regs[12] = 0;
            regs[13] = (w << 16) | h;
            regs[15] = w;
            regs[25] = (w + 1) << 17;
            let mode = if w + 2 > 256 { 4 } else { 3 };
            regs[36] = (8 << 24) | (1 << 20) | (mode << 16) | 2;
            regs[63] = (8 << 8) | (1 << mode);
        }
        _ => {}
    }
    let mut q = [0; PROGRAM];
    for (pair, i) in q
        .chunks_exact_mut(2)
        .zip((0..20).chain(23..31).chain(35..65))
    {
        pair[0] = regs[i];
        pair[1] = wreg(0xb100 + i as u32 * 4);
    }
    q[PROGRAM - 1] |= 1 << 30; // SWTC to the WD
    q
}

impl Plan {
    /// Expected final ARC CQ packet in either mode, for auditing only.
    /// Applications publish a request or command table, never raw MMIO.
    pub fn packet(
        &self,
        rank: u32,
        ordinal: u32,
        plane: Plane,
    ) -> Result<[u32; PACKET_BYTES as usize / 4]> {
        self.oriented_packet(rank, ordinal, plane.into())
    }

    /// Expected final worker packet, including both address and completion checks.
    pub fn oriented_packet(
        &self,
        rank: u32,
        ordinal: u32,
        plane: OrientedPlane,
    ) -> Result<[u32; PACKET_BYTES as usize / 4]> {
        let b = self.binding(rank)?;
        let r = self.oriented_request(rank, ordinal, plane)?;
        let mut q = [0; PACKET_BYTES as usize / 4];
        q[..PROGRAM].copy_from_slice(&static_program(b, r));
        q[PROGRAM - 1] &= !(1 << 30);
        let address = 0xfc50_0000 + 4 * (b.sob_base - 2 * 8192 + rank);
        q[PROGRAM..].copy_from_slice(&[
            address,
            wreg(0xb150),
            0x8000_0001,
            wreg(0xb154),
            1,
            wreg(0xb204),
        ]);
        Ok(q)
    }

    /// One canonical, zero-padded Queue 0 table. Both ranks use the same
    /// WD, with distinct STATIC_DESC_V2 offsets. No virtual SOB waiters.
    pub fn table(
        &self,
        ordinal: u32,
        planes: [Plane; 2],
    ) -> Result<[u32; TABLE_BYTES as usize / 4]> {
        self.oriented_table(ordinal, planes.map(Into::into))
    }

    /// Build both static programs and the one shared context for Queue 0.
    pub fn oriented_table(
        &self,
        ordinal: u32,
        planes: [OrientedPlane; 2],
    ) -> Result<[u32; TABLE_BYTES as usize / 4]> {
        if self.owners[0].mode != MODE_QUEUE {
            return Err(Error::Binding);
        }
        let mut words = [0; TABLE_BYTES as usize / 4];
        words[CTX_IN_TABLE as usize / 4] = 1 | 2 | (1 << 8);
        let dyn_offset = ECB_IN_TABLE as usize / 4;
        const START: u32 = (256 << 8) | (1 << 5);
        const SWITCH: u32 = 1 | (1 << 8);
        const YIELD: u32 = 1 << 4;
        words[dyn_offset..dyn_offset + 6].copy_from_slice(&[
            START,
            SWITCH,
            3 | YIELD | (2 << 5) | (16 << 8),
            0,
            2 | YIELD | (1 << 5),
            1 | (58 << 9),
        ]);
        for (i, plane) in planes.into_iter().enumerate() {
            let r = self.oriented_request(i as u32, ordinal, plane)?;
            let slot = i * PROGRAM_SLOT as usize / 4;
            words[slot..slot + PROGRAM].copy_from_slice(&static_program(self.owners[i], r));
            let st = dyn_offset + (1 + i) * 64;
            words[st..st + 5].copy_from_slice(&[
                START,
                5 | YIELD | (0xfe << 8) | (PROGRAM_BYTES << 16) | (1 << 29),
                slot as u32 * 4,
                SWITCH,
                1 | (59 << 9),
            ]);
        }
        Ok(words)
    }

    /// One 256-byte aligned compute-media scheduler fetch. Require an
    /// exclusive, empty, 256-byte aligned CCB, one job per drain and two
    /// reported engine completions. No mixed-engine or B2B scheduling.
    /// The stock profile explicitly suppresses the additional B2B fence
    /// only because both physical completions precede every new job.
    pub fn scheduler_chunk(
        &self,
        stream: u32,
        cg: Completion,
        num_completions: u32,
    ) -> Result<[u32; 64]> {
        let b = self.owners[0];
        if b.mode != MODE_QUEUE
            || stream >= 3
            || cg.index != stream
            || b.cg_base != 3 * 8192 + 1024 + stream * b.cg_count
            || num_completions != RANKS
            || cg.force_order_inc > 1
            || (self.stock() && (!cg.tdr || cg.force_order_inc != 1))
        {
            return Err(Error::Completion);
        }
        let mut w = [0; 64];
        let target = RANKS + cg.force_order_inc;
        w[..17].copy_from_slice(&[
            9 | (3 << 5) | (1 << 8) | (0x210 << 16),
            GROUP,
            b.table_lo,
            b.table_hi,
            b.table_lo,
            b.table_hi,
            b.table_lo + CTX_IN_TABLE,
            b.table_hi,
            6 | (cg.index << 5) | (target << 9) | (3 << 23) | (1 << 28),
            GROUP,
            0,
            7 | (stream << 7) | (GROUP << 10) | (3 << 14),
            0x0001_0001,
            b.table_lo + ECB_IN_TABLE,
            3 | (u32::from(cg.tdr) << 5) | (1 << 24),
            GROUP,
            5 | (47 << 5),
        ]);
        if self.stock() {
            w[8] |= 1 << 25;
        }
        Ok(w)
    }

    /// Check one observed, complete scheduler-to-worker transaction.
    /// Only the allocator's four-bit SO set ID is nondeterministic.
    /// This validates a capture. It cannot establish a physical completion.
    pub fn check_stock_words(&self, ordinal: u32, words: &[u32]) -> Result<()> {
        let b = self.owners[0];
        let cg = self.stock_cg(ordinal)?;
        let stream = (b.cg_base - (3 * 8192 + 1024)) / b.cg_count;
        // Tier C, stock scheduler handlers. See STAGE5_ROT_QUEUE.
        if words.len() != 13
            || words[..7]
                != [
                    0x0210_0163,
                    b.table_lo,
                    b.table_hi,
                    b.table_lo,
                    b.table_hi,
                    b.table_lo + CTX_IN_TABLE,
                    b.table_hi,
                ]
            || words[7] & !0x1e0 != 0x0200_0001 | (cg << 9)
            || words[8..]
                != [
                    stream << 15,
                    0xcc02 | (stream << 7),
                    0x0001_0001,
                    b.table_lo + ECB_IN_TABLE,
                    cg << 5,
                ]
        {
            return Err(Error::Program);
        }
        Ok(())
    }
}
