// SPDX-License-Identifier: MIT OR Apache-2.0
//! Separate push-forward CPU reference and fixed-point packet decoder.
use super::*;

fn registers(q: &[u32]) -> Result<[u32; 66]> {
    if q.len() != 122 {
        return Err(Error::Program);
    }
    let mut regs = [0; 66];
    for (i, pair) in q.chunks_exact(2).enumerate() {
        let index = match i {
            0..=19 => i,
            20..=27 => i + 3,
            28..=57 => i + 7,
            58 => 20,
            59 => 21,
            60 => 65,
            _ => unreachable!(),
        };
        let control = pair[1];
        if control & 0xff00_00ff != 0x8100_0000
            || (control >> 8) & 0xffff != 0xb100 + 4 * index as u32
        {
            return Err(Error::Program);
        }
        regs[index] = pair[0];
    }
    Ok(regs)
}

impl Plan {
    /// Golden output in row-major order. Both slices contain only the
    /// logical pixels, omitting padding. Independent of all command words.
    pub fn reference(&self, rank: u32, p: Plane, input: &[u8]) -> Result<Vec<u8>> {
        self.request(rank, 1, p)?;
        let (w, h) = (p.width as usize, p.height as usize);
        if input.len() != w * h {
            return Err(Error::Request);
        }
        let mut output = vec![0; w * h];
        for (i, &value) in input.iter().enumerate() {
            let (x, y) = (i % w, i / w);
            let j = match p.turn {
                Turn::Clockwise => x * h + (h - y - 1),
                Turn::CounterClockwise => (w - x - 1) * h + y,
            };
            output[j] = value;
        }
        Ok(output)
    }

    /// Audit an actual ARC CQ word capture and derive output coordinates
    /// by inverse mapping with the Q21 coefficients and doubled centers.
    /// As in `reference`, input and output omit row padding.
    pub fn model_packet(&self, rank: u32, p: Plane, input: &[u8], q: &[u32]) -> Result<Vec<u8>> {
        let b = self.binding(rank)?;
        self.request(rank, 1, p)?;
        let d = registers(q)?;
        let (w, h) = (p.width, p.height);
        let cw = p.turn == Turn::Clockwise;
        let lane = b.pool() + u64::from(rank * b.lane_bytes);
        let address = |i: usize| u64::from(d[i]) | (u64::from(d[i + 1]) << 32);
        let dims = w + h * 65536;
        let center = if cw { (h - 1) * 131072 } else { (w - 1) * 2 };
        let xi = if cw { 0 } else { w - 3 };
        let sign = if cw { 1 } else { -1 };
        if address(1) != lane + u64::from(p.src)
            || address(3) != lane + u64::from(p.dst)
            || d[5] != if cw { 5 } else { 4 }
            || d[7] as i32 != sign * 2_097_152
            || d[9..16] != [dims, p.src_stride, w, center, dims, p.dst_stride, h]
            || d[18] != 1
            || d[20] != 0xfc50_0000 + (b.sob_base % 8192 + rank) * 4
            || d[21] != 0x8000_0001
            || d[25] != xi * 131072
            || d[27..30] != [h, w * h, 13]
            || d[35..40] != [3, 0x0813_0000, 255, 0xa00, 255]
            || d[52] != 0x3e12_4925
            || d[61..66] != [13, 0, 0x808, 1, 1]
            || [0, 6, 8, 16, 17, 19, 23, 24, 26, 30]
                .into_iter()
                .chain(40..52)
                .chain(53..61)
                .any(|i| d[i] != 0)
            || input.len() != (w * h) as usize
        {
            return Err(Error::Program);
        }
        let sine = i64::from(d[7] as i32);
        let cosine = i64::from(d[8] as i32);
        let x_center = i64::from(d[12] & 65535) << 20;
        let y_center = i64::from(d[12] >> 16) << 20;
        let mut output = Vec::with_capacity(input.len());
        for row in 0..i64::from(d[13] & 65535) {
            for col in 0..i64::from(d[15]) {
                let x = x_center + col * cosine + row * sine;
                let y = y_center + row * cosine - col * sine;
                if (x | y) & 0x1f_ffff != 0
                    || x < 0
                    || y < 0
                    || x >> 21 >= i64::from(w)
                    || y >> 21 >= i64::from(h)
                {
                    return Err(Error::Program);
                }
                let idx = (y >> 21) * i64::from(d[11]) + (x >> 21);
                output.push(input[idx as usize]);
            }
        }
        Ok(output)
    }

    /// Compare the complete lane. This protects source, padding, both
    /// guards and every byte outside the single authorized destination.
    pub fn check_readback(&self, rank: u32, p: Plane, before: &[u8], after: &[u8]) -> Result<()> {
        self.check_lane(rank, p, before, after, None)
    }

    // The synchronous owner already computed the reference from the input
    // and checked it against the inverse mapping before staging the lane.
    pub(crate) fn check_lane(
        &self,
        rank: u32,
        p: Plane,
        before: &[u8],
        after: &[u8],
        prepared: Option<&[u8]>,
    ) -> Result<()> {
        let b = self.binding(rank)?;
        self.request(rank, 1, p)?;
        if before.len() != b.lane_bytes as usize || before.len() != after.len() {
            return Err(Error::Readback);
        }
        let size = (p.width * p.height) as usize;
        let computed;
        let expected = match prepared {
            Some(bytes) if bytes.len() == size => bytes,
            Some(_) => return Err(Error::Readback),
            None => {
                let mut input = Vec::with_capacity(size);
                for y in 0..p.height {
                    let start = (p.src + y * p.src_stride) as usize;
                    input.extend_from_slice(&before[start..start + p.width as usize]);
                }
                computed = self.reference(rank, p, &input)?;
                &computed
            }
        };
        let mut prev = 0;
        for (y, row) in expected.chunks_exact(p.height as usize).enumerate() {
            let start = p.dst as usize + y * p.dst_stride as usize;
            let end = start + row.len();
            if before[prev..start] != after[prev..start]
                || row != &after[start..end]
                || (prepared.is_some()
                    && row
                        .iter()
                        .zip(&before[start..end])
                        .any(|(&v, &poison)| v != !poison))
            {
                return Err(Error::Readback);
            }
            prev = end;
        }
        if before[prev..] != after[prev..] {
            return Err(Error::Readback);
        }
        Ok(())
    }
}
