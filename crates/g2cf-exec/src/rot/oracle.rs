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

struct PacketGeometry {
    rows: usize,
    cols: usize,
    base_idx: isize,
    row_step: isize,
    col_step: isize,
}

#[inline]
fn load_model_block(
    g: &PacketGeometry,
    input: &[u8],
    r0: usize,
    c0: usize,
    block: &mut [[u8; 8]; 8],
) {
    let mut col_idx = g.base_idx + r0 as isize * g.row_step + c0 as isize * g.col_step;
    if g.row_step == 1 {
        for dc in 0..8 {
            let start = col_idx as usize;
            let src = &input[start..start + 8];
            for (row, &b) in block.iter_mut().zip(src) {
                row[dc] = b;
            }
            col_idx += g.col_step;
        }
    } else if g.row_step == -1 {
        for dc in 0..8 {
            let start = (col_idx - 7) as usize;
            let src = &input[start..start + 8];
            for (row, &b) in block.iter_mut().zip(src.iter().rev()) {
                row[dc] = b;
            }
            col_idx += g.col_step;
        }
    } else {
        for dc in 0..8 {
            let mut idx = col_idx;
            for row in block.iter_mut() {
                row[dc] = input[idx as usize];
                idx += g.row_step;
            }
            col_idx += g.col_step;
        }
    }
}

fn all_complement(expected: &[u8], poison: &[u8]) -> bool {
    if expected.len() != poison.len() {
        return false;
    }
    let a = expected.chunks_exact(8);
    let b = poison.chunks_exact(8);
    let rem_a = a.remainder();
    let rem_b = b.remainder();
    for (xa, xb) in a.zip(b) {
        let wa = u64::from_ne_bytes(std::array::from_fn(|i| xa[i]));
        let wb = u64::from_ne_bytes(std::array::from_fn(|i| xb[i]));
        if (wa ^ wb) != u64::MAX {
            return false;
        }
    }
    rem_a.iter().zip(rem_b).all(|(&va, &vb)| va == !vb)
}

impl Plan {
    /// Golden output in row-major order. Both slices contain only the
    /// logical pixels, omitting padding. Independent of all command words.
    pub fn reference(&self, rank: u32, p: Plane, input: &[u8]) -> Result<Vec<u8>> {
        self.oriented_reference(rank, p.into(), input)
    }

    /// CPU reference from the requested orientation, independent of the packet.
    pub fn oriented_reference(&self, rank: u32, p: OrientedPlane, input: &[u8]) -> Result<Vec<u8>> {
        let mut output = Vec::new();
        self.reference_into(rank, p, input, &mut output)?;
        Ok(output)
    }

    pub(crate) fn reference_into(
        &self,
        rank: u32,
        p: OrientedPlane,
        input: &[u8],
        output: &mut Vec<u8>,
    ) -> Result<()> {
        self.oriented_request(rank, 1, p)?;
        let (w, h) = (p.width as usize, p.height as usize);
        let len = w * h;
        if input.len() != len {
            return Err(Error::Request);
        }
        output.resize(len, 0);
        // Valid planes have width and height as multiples of BLOCK (8).
        // Process 8x8 tiles so reads from `input` and writes to `output` are
        // contiguous 8-byte runs with no division or modulo in the inner loop.
        debug_assert!(w.is_multiple_of(8) && h.is_multiple_of(8));
        let mut block = [[0u8; 8]; 8];
        use Orientation::*;
        let reverse_x = matches!(p.turn, MirrorX | HalfTurn | Ccw90 | Transverse);
        let reverse_y = matches!(p.turn, MirrorY | HalfTurn | Cw90 | Transverse);
        if !p.turn.swaps_axes() {
            for (y, row) in input.chunks_exact(w).enumerate() {
                let dest = if reverse_y { h - 1 - y } else { y } * w;
                let dst = &mut output[dest..dest + w];
                dst.copy_from_slice(row);
                if reverse_x {
                    dst.reverse();
                }
            }
            return Ok(());
        }
        for y0 in (0..h).step_by(8) {
            for x0 in (0..w).step_by(8) {
                for dy in 0..8 {
                    let src = (y0 + dy) * w + x0;
                    let dc = if reverse_y { 7 - dy } else { dy };
                    for (row, &b) in block.iter_mut().zip(&input[src..src + 8]) {
                        row[dc] = b;
                    }
                }
                let col = if reverse_y { h - y0 - 8 } else { y0 };
                for (dx, row) in block.iter().enumerate() {
                    let x = x0 + dx;
                    let dest = if reverse_x { w - 1 - x } else { x } * h + col;
                    output[dest..dest + 8].copy_from_slice(row);
                }
            }
        }
        Ok(())
    }

    fn decode_packet_geometry(
        &self,
        rank: u32,
        p: OrientedPlane,
        input_len: usize,
        q: &[u32],
    ) -> Result<PacketGeometry> {
        let b = self.binding(rank)?;
        self.oriented_request(rank, 1, p)?;
        let d = registers(q)?;
        let (w, h) = (p.width, p.height);
        // The allowed tuples are checked separately from static_program.
        // A CFG edit can be a different legal orientation. It may never
        // change the one requested by this owner.
        use Orientation::*;
        let (cfg, sin, cos, center, xi) = match p.turn {
            Cw90 => (5, 1, 0, (h - 1) * 131072, 0),
            Ccw90 => (4, -1, 0, (w - 1) * 2, w - 3),
            Transpose => (6, -1, 0, (w - 1) * 2, w - 3),
            Transverse => (7, 1, 0, (h - 1) * 131072, 0),
            Identity => (1, 0, 1, 0, w + 1),
            MirrorX => (3, 0, 1, 0, w + 1),
            MirrorY => (17, 0, 1, 0, w + 1),
            HalfTurn => (19, 0, 1, 0, w + 1),
        };
        let lane = b.pool() + u64::from(rank * b.lane_bytes);
        let address = |i: usize| u64::from(d[i]) | (u64::from(d[i + 1]) << 32);
        let dims = w + h * 65536;
        let (stripe, out_size, out_cols, mode, epl) = match (cos, w) {
            (0, _) => (w, dims, h, 0x0813_0000, 0x808),
            (1, 256) => (w + 2, h + 65536 * w, w, 0x0814_0002, 0x810),
            _ => (w + 2, h + 65536 * w, w, 0x0813_0002, 0x808),
        };
        if address(1) != lane + u64::from(p.src)
            || address(3) != lane + u64::from(p.dst)
            || d[5] != cfg
            || d[7] as i32 != sin * 2_097_152
            || d[8] != cos * 2_097_152
            || d[9..16]
                != [
                    dims,
                    p.src_stride,
                    stripe,
                    center,
                    out_size,
                    p.dst_stride,
                    out_cols,
                ]
            || d[18] != 1
            || d[20] != 0xfc50_0000 + (b.sob_base % 8192 + rank) * 4
            || d[21] != 0x8000_0001
            || d[25] != xi * 131072
            || d[27..30] != [h, w * h, 13]
            || d[35..40] != [3, mode, 255, 0xa00, 255]
            || d[52] != 0x3e12_4925
            || d[61..66] != [13, 0, epl, 1, 1]
            || [0, 6, 16, 17, 19, 23, 24, 26, 30]
                .into_iter()
                .chain(40..52)
                .chain(53..61)
                .any(|i| d[i] != 0)
            || input_len != (w * h) as usize
        {
            return Err(Error::Program);
        }
        let sine = i64::from(d[7] as i32);
        let cosine = i64::from(d[8] as i32);
        let x_center = i64::from(d[12] & 65535) << 20;
        let y_center = i64::from(d[12] >> 16) << 20;
        let rows = i64::from(d[13] & 65535);
        let cols = i64::from(d[15]);
        let src_w = i64::from(d[9] & 65535);
        // Affine Q21 coordinates over [0, rows-1] x [0, cols-1] (rows, cols >= 8):
        // fractional bits are zero at every lattice point iff center, sine and
        // cosine are multiples of 2^21; extrema occur at the four corners.
        if rows < 2 || cols < 2 || (x_center | y_center | sine | cosine) & 0x1f_ffff != 0 {
            return Err(Error::Program);
        }
        for (row, col) in [(0, 0), (0, cols - 1), (rows - 1, 0), (rows - 1, cols - 1)] {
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
        }
        // The horizontal stripe includes two interpolation neighbors.
        // Index the dense input using logical width and the IRM flip bits.
        let sx = if d[5] & 2 != 0 { -1 } else { 1 };
        let sy = if d[5] & 16 != 0 { -1 } else { 1 };
        let x0 = if sx < 0 { src_w - 1 } else { 0 } + sx * (x_center >> 21);
        let y0 = if sy < 0 { i64::from(h) - 1 } else { 0 } + sy * (y_center >> 21);
        let dx_row = sx * (sine >> 21);
        let dy_row = sy * (cosine >> 21);
        let dx_col = sx * (cosine >> 21);
        let dy_col = -sy * (sine >> 21);
        Ok(PacketGeometry {
            rows: rows as usize,
            cols: cols as usize,
            base_idx: (y0 * src_w + x0) as isize,
            row_step: (dy_row * src_w + dx_row) as isize,
            col_step: (dy_col * src_w + dx_col) as isize,
        })
    }

    /// Audit an actual ARC CQ word capture and derive output coordinates
    /// by inverse mapping with the Q21 coefficients and doubled centers.
    /// As in `reference`, input and output omit row padding.
    pub fn model_packet(&self, rank: u32, p: Plane, input: &[u8], q: &[u32]) -> Result<Vec<u8>> {
        self.oriented_model(rank, p.into(), input, q)
    }

    /// Decode and execute a canonical packet using inverse Q21 coordinates.
    pub fn oriented_model(
        &self,
        rank: u32,
        p: OrientedPlane,
        input: &[u8],
        q: &[u32],
    ) -> Result<Vec<u8>> {
        let mut output = Vec::new();
        self.model_packet_into(rank, p, input, q, &mut output)?;
        Ok(output)
    }

    pub(crate) fn model_packet_into(
        &self,
        rank: u32,
        p: OrientedPlane,
        input: &[u8],
        q: &[u32],
        output: &mut Vec<u8>,
    ) -> Result<()> {
        let g = self.decode_packet_geometry(rank, p, input.len(), q)?;
        let len = g.rows * g.cols;
        debug_assert!(g.rows.is_multiple_of(8) && g.cols.is_multiple_of(8));
        output.resize(len, 0);
        let mut block = [[0u8; 8]; 8];
        for r0 in (0..g.rows).step_by(8) {
            for c0 in (0..g.cols).step_by(8) {
                load_model_block(&g, input, r0, c0, &mut block);
                for (dr, row) in block.iter().enumerate() {
                    let dst = (r0 + dr) * g.cols + c0;
                    output[dst..dst + 8].copy_from_slice(row);
                }
            }
        }
        Ok(())
    }

    #[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
    pub(crate) fn verify_packet_model(
        &self,
        rank: u32,
        p: OrientedPlane,
        input: &[u8],
        q: &[u32],
        expected: &[u8],
    ) -> Result<()> {
        let g = self.decode_packet_geometry(rank, p, input.len(), q)?;
        let len = g.rows * g.cols;
        if expected.len() != len {
            return Err(Error::Program);
        }
        debug_assert!(g.rows.is_multiple_of(8) && g.cols.is_multiple_of(8));
        let mut block = [[0u8; 8]; 8];
        for r0 in (0..g.rows).step_by(8) {
            for c0 in (0..g.cols).step_by(8) {
                load_model_block(&g, input, r0, c0, &mut block);
                for (dr, row) in block.iter().enumerate() {
                    let dst = (r0 + dr) * g.cols + c0;
                    if &expected[dst..dst + 8] != row {
                        return Err(Error::Program);
                    }
                }
            }
        }
        Ok(())
    }

    /// Compare the complete lane. This protects source, padding, both
    /// guards and every byte outside the single authorized destination.
    pub fn check_readback(&self, rank: u32, p: Plane, before: &[u8], after: &[u8]) -> Result<()> {
        self.oriented_readback(rank, p.into(), before, after)
    }

    /// Check the entire lane against the expected image and unmodified padding.
    pub fn oriented_readback(
        &self,
        rank: u32,
        p: OrientedPlane,
        before: &[u8],
        after: &[u8],
    ) -> Result<()> {
        self.check_lane(rank, p, before, after, None)
    }

    // The synchronous owner already computed the reference from the input
    // and checked it against the inverse mapping before staging the lane.
    pub(crate) fn check_lane(
        &self,
        rank: u32,
        p: OrientedPlane,
        before: &[u8],
        after: &[u8],
        prepared: Option<&[u8]>,
    ) -> Result<()> {
        let b = self.binding(rank)?;
        self.oriented_request(rank, 1, p)?;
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
                computed = self.oriented_reference(rank, p, &input)?;
                &computed
            }
        };
        if p.dst_stride == p.output_width() {
            let start = p.dst as usize;
            let end = start + size;
            if before[..start] != after[..start]
                || expected != &after[start..end]
                || (prepared.is_some() && !all_complement(expected, &before[start..end]))
                || before[end..] != after[end..]
            {
                return Err(Error::Readback);
            }
            return Ok(());
        }
        let mut prev = 0;
        for (y, row) in expected.chunks_exact(p.output_width() as usize).enumerate() {
            let start = p.dst as usize + y * p.dst_stride as usize;
            let end = start + row.len();
            if before[prev..start] != after[prev..start]
                || row != &after[start..end]
                || (prepared.is_some() && !all_complement(row, &before[start..end]))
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
