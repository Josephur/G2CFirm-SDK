// SPDX-License-Identifier: MIT OR Apache-2.0
//! Host tiling over the existing two-worker, one-byte ROT descriptor.
use super::{Error, Orientation, OrientedPlane, Plan, Result};
use g2cf_proto::rot::{
    ALIGNMENT, BLOCK, CAPS_AXES, GUARD, MAX_HEIGHT, MAX_JOBS, MAX_WIDTH, MODE_QUEUE, PROGRAM_BYTES,
    PROGRAM_SLOT,
};

const W: usize = MAX_WIDTH as usize;
const H: usize = MAX_HEIGHT as usize;

/// Clockwise angles in image coordinates with the origin at the upper left.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Angle {
    Cw90,
    HalfTurn,
    Ccw90,
}

/// A checked rotation of interleaved pixels. Each worker still receives one
/// U8 plane per job. Large images are split into byte rectangles and cropped
/// after rotation. Host pitch and padding never appear in the descriptors.
///
/// Output is dense. [ImagePlan::new] preserves the two-pass half turn
/// for quarter-turn workers. [ImagePlan::oriented] uses a single pass
/// on an eight-orientation worker. The plan owns no device addresses.
///
/// ```
/// use g2cf_exec::rot::{Angle, ImagePlan};
/// // Three bytes per pixel and five unused bytes at the end of each row.
/// let rotation = ImagePlan::new(257, 121, 3, 776, Angle::Cw90)?;
/// assert_eq!(rotation.output_size(), [121, 257]);
/// assert_eq!(rotation.output_bytes(), 257 * 121 * 3);
/// assert_eq!(rotation.jobs(), 4); // Four columns by two rows on two workers.
/// # Ok::<(), g2cf_exec::rot::Error>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct ImagePlan {
    first: Pass,
    second: Option<Pass>,
    jobs: u32,
    input_bytes: usize,
}

#[derive(Clone, Copy, Debug)]
struct Pass {
    row_bytes: usize,
    height: usize,
    pixel_bytes: usize,
    stride: usize,
    turn: Orientation,
}

impl ImagePlan {
    /// Width and height count pixels. `pixel_bytes` and `stride` count bytes.
    /// For separate planes, construct a plan per plane. Reject zero dimensions,
    /// overlapping rows, overflow and plans exceeding one fresh queue's budget.
    pub fn new(
        width: usize,
        height: usize,
        pixel_bytes: usize,
        stride: usize,
        angle: Angle,
    ) -> Result<Self> {
        let turn = match angle {
            Angle::Cw90 | Angle::HalfTurn => Orientation::Cw90,
            Angle::Ccw90 => Orientation::Ccw90,
        };
        Self::build(
            width,
            height,
            pixel_bytes,
            stride,
            turn,
            angle == Angle::HalfTurn,
        )
    }

    /// Apply a single orientation to an interleaved image. The byte order
    /// within a pixel is preserved, including pixels split across tiles.
    /// Except for quarter turns, this requires a [Plan::axes_queue] worker.
    pub fn oriented(
        width: usize,
        height: usize,
        pixel_bytes: usize,
        stride: usize,
        turn: Orientation,
    ) -> Result<Self> {
        Self::build(width, height, pixel_bytes, stride, turn, false)
    }

    fn build(
        width: usize,
        height: usize,
        pixel_bytes: usize,
        stride: usize,
        turn: Orientation,
        twice: bool,
    ) -> Result<Self> {
        let row_bytes = width.checked_mul(pixel_bytes).ok_or(Error::Request)?;
        if row_bytes == 0 || height == 0 || stride < row_bytes {
            return Err(Error::Request);
        }
        let input_bytes = (height - 1)
            .checked_mul(stride)
            .and_then(|n| n.checked_add(row_bytes))
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or(Error::Request)?;
        // The input extent bounds the dense area, hence all tile products,
        // the output allocation and the transposed intermediate row length.
        let first = Pass {
            row_bytes,
            height,
            pixel_bytes,
            stride,
            turn,
        };
        let second = twice.then(|| Pass {
            row_bytes: height * pixel_bytes,
            height: width,
            stride: height * pixel_bytes,
            ..first
        });
        let jobs = first.jobs() + second.map_or(0, Pass::jobs);
        if jobs > MAX_JOBS as usize {
            return Err(Error::Request);
        }
        Ok(Self {
            first,
            second,
            jobs: jobs as u32,
            input_bytes,
        })
    }

    /// Minimum slice length. The last row needs no trailing padding.
    #[must_use]
    pub fn input_bytes(&self) -> usize {
        self.input_bytes
    }

    /// Dense output dimensions in pixels, in `[width, height]` order.
    #[must_use]
    pub fn output_size(&self) -> [usize; 2] {
        let last = self.second.unwrap_or(self.first);
        let width = last.row_bytes / last.pixel_bytes;
        if last.turn.swaps_axes() {
            [last.height, width]
        } else {
            [width, last.height]
        }
    }

    /// Exact length of the returned image.
    #[must_use]
    pub fn output_bytes(&self) -> usize {
        self.first.row_bytes * self.first.height
    }

    /// Paired queue submissions, including any second pass.
    /// Each odd final tile shares its submission with a checked 8 × 8 filler.
    #[must_use]
    pub fn jobs(&self) -> u32 {
        self.jobs
    }

    // The optional second pass repeats the first quarter turn.
    pub(crate) fn check_worker(&self, plan: &Plan) -> Result<()> {
        if plan.caps == CAPS_AXES
            || matches!(self.first.turn, Orientation::Cw90 | Orientation::Ccw90)
        {
            Ok(())
        } else {
            Err(Error::Request)
        }
    }

    /// Offline execution through the packet encoder and inverse coordinate
    /// decoder, starting at ordinal one. This never opens a device.
    pub fn model(&self, plan: &Plan, input: &[u8]) -> Result<Vec<u8>> {
        self.model_after(plan, 0, input)
    }

    /// Model a rotation after `completed` paired jobs on the same plan.
    /// Queue plans check both static table entries against the launch packets
    /// and the stock profile also selects each completion slot in sequence.
    pub fn model_after(&self, plan: &Plan, completed: u32, input: &[u8]) -> Result<Vec<u8>> {
        self.check_worker(plan)?;
        let binding = plan.binding(0)?;
        let mut ordinal = completed;
        let mut modeled = [Vec::new(), Vec::new()];
        for buf in &mut modeled {
            buf.try_reserve_exact(W * H).map_err(|_| Error::Request)?;
        }
        self.apply_borrowed(input, completed, |planes, inputs, place| {
            ordinal += 1;
            let table = (binding.mode == MODE_QUEUE)
                .then(|| plan.oriented_table(ordinal, planes))
                .transpose()?;
            if plan.stock() {
                plan.stock_cg(ordinal)?;
            }
            for (index, out) in modeled.iter_mut().enumerate() {
                let plane = planes[index];
                let rank = index as u32;
                let words = plan.oriented_packet(rank, ordinal, plane)?;
                if let Some(table) = &table {
                    let offset = index * (PROGRAM_SLOT as usize / 4);
                    let last = PROGRAM_BYTES as usize / 4 - 1;
                    // The ARC clears the final switch before appending
                    // the completion address, increment and trigger.
                    if table[offset..offset + last] != words[..last]
                        || table[offset + last] != words[last] | 1 << 30
                    {
                        return Err(Error::Program);
                    }
                }
                plan.model_packet_into(rank, plane, inputs[index], &words, out)?;
            }
            place([&modeled[0], &modeled[1]])
        })
    }

    #[cfg(test)]
    pub(crate) fn apply<E: From<Error>>(
        &self,
        input: &[u8],
        completed: u32,
        mut submit: impl FnMut([OrientedPlane; 2], [&[u8]; 2]) -> std::result::Result<[Vec<u8>; 2], E>,
    ) -> std::result::Result<Vec<u8>, E> {
        self.apply_borrowed(input, completed, |planes, inputs, place| {
            let rotated = submit(planes, inputs)?;
            place([&rotated[0], &rotated[1]]).map_err(E::from)
        })
    }

    pub(crate) fn apply_borrowed<E: From<Error>>(
        &self,
        input: &[u8],
        completed: u32,
        mut submit: impl FnMut(
            [OrientedPlane; 2],
            [&[u8]; 2],
            &mut dyn FnMut([&[u8]; 2]) -> Result<()>,
        ) -> std::result::Result<(), E>,
    ) -> std::result::Result<Vec<u8>, E> {
        if input.len() < self.input_bytes || completed > MAX_JOBS - self.jobs {
            return Err(Error::Request.into());
        }
        // Reserve both images before publishing anything. Never expose a
        // partially assembled output if a later pair fails.
        let allocate = || -> Result<Vec<u8>> {
            let mut image = Vec::new();
            image
                .try_reserve_exact(self.output_bytes())
                .map_err(|_| Error::Request)?;
            image.resize(self.output_bytes(), 0);
            Ok(image)
        };
        let mut output = allocate()?;
        let mut scratch = [Vec::new(), Vec::new()];
        for tile in &mut scratch {
            tile.try_reserve_exact(W * H).map_err(|_| Error::Request)?;
        }
        if let Some(second) = self.second {
            let mut intermediate = allocate()?;
            self.first
                .run_borrowed(input, &mut intermediate, &mut scratch, &mut submit)?;
            second.run_borrowed(&intermediate, &mut output, &mut scratch, &mut submit)?;
        } else {
            self.first
                .run_borrowed(input, &mut output, &mut scratch, &mut submit)?;
        }
        Ok(output)
    }
}

#[derive(Clone, Copy)]
struct Tile {
    col: usize,
    row: usize,
    width: usize,
    height: usize,
    plane: OrientedPlane,
}

impl Pass {
    fn jobs(self) -> usize {
        (self.row_bytes.div_ceil(W) * self.height.div_ceil(H)).div_ceil(2)
    }

    fn tile(self, index: usize) -> Tile {
        let columns = self.row_bytes.div_ceil(W);
        let col = index % columns * W;
        let row = index / columns * H;
        let height = self.height.saturating_sub(row).min(H);
        let width = if height == 0 {
            0
        } else {
            (self.row_bytes - col).min(W)
        };
        let pad = |value: usize| (value as u32).max(BLOCK).next_multiple_of(BLOCK);
        let (w, h) = (pad(width), pad(height));
        // The input includes the IRT's extra read row. Keep the full
        // trailing input guard and leading output guard between the planes.
        let extra = if matches!(self.turn, Orientation::MirrorY | Orientation::HalfTurn) {
            w
        } else {
            0
        };
        let src = (GUARD + extra).next_multiple_of(ALIGNMENT);
        let dst = (src + w * (h + 1) + 2 * GUARD).next_multiple_of(ALIGNMENT);
        Tile {
            col,
            row,
            width,
            height,
            plane: OrientedPlane::oriented(w, h, src, dst, self.turn),
        }
    }

    fn run_borrowed<E: From<Error>>(
        self,
        input: &[u8],
        output: &mut [u8],
        scratch: &mut [Vec<u8>; 2],
        submit: &mut impl FnMut(
            [OrientedPlane; 2],
            [&[u8]; 2],
            &mut dyn FnMut([&[u8]; 2]) -> Result<()>,
        ) -> std::result::Result<(), E>,
    ) -> std::result::Result<(), E> {
        for job in 0..self.jobs() {
            let pair = [self.tile(2 * job), self.tile(2 * job + 1)];
            for (t, buf) in pair.into_iter().zip(scratch.iter_mut()) {
                let w = t.plane.width as usize;
                let h = t.plane.height as usize;
                let len = w * h;
                if t.width == w && t.height == h {
                    buf.resize(len, 0);
                    for y in 0..h {
                        let src = (t.row + y) * self.stride + t.col;
                        let dst = y * w;
                        buf[dst..dst + w].copy_from_slice(&input[src..src + w]);
                    }
                } else {
                    buf.clear();
                    buf.resize(len, 0);
                    for y in 0..t.height {
                        let src = (t.row + y) * self.stride + t.col;
                        let dst = y * w;
                        buf[dst..dst + t.width].copy_from_slice(&input[src..src + t.width]);
                    }
                }
            }
            let mut placed = false;
            submit(
                pair.map(|t| t.plane),
                [&scratch[0], &scratch[1]],
                &mut |rotated| {
                    if placed {
                        return Err(Error::Readback);
                    }
                    self.place(pair[0], rotated[0], output)?;
                    self.place(pair[1], rotated[1], output)?;
                    placed = true;
                    Ok(())
                },
            )?;
            if !placed {
                return Err(Error::Readback.into());
            }
        }
        // A horizontal byte reversal also reverses the channels in every
        // pixel. Restore them after all tiles have arrived so even a pixel
        // wider than one tile is complete. No temporary image is needed.
        if self.pixel_bytes > 1 && matches!(self.turn, Orientation::MirrorX | Orientation::HalfTurn)
        {
            for pixel in output.chunks_exact_mut(self.pixel_bytes) {
                pixel.reverse();
            }
        }
        Ok(())
    }

    fn place(self, tile: Tile, bytes: &[u8], output: &mut [u8]) -> Result<()> {
        let pitch = tile.plane.height as usize;
        let w_pad = tile.plane.width as usize;
        if bytes.len() != pitch * w_pad {
            return Err(Error::Readback);
        }
        if tile.width == 0 || tile.height == 0 {
            return Ok(());
        }
        use Orientation::*;
        let flip_x = matches!(self.turn, MirrorX | HalfTurn | Transverse | Ccw90);
        let flip_y = matches!(self.turn, MirrorY | HalfTurn | Transverse | Cw90);
        if !self.turn.swaps_axes() {
            let x = if flip_x {
                self.row_bytes - tile.col - tile.width
            } else {
                tile.col
            };
            let y = if flip_y {
                self.height - tile.row - tile.height
            } else {
                tile.row
            };
            let left = if flip_x { w_pad - tile.width } else { 0 };
            let top = if flip_y { pitch - tile.height } else { 0 };
            for row in 0..tile.height {
                let start = (top + row) * w_pad + left;
                let out = (y + row) * self.row_bytes + x;
                output[out..out + tile.width].copy_from_slice(&bytes[start..start + tile.width]);
            }
            return Ok(());
        }
        let bpp = self.pixel_bytes;
        let out_rows = self.row_bytes / bpp;
        let col_dst = if flip_y {
            self.height - tile.row - tile.height
        } else {
            tile.row
        };
        let src_off = if flip_y { pitch - tile.height } else { 0 };
        let line_at = |x: usize| -> &[u8] {
            let src_row = if flip_x { w_pad - 1 - x } else { x };
            let start = src_row * pitch + src_off;
            &bytes[start..start + tile.height]
        };
        let row_dst_of =
            |pixel: usize| -> usize { if flip_x { out_rows - 1 - pixel } else { pixel } };
        let place_channel = |x: usize, pixel: usize, channel: usize, output: &mut [u8]| {
            let line = line_at(x);
            let dst = (row_dst_of(pixel) * self.height + col_dst) * bpp + channel;
            for (i, &b) in line.iter().enumerate() {
                output[dst + i * bpp] = b;
            }
        };

        // A hardware output row carries one byte of each output pixel.
        // Recover that byte's index using the *global* input column because
        // a tile boundary may split even a single RGB pixel.
        let mut pixel = tile.col / bpp;
        let mut channel = tile.col % bpp;
        let mut x = 0;

        if bpp == 1 {
            while x < tile.width {
                let line = line_at(x);
                let dst = row_dst_of(pixel) * self.height + col_dst;
                output[dst..dst + line.len()].copy_from_slice(line);
                x += 1;
                pixel += 1;
            }
            return Ok(());
        }

        if matches!(bpp, 2..=4) {
            // Leading partial pixel split across the left tile boundary.
            while x < tile.width && channel != 0 {
                place_channel(x, pixel, channel, output);
                x += 1;
                channel += 1;
                if channel == bpp {
                    channel = 0;
                    pixel += 1;
                }
            }
            // Complete interleaved pixels: write contiguous output spans.
            match bpp {
                2 => {
                    while x + 2 <= tile.width {
                        let l0 = line_at(x);
                        let l1 = line_at(x + 1);
                        let dst = (row_dst_of(pixel) * self.height + col_dst) * 2;
                        let out = &mut output[dst..dst + tile.height * 2];
                        for ((px, &c0), &c1) in out.chunks_exact_mut(2).zip(l0).zip(l1) {
                            px[0] = c0;
                            px[1] = c1;
                        }
                        x += 2;
                        pixel += 1;
                    }
                }
                3 => {
                    while x + 3 <= tile.width {
                        let l0 = line_at(x);
                        let l1 = line_at(x + 1);
                        let l2 = line_at(x + 2);
                        let dst = (row_dst_of(pixel) * self.height + col_dst) * 3;
                        let out = &mut output[dst..dst + tile.height * 3];
                        for (((px, &c0), &c1), &c2) in
                            out.chunks_exact_mut(3).zip(l0).zip(l1).zip(l2)
                        {
                            px[0] = c0;
                            px[1] = c1;
                            px[2] = c2;
                        }
                        x += 3;
                        pixel += 1;
                    }
                }
                4 => {
                    while x + 4 <= tile.width {
                        let l0 = line_at(x);
                        let l1 = line_at(x + 1);
                        let l2 = line_at(x + 2);
                        let l3 = line_at(x + 3);
                        let dst = (row_dst_of(pixel) * self.height + col_dst) * 4;
                        let out = &mut output[dst..dst + tile.height * 4];
                        for ((((px, &c0), &c1), &c2), &c3) in
                            out.chunks_exact_mut(4).zip(l0).zip(l1).zip(l2).zip(l3)
                        {
                            px[0] = c0;
                            px[1] = c1;
                            px[2] = c2;
                            px[3] = c3;
                        }
                        x += 4;
                        pixel += 1;
                    }
                }
                _ => unreachable!(),
            }
            // Trailing partial pixel split across the right tile boundary.
            while x < tile.width {
                place_channel(x, pixel, channel, output);
                x += 1;
                channel += 1;
            }
            return Ok(());
        }

        while x < tile.width {
            place_channel(x, pixel, channel, output);
            x += 1;
            channel += 1;
            if channel == bpp {
                channel = 0;
                pixel += 1;
            }
        }
        Ok(())
    }
}
