// SPDX-License-Identifier: MIT OR Apache-2.0
//! Host tiling over the existing two-worker, one-byte ROT descriptor.
use super::{Error, Plan, Plane, Result, Turn};
use g2cf_proto::rot::{
    ALIGNMENT, BLOCK, CAPS_STOCK, GUARD, MAX_HEIGHT, MAX_JOBS, MAX_WIDTH, MODE_QUEUE,
    PROGRAM_BYTES, PROGRAM_SLOT,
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
/// Output is dense. A half turn uses two clockwise passes and a full-size
/// intermediate image. The plan owns no device addresses.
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
    turn: Turn,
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
            turn: if angle == Angle::Ccw90 {
                Turn::CounterClockwise
            } else {
                Turn::Clockwise
            },
        };
        let second = (angle == Angle::HalfTurn).then(|| Pass {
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
        [last.height, last.row_bytes / last.pixel_bytes]
    }

    /// Exact length of the returned image.
    #[must_use]
    pub fn output_bytes(&self) -> usize {
        self.first.row_bytes * self.first.height
    }

    /// Paired queue submissions, including both passes for a half turn.
    /// Each odd final tile shares its submission with a checked 8 × 8 filler.
    #[must_use]
    pub fn jobs(&self) -> u32 {
        self.jobs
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
        let binding = plan.binding(0)?;
        let mut ordinal = completed;
        self.apply(input, completed, |planes, inputs| {
            ordinal += 1;
            let table = (binding.mode == MODE_QUEUE)
                .then(|| plan.table(ordinal, planes))
                .transpose()?;
            if plan.caps == CAPS_STOCK {
                plan.stock_cg(ordinal)?;
            }
            let run = |index: usize| {
                let plane = planes[index];
                let rank = index as u32;
                let words = plan.packet(rank, ordinal, plane)?;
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
                plan.model_packet(rank, plane, inputs[index], &words)
            };
            Ok([run(0)?, run(1)?])
        })
    }

    pub(crate) fn apply<E: From<Error>>(
        &self,
        input: &[u8],
        completed: u32,
        mut submit: impl FnMut([Plane; 2], [&[u8]; 2]) -> std::result::Result<[Vec<u8>; 2], E>,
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
                .run(input, &mut intermediate, &mut scratch, &mut submit)?;
            second.run(&intermediate, &mut output, &mut scratch, &mut submit)?;
        } else {
            self.first
                .run(input, &mut output, &mut scratch, &mut submit)?;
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
    plane: Plane,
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
        let src = GUARD.next_multiple_of(ALIGNMENT);
        let dst = (src + w * (h + 1) + 2 * GUARD).next_multiple_of(ALIGNMENT);
        Tile {
            col,
            row,
            width,
            height,
            plane: Plane::dense(w, h, src, dst, self.turn),
        }
    }

    fn run<E: From<Error>>(
        self,
        input: &[u8],
        output: &mut [u8],
        scratch: &mut [Vec<u8>; 2],
        submit: &mut impl FnMut([Plane; 2], [&[u8]; 2]) -> std::result::Result<[Vec<u8>; 2], E>,
    ) -> std::result::Result<(), E> {
        for job in 0..self.jobs() {
            let pair = [self.tile(2 * job), self.tile(2 * job + 1)];
            for (t, buf) in pair.into_iter().zip(scratch.iter_mut()) {
                buf.clear();
                buf.resize((t.plane.width * t.plane.height) as usize, 0);
                for y in 0..t.height {
                    let src = (t.row + y) * self.stride + t.col;
                    let dst = y * t.plane.width as usize;
                    buf[dst..dst + t.width].copy_from_slice(&input[src..src + t.width]);
                }
            }
            let rotated = submit(pair.map(|t| t.plane), [&scratch[0], &scratch[1]])?;
            for (t, bytes) in pair.into_iter().zip(rotated) {
                self.place(t, &bytes, output)?;
            }
        }
        Ok(())
    }

    fn place(self, tile: Tile, bytes: &[u8], output: &mut [u8]) -> Result<()> {
        let pitch = tile.plane.height as usize;
        if bytes.len() != pitch * tile.plane.width as usize {
            return Err(Error::Readback);
        }
        // A hardware output row carries one byte of each output pixel.
        // Recover that byte's index using the *global* input column because
        // a tile boundary may split even a single RGB pixel.
        for x in 0..tile.width {
            let byte = tile.col + x;
            let channel = byte % self.pixel_bytes;
            let pixel = byte / self.pixel_bytes;
            let (src, row, col) = match self.turn {
                Turn::Clockwise => (
                    x * pitch + pitch - tile.height,
                    pixel,
                    self.height - tile.row - tile.height,
                ),
                Turn::CounterClockwise => (
                    (tile.plane.width as usize - 1 - x) * pitch,
                    self.row_bytes / self.pixel_bytes - 1 - pixel,
                    tile.row,
                ),
            };
            let line = &bytes[src..src + tile.height];
            let dst = (row * self.height + col) * self.pixel_bytes + channel;
            if self.pixel_bytes == 1 {
                output[dst..dst + line.len()].copy_from_slice(line);
            } else {
                for (i, &b) in line.iter().enumerate() {
                    output[dst + i * self.pixel_bytes] = b;
                }
            }
        }
        Ok(())
    }
}
