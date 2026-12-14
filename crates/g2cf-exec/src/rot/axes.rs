// SPDX-License-Identifier: MIT OR Apache-2.0
//! Rectangular, integer-coordinate transforms of one-byte planes.
use super::*;

/// The eight orientations of a rectangle. Variant values follow the
/// TIFF/EXIF orientation tag. Wire request codes are a separate namespace.
/// The origin is at the top left. X increases to the right and Y down.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Orientation {
    Identity = 1,
    /// Reverse the X coordinate (left to right).
    MirrorX = 2,
    HalfTurn = 3,
    /// Reverse the Y coordinate (top to bottom).
    MirrorY = 4,
    /// Reflect across the main diagonal.
    Transpose = 5,
    Cw90 = 6,
    /// Reflect across the anti-diagonal.
    Transverse = 7,
    Ccw90 = 8,
}

impl Orientation {
    /// Decode the worker request field. For an EXIF tag use `try_from(u8)`.
    pub const fn from_wire(code: u32) -> Result<Self> {
        match code {
            CW90 => Ok(Self::Cw90),
            CCW90 => Ok(Self::Ccw90),
            TRANSPOSE => Ok(Self::Transpose),
            TRANSVERSE => Ok(Self::Transverse),
            IDENTITY => Ok(Self::Identity),
            MIRROR_X => Ok(Self::MirrorX),
            MIRROR_Y => Ok(Self::MirrorY),
            HALF => Ok(Self::HalfTurn),
            _ => Err(Error::Request),
        }
    }

    /// Whether the output width is the input height.
    #[must_use]
    pub const fn swaps_axes(self) -> bool {
        matches!(
            self,
            Self::Cw90 | Self::Ccw90 | Self::Transpose | Self::Transverse
        )
    }

    /// Encode the worker request field. For example, EXIF tag 3 is
    /// [Self::HalfTurn] and maps to wire code 8.
    #[must_use]
    pub const fn wire_code(self) -> u32 {
        match self {
            Self::Identity => IDENTITY,
            Self::MirrorX => MIRROR_X,
            Self::HalfTurn => HALF,
            Self::MirrorY => MIRROR_Y,
            Self::Transpose => TRANSPOSE,
            Self::Cw90 => CW90,
            Self::Transverse => TRANSVERSE,
            Self::Ccw90 => CCW90,
        }
    }
}

impl TryFrom<u8> for Orientation {
    type Error = Error;

    fn try_from(value: u8) -> Result<Self> {
        Ok(match value {
            1 => Self::Identity,
            2 => Self::MirrorX,
            3 => Self::HalfTurn,
            4 => Self::MirrorY,
            5 => Self::Transpose,
            6 => Self::Cw90,
            7 => Self::Transverse,
            8 => Self::Ccw90,
            _ => return Err(Error::Request),
        })
    }
}

/// One oriented U8 plane with byte offsets relative to its worker's lane.
/// Transforms other than the two quarter turns require [Plan::axes_queue].
pub type OrientedPlane = Plane<Orientation>;

impl From<Plane> for OrientedPlane {
    fn from(p: Plane) -> Self {
        Self {
            width: p.width,
            height: p.height,
            src: p.src,
            dst: p.dst,
            src_stride: p.src_stride,
            dst_stride: p.dst_stride,
            turn: match p.turn {
                Turn::Clockwise => Orientation::Cw90,
                Turn::CounterClockwise => Orientation::Ccw90,
            },
        }
    }
}

impl OrientedPlane {
    /// Dense input and output. A vertically reversed read needs one
    /// additional guarded source row before `src`.
    #[must_use]
    pub const fn oriented(width: u32, height: u32, src: u32, dst: u32, turn: Orientation) -> Self {
        Self {
            width,
            height,
            src,
            dst,
            turn,
            src_stride: width,
            dst_stride: if turn.swaps_axes() { height } else { width },
        }
    }

    /// Number of output rows.
    #[must_use]
    pub const fn output_height(self) -> u32 {
        if self.turn.swaps_axes() {
            self.width
        } else {
            self.height
        }
    }

    /// Dense output row length in bytes, independent of the stride.
    #[must_use]
    pub const fn output_width(self) -> u32 {
        if self.turn.swaps_axes() {
            self.height
        } else {
            self.width
        }
    }
}
