// SPDX-License-Identifier: MIT OR Apache-2.0
//! Direct execution on Gaudi 2. Importing this crate never acquires a device.
pub mod arena;
pub mod collective;
pub mod dec;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod dmabuf;
pub mod firmware;
pub mod golden;
mod host;
pub mod kernel;
pub mod packets;
pub mod pdma;
pub mod rot;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod runtime;
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub mod scal;
pub mod tpc;
pub mod trace;
