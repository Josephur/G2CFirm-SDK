//! Gaudi 2 HLS2 8-OAM scale-up NIC wiring and port-mask isolation helpers.
//!
//! Tier B `HCL` (`11f9114b`) `hcl/src/platform/gaudi2/connectivity_autogen_HLS2.cpp`
//! lines 1–244 and `drivers.gpu.linux-nic.kernel` (`4e474210`)
//! `drivers/infiniband/hw/hbl/hbl_verbs.c` lines 53–90.

use super::MAX_PORTS;
use crate::ProtoError;

pub const HLS2_MODULES: usize = 8;
pub const HLS2_EXTERNAL_PORTS: [u8; 3] = [8, 22, 23];
pub const HLS2_EXTERNAL_MASK: u32 = (1 << 8) | (1 << 22) | (1 << 23);
pub const HLS2_INTERNAL_MASK: u32 = 0x00ff_ffff & !HLS2_EXTERNAL_MASK;

/// One physical scale-up link between two OAM modules on an HLS2 baseboard.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ScaleUpLink {
    pub local_port: u8,
    pub remote_port: u8,
    pub sub_nic: u8,
}

/// Complete 8x24 HLS2 baseboard wiring table: `(remote_module, remote_port, sub_nic)`
/// per `(local_module, local_port)`. `remote_module == 0xff` marks external scale-out ports.
#[rustfmt::skip]
const HLS2_MAP: [[(u8, u8, u8); MAX_PORTS]; HLS2_MODULES] = [
    // Module 0
    [
        (3, 0, 0), (3, 1, 1), (7, 2, 0), (3, 3, 2), (7, 4, 1), (7, 5, 2),
        (4, 6, 0), (4, 7, 1), (0xff, 8, 0), (4, 9, 2), (2, 16, 0), (2, 17, 1),
        (2, 18, 2), (1, 13, 0), (1, 14, 1), (1, 15, 2), (6, 16, 0), (6, 17, 1),
        (6, 18, 2), (5, 19, 0), (5, 20, 1), (5, 21, 2), (0xff, 22, 1), (0xff, 23, 2),
    ],
    // Module 1
    [
        (2, 0, 0), (2, 1, 1), (6, 2, 0), (2, 3, 2), (6, 4, 1), (6, 5, 2),
        (5, 6, 0), (5, 7, 1), (0xff, 8, 0), (5, 9, 2), (7, 10, 0), (7, 11, 1),
        (7, 12, 2), (0, 13, 0), (0, 14, 1), (0, 15, 2), (3, 16, 0), (3, 17, 1),
        (3, 18, 2), (4, 19, 0), (4, 20, 1), (4, 21, 2), (0xff, 22, 1), (0xff, 23, 2),
    ],
    // Module 2
    [
        (1, 0, 0), (1, 1, 1), (5, 2, 0), (1, 3, 2), (5, 4, 1), (5, 5, 2),
        (6, 6, 0), (6, 7, 1), (0xff, 8, 0), (6, 9, 2), (3, 10, 0), (3, 11, 1),
        (3, 12, 2), (4, 13, 0), (4, 14, 1), (4, 15, 2), (0, 10, 0), (0, 11, 1),
        (0, 12, 2), (7, 19, 0), (7, 20, 1), (7, 21, 2), (0xff, 22, 1), (0xff, 23, 2),
    ],
    // Module 3
    [
        (0, 0, 0), (0, 1, 1), (4, 2, 0), (0, 3, 2), (4, 4, 1), (4, 5, 2),
        (7, 6, 0), (7, 7, 1), (0xff, 8, 0), (7, 9, 2), (2, 10, 0), (2, 11, 1),
        (2, 12, 2), (5, 13, 0), (5, 14, 1), (5, 15, 2), (1, 16, 0), (1, 17, 1),
        (1, 18, 2), (6, 19, 0), (6, 20, 1), (6, 21, 2), (0xff, 22, 1), (0xff, 23, 2),
    ],
    // Module 4
    [
        (7, 0, 0), (7, 1, 1), (3, 2, 0), (7, 3, 2), (3, 4, 1), (3, 5, 2),
        (0, 6, 0), (0, 7, 1), (0xff, 8, 0), (0, 9, 2), (5, 10, 0), (5, 11, 1),
        (5, 12, 2), (2, 13, 0), (2, 14, 1), (2, 15, 2), (6, 10, 0), (6, 11, 1),
        (6, 12, 2), (1, 19, 0), (1, 20, 1), (1, 21, 2), (0xff, 22, 1), (0xff, 23, 2),
    ],
    // Module 5
    [
        (6, 0, 0), (6, 1, 1), (2, 2, 0), (6, 3, 2), (2, 4, 1), (2, 5, 2),
        (1, 6, 0), (1, 7, 1), (0xff, 8, 0), (1, 9, 2), (4, 10, 0), (4, 11, 1),
        (4, 12, 2), (3, 13, 0), (3, 14, 1), (3, 15, 2), (7, 16, 0), (7, 17, 1),
        (7, 18, 2), (0, 19, 0), (0, 20, 1), (0, 21, 2), (0xff, 22, 1), (0xff, 23, 2),
    ],
    // Module 6
    [
        (5, 0, 0), (5, 1, 1), (1, 2, 0), (5, 3, 2), (1, 4, 1), (1, 5, 2),
        (2, 6, 0), (2, 7, 1), (0xff, 8, 0), (2, 9, 2), (4, 16, 0), (4, 17, 1),
        (4, 18, 2), (7, 13, 0), (7, 14, 1), (7, 15, 2), (0, 16, 0), (0, 17, 1),
        (0, 18, 2), (3, 19, 0), (3, 20, 1), (3, 21, 2), (0xff, 22, 1), (0xff, 23, 2),
    ],
    // Module 7
    [
        (4, 0, 0), (4, 1, 1), (0, 2, 0), (4, 3, 2), (0, 4, 1), (0, 5, 2),
        (3, 6, 0), (3, 7, 1), (0xff, 8, 0), (3, 9, 2), (1, 10, 0), (1, 11, 1),
        (1, 12, 2), (6, 13, 0), (6, 14, 1), (6, 15, 2), (5, 16, 0), (5, 17, 1),
        (5, 18, 2), (2, 19, 0), (2, 20, 1), (2, 21, 2), (0xff, 22, 1), (0xff, 23, 2),
    ],
];

/// Return the three direct scale-up links connecting `local_module` to `remote_module`,
/// ordered by `sub_nic` (`0, 1, 2`).
pub fn hls2_peer_links(local_module: u8, remote_module: u8) -> Result<[ScaleUpLink; 3], ProtoError> {
    if usize::from(local_module) >= HLS2_MODULES
        || usize::from(remote_module) >= HLS2_MODULES
        || local_module == remote_module
    {
        return Err(ProtoError::OutOfRange);
    }
    let mut out = [ScaleUpLink {
        local_port: 0,
        remote_port: 0,
        sub_nic: 0,
    }; 3];
    let mut found = 0u8;
    for (local_port, &(rmod, rport, sub)) in HLS2_MAP[usize::from(local_module)].iter().enumerate() {
        if rmod == remote_module {
            if sub >= 3 || found & (1 << sub) != 0 {
                return Err(ProtoError::OutOfRange);
            }
            out[usize::from(sub)] = ScaleUpLink {
                local_port: local_port as u8,
                remote_port: rport,
                sub_nic: sub,
            };
            found |= 1 << sub;
        }
    }
    if found != 0b111 {
        return Err(ProtoError::OutOfRange);
    }
    Ok(out)
}

/// Compute the exact non-zero 0-based hardware NIC port bitmask connecting
/// `local_module` ONLY to the listed `peer_modules` (never external or unowned peers).
pub fn hls2_hw_ports_mask(local_module: u8, peer_modules: &[u8]) -> Result<u32, ProtoError> {
    if usize::from(local_module) >= HLS2_MODULES || peer_modules.is_empty() {
        return Err(ProtoError::OutOfRange);
    }
    let mut seen_peers = 0u8;
    let mut mask = 0u32;
    for &peer in peer_modules {
        if usize::from(peer) >= HLS2_MODULES
            || peer == local_module
            || seen_peers & (1 << peer) != 0
        {
            return Err(ProtoError::OutOfRange);
        }
        seen_peers |= 1 << peer;
        for link in hls2_peer_links(local_module, peer)? {
            mask |= 1u32 << link.local_port;
        }
    }
    if mask == 0 || mask & HLS2_EXTERNAL_MASK != 0 || mask >> MAX_PORTS != 0 {
        return Err(ProtoError::OutOfRange);
    }
    Ok(mask)
}

/// Map a 0-based HW NIC port index to its dense 1-based IB port number given the
/// device's enabled `device_hw_ports_mask` (Tier B `hbl_verbs.c:53-90`).
pub fn hw_port_to_ib_port(hw_port: u8, device_hw_ports_mask: u32) -> Result<u8, ProtoError> {
    if usize::from(hw_port) >= MAX_PORTS
        || device_hw_ports_mask >> MAX_PORTS != 0
        || device_hw_ports_mask & (1u32 << hw_port) == 0
    {
        return Err(ProtoError::OutOfRange);
    }
    let lower = device_hw_ports_mask & ((1u32 << hw_port) - 1);
    Ok(lower.count_ones() as u8 + 1)
}

/// Convert a strict non-zero 0-based HW port mask into the kernel's 1-based IB
/// `ports_mask` (`hbl_ibv_alloc_ucontext_req.ports_mask`). Refuses `0` (which the
/// kernel interprets as "open ALL ports"!) and refuses disabled/out-of-range ports.
pub fn hw_mask_to_ib_mask(requested_hw_mask: u32, device_hw_ports_mask: u32) -> Result<u64, ProtoError> {
    if requested_hw_mask == 0
        || requested_hw_mask >> MAX_PORTS != 0
        || device_hw_ports_mask >> MAX_PORTS != 0
        || (requested_hw_mask & !device_hw_ports_mask) != 0
        || (requested_hw_mask & HLS2_EXTERNAL_MASK) != 0
    {
        return Err(ProtoError::OutOfRange);
    }
    let mut ib_mask = 0u64;
    for hw_port in 0..MAX_PORTS as u8 {
        if requested_hw_mask & (1u32 << hw_port) != 0 {
            let ib_port = hw_port_to_ib_port(hw_port, device_hw_ports_mask)?;
            ib_mask |= 1u64 << ib_port;
        }
    }
    if ib_mask == 0 || ib_mask & 1 != 0 {
        return Err(ProtoError::OutOfRange);
    }
    Ok(ib_mask)
}

/// Fail-closed verification of the kernel's `GET_CONTEXT` response
/// (`hbl_ibv_alloc_ucontext_resp`: `ports_mask`, `hw_ports_mask`, `ext_ports_mask`)
/// against our strictly requested non-zero masks.
///
/// Tier B `hbl_verbs.c` (`hbl_ib_alloc_ucontext`):
/// - `resp_ib_ports_mask`: 1-based IB mask of ports opened for **this context**.
/// - `resp_hw_ports_mask`: 0-based HW mask of all enabled ports on **this device**.
/// - `resp_ext_ports_mask`: 1-based IB mask of external ports on **this device**.
///
/// Must pass BEFORE any `SET_PORT_EX`, CQ, FIFO, or QP creation.
pub fn verify_opened_ucontext_masks(
    requested_hw_mask: u32,
    expected_ib_mask: u64,
    resp_ib_ports_mask: u64,
    resp_hw_ports_mask: u64,
    resp_ext_ports_mask: u64,
) -> Result<(), ProtoError> {
    if requested_hw_mask == 0
        || expected_ib_mask == 0
        || expected_ib_mask & 1 != 0
        || requested_hw_mask & HLS2_EXTERNAL_MASK != 0
        || resp_hw_ports_mask == 0
        || resp_hw_ports_mask >> MAX_PORTS != 0
    {
        return Err(ProtoError::OutOfRange);
    }
    let device_hw_mask = resp_hw_ports_mask as u32;
    let derived_ib_mask = hw_mask_to_ib_mask(requested_hw_mask, device_hw_mask)?;
    if derived_ib_mask != expected_ib_mask
        || resp_ib_ports_mask != expected_ib_mask
        || (resp_ib_ports_mask & resp_ext_ports_mask) != 0
        || resp_ib_ports_mask.count_ones() != requested_hw_mask.count_ones()
    {
        return Err(ProtoError::OutOfRange);
    }
    Ok(())
}

/// 64-bit LBW address of `CP_FENCE3_RDATA_4` inside physical NIC port `p`'s QMAN
/// (`CFG_BASE + mmNIC<m>_QM<p>_CP_FENCE3_RDATA_4`, Tier B `gaudi2_blocks_linux_driver.h`).
pub const fn nic_qman_fence3_addr(port: u8) -> Result<u64, ProtoError> {
    if port as usize >= MAX_PORTS {
        return Err(ProtoError::OutOfRange);
    }
    let m = (port >> 1) as u64;
    let p = (port & 1) as u64;
    Ok(0x1000_007f_fd41_a2dc + m * 0x8_0000 + p * 0x2_0000)
}

/// 64-bit LBW address of unsecured UMR DB FIFO (`hw_id = usr_fifo_num - 1` in `0..30`).
/// Tier B `gaudi2_cn.c:328-352`, `gaudi2_blocks_linux_driver.h`.
pub const fn nic_umr_db_addr(port: u8, usr_fifo_num: u32) -> Result<u64, ProtoError> {
    if port as usize >= MAX_PORTS || usr_fifo_num == 0 || usr_fifo_num > 30 {
        return Err(ProtoError::OutOfRange);
    }
    let hw_id = (usr_fifo_num - 1) as u64;
    let m = (port >> 1) as u64;
    let p = (port & 1) as u64;
    let umr_block = hw_id >> 1;
    let db_off = if hw_id & 1 == 1 { 0x80 } else { 0 };
    Ok(0x1000_007f_fd40_0000 + m * 0x8_0000 + p * 0x2_0000 + umr_block * 0x1000 + db_off)
}
