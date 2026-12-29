// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pure-Rust Linux `/dev/infiniband/uverbs*` UAPI client for Gaudi 2 (`hbl` IB driver).
//!
//! Zero `libibverbs`, zero `libhbl`, zero `libSynapse`, zero `HCCL`.
//! Talks directly to the kernel `uverbs` character device via `write(2)`,
//! `ioctl(RDMA_VERBS_IOCTL)`, and `mmap(2)`.
//!
//! Provenance (Tier B):
//! - Linux UAPI `include/uapi/rdma/{ib_user_verbs.h,ib_user_ioctl_verbs.h,rdma_user_ioctl.h,rdma_user_ioctl_cmds.h}`
//! - Habana Labs 1.24.2 `include/uapi/rdma/{hbl-abi.h,hbl_user_ioctl_verbs.h,hbl_user_ioctl_cmds.h}`
//! - Habana Labs 1.24.2 `drivers/infiniband/hw/hbl/{hbl_verbs.c,hbl_set_port_ex.c,hbl_query_port.c,hbl_usr_fifo.c}`
//! - `drivers/net/ethernet/intel/hbl_cn/gaudi2/gaudi2_cn.c` (HW bug guards H6-3280 / H6-3399, syndromes).
//!
//! Safety guarantees enforced unconditionally:
//! 1. **Never pass `ports_mask == 0`** (which the kernel interprets as "open ALL ports").
//! 2. Immediately verify the kernel's `GET_CONTEXT` response masks via
//!    [`verify_opened_ucontext_masks`] before any `SET_PORT_EX`, CQ, FIFO, or QP call.
//! 3. Gate every per-port call against `allowed_ib_mask`.
//! 4. Unmap all `mmap`ped regions and destroy `UsrFifo`/`Qp`/`Cq`/`Pd`/`async_fd`
//!    and `uverbs_fd` BEFORE closing `core_fd`.

use g2cf_proto::network::{
    MAX_PORTS,
    topology::{
        HLS2_EXTERNAL_MASK, hw_mask_to_ib_mask, hw_port_to_ib_port, verify_opened_ucontext_masks,
    },
};
use std::collections::BTreeMap;
use std::ffi::{c_int, c_ulong, c_void};
use std::fs::{self, File, OpenOptions};
use std::io;
use std::mem::{offset_of, size_of};
use std::os::fd::{AsRawFd, FromRawFd, RawFd};
use std::path::{Path, PathBuf};
use std::ptr::{self, NonNull};
use std::time::{Duration, Instant};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

// Linux uverbs write(2) command opcodes (include/uapi/rdma/ib_user_verbs.h).
const IB_CMD_GET_CONTEXT: u32 = 0;
const IB_CMD_QUERY_PORT: u32 = 2;
const IB_CMD_ALLOC_PD: u32 = 3;
const IB_CMD_DEALLOC_PD: u32 = 4;
const IB_CMD_CREATE_CQ: u32 = 18;
const IB_CMD_DESTROY_CQ: u32 = 20;
const IB_CMD_CREATE_QP: u32 = 24;
const IB_CMD_QUERY_QP: u32 = 25;
const IB_CMD_EX_MODIFY_QP: u32 = 26 | 0x8000_0000;
const IB_CMD_DESTROY_QP: u32 = 27;

// Linux uverbs ioctl(2) constants (rdma_user_ioctl.h, hbl_user_ioctl_cmds.h).
const RDMA_VERBS_IOCTL: c_ulong = 0xc018_1b01;
const RDMA_DRIVER_HBL: u32 = 21;
const UVERBS_ATTR_F_MANDATORY: u16 = 0x1;
const UVERBS_NS_DRIVER: u16 = 1 << 12;

const HBL_OBJ_USR_FIFO: u16 = UVERBS_NS_DRIVER;
const HBL_OBJ_SET_PORT_EX: u16 = UVERBS_NS_DRIVER + 1;
const HBL_OBJ_QUERY_PORT: u16 = UVERBS_NS_DRIVER + 2;

const HBL_METHOD_USR_FIFO_CREATE: u16 = UVERBS_NS_DRIVER;
const HBL_METHOD_USR_FIFO_DESTROY: u16 = UVERBS_NS_DRIVER + 1;
const HBL_ATTR_USR_FIFO_CREATE_IN: u16 = UVERBS_NS_DRIVER;
const HBL_ATTR_USR_FIFO_CREATE_OUT: u16 = UVERBS_NS_DRIVER + 1;
const HBL_ATTR_USR_FIFO_CREATE_HANDLE: u16 = UVERBS_NS_DRIVER + 2;
const HBL_ATTR_USR_FIFO_DESTROY_HANDLE: u16 = UVERBS_NS_DRIVER;

const HBL_METHOD_SET_PORT_EX: u16 = UVERBS_NS_DRIVER;
const HBL_METHOD_QUERY_PORT: u16 = UVERBS_NS_DRIVER + 1;
const HBL_ATTR_SET_PORT_EX_IN: u16 = UVERBS_NS_DRIVER;
const HBL_ATTR_QUERY_PORT_IN: u16 = UVERBS_NS_DRIVER;
const HBL_ATTR_QUERY_PORT_OUT: u16 = UVERBS_NS_DRIVER + 1;

// IB enums (include/rdma/ib_verbs.h, hbl-abi.h).
const IB_QPT_RC: u8 = 2;
const IB_QPS_RESET: u8 = 0;
const IB_QPS_INIT: u8 = 1;
const IB_QPS_RTR: u8 = 2;
const IB_QPS_RTS: u8 = 3;

const IB_QP_STATE: u32 = 1 << 0;
const IB_QP_ACCESS_FLAGS: u32 = 1 << 3;
const IB_QP_PKEY_INDEX: u32 = 1 << 4;
const IB_QP_PORT: u32 = 1 << 5;
const IB_QP_AV: u32 = 1 << 7;
const IB_QP_PATH_MTU: u32 = 1 << 8;
const IB_QP_TIMEOUT: u32 = 1 << 9;
const IB_QP_RETRY_CNT: u32 = 1 << 10;
const IB_QP_RNR_RETRY: u32 = 1 << 11;
const IB_QP_RQ_PSN: u32 = 1 << 12;
const IB_QP_MAX_QP_RD_ATOMIC: u32 = 1 << 13;
const IB_QP_MIN_RNR_TIMER: u32 = 1 << 15;
const IB_QP_SQ_PSN: u32 = 1 << 16;
const IB_QP_MAX_DEST_RD_ATOMIC: u32 = 1 << 17;
const IB_QP_DEST_QPN: u32 = 1 << 20;

const IB_ACCESS_LOCAL_WRITE: u32 = 1;
const IB_ACCESS_REMOTE_WRITE: u32 = 2;
const IB_ACCESS_REMOTE_READ: u32 = 4;

pub const HBL_IB_MTU_8192: u8 = 6;
pub const HBL_WQ_WRITE: u8 = 1;
pub const HBL_CQ_TYPE_QP: u8 = 0;
pub const HBL_CNI_DB_FIFO_TYPE_DB: u8 = 0;

/// Work-queue backing memory location passed to `SET_PORT_EX`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum WqPlacement {
    /// Host DMA-coherent WQ buffers (`HBL_CNI_MEM_HOST`), mmapped directly to userspace
    /// for zero-`libibverbs` raw host SWQ/RWQ + UMR `DB_FIFO` posting.
    Host = 1,
    /// On-card HBM WQ buffers (`HBL_CNI_MEM_DEVICE`), used for on-device NIC ARC QMAN WTD.
    Device = 2,
}

const PROT_READ: c_int = 1;
const PROT_WRITE: c_int = 2;
const MAP_SHARED: c_int = 1;
const F_GETFL: c_int = 3;
const F_SETFL: c_int = 4;
const O_NONBLOCK: c_int = 0x800;

unsafe extern "C" {
    fn write(fd: c_int, buf: *const c_void, count: usize) -> isize;
    fn read(fd: c_int, buf: *mut c_void, count: usize) -> isize;
    fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
    fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> c_int;
}

// ---------- Exact Linux x86-64 / HBL 1.24.2 UAPI wire structures ----------

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct IbUverbsCmdHdr {
    command: u32,
    in_words: u16,
    out_words: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct IbUverbsExCmdHdr {
    response: u64,
    provider_in_words: u16,
    provider_out_words: u16,
    cmd_hdr_reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct IbUverbsGetContext {
    response: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct HblAllocUcontextReq {
    ports_mask: u64,
    core_fd: i32,
    use_dvs: u8,
    reserved: [u8; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct IbUverbsGetContextResp {
    async_fd: u32,
    num_comp_vectors: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct HblAllocUcontextResp {
    pub ports_mask: u64,
    pub cap_mask: u64,
    pub ext_ports_mask: u64,
    pub hw_ports_mask: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct IbUverbsQueryPort {
    response: u64,
    port_num: u8,
    reserved: [u8; 7],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct IbUverbsQueryPortResp {
    pub port_cap_flags: u32,
    pub max_msg_sz: u32,
    pub bad_pkey_cntr: u32,
    pub qkey_viol_cntr: u32,
    pub gid_tbl_len: u32,
    pub pkey_tbl_len: u16,
    pub lid: u16,
    pub sm_lid: u16,
    pub state: u8,
    pub max_mtu: u8,
    pub active_mtu: u8,
    pub lmc: u8,
    pub max_vl_num: u8,
    pub sm_sl: u8,
    pub subnet_timeout: u8,
    pub init_type_reply: u8,
    pub active_width: u8,
    pub active_speed: u8,
    pub phys_state: u8,
    pub link_layer: u8,
    pub flags: u8,
    pub reserved: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct IbUverbsAllocPd {
    response: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct IbUverbsAllocPdResp {
    pd_handle: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct HblAllocPdResp {
    pdn: u32,
    reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct IbUverbsDeallocPd {
    pd_handle: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct IbUverbsCreateCq {
    response: u64,
    user_handle: u64,
    cqe: u32,
    comp_vector: u32,
    comp_channel: i32,
    reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct HblCreateCqReq {
    port_num: u32,
    cq_type: u8,
    flags: u8,
    reserved: [u8; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct IbUverbsCreateCqResp {
    cq_handle: u32,
    cqe: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct HblCreateCqResp {
    pub mem_handle: u64,
    pub pi_handle: u64,
    pub regs_handle: u64,
    pub regs_offset: u32,
    pub cq_num: u32,
    pub cq_size: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct IbUverbsDestroyCq {
    response: u64,
    cq_handle: u32,
    reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct IbUverbsDestroyCqResp {
    comp_events_reported: u32,
    async_events_reported: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct IbUverbsCreateQp {
    response: u64,
    user_handle: u64,
    pd_handle: u32,
    send_cq_handle: u32,
    recv_cq_handle: u32,
    srq_handle: u32,
    max_send_wr: u32,
    max_recv_wr: u32,
    max_send_sge: u32,
    max_recv_sge: u32,
    max_inline_data: u32,
    sq_sig_all: u8,
    qp_type: u8,
    is_srq: u8,
    reserved: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct IbUverbsCreateQpResp {
    qp_handle: u32,
    qpn: u32,
    max_send_wr: u32,
    max_recv_wr: u32,
    max_send_sge: u32,
    max_recv_sge: u32,
    max_inline_data: u32,
    reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct IbUverbsQpDest {
    dgid: [u8; 16],
    flow_label: u32,
    dlid: u16,
    reserved: u16,
    sgid_index: u8,
    hop_limit: u8,
    traffic_class: u8,
    sl: u8,
    src_path_bits: u8,
    static_rate: u8,
    is_global: u8,
    port_num: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct IbUverbsModifyQp {
    dest: IbUverbsQpDest,
    alt_dest: IbUverbsQpDest,
    qp_handle: u32,
    attr_mask: u32,
    qkey: u32,
    rq_psn: u32,
    sq_psn: u32,
    dest_qp_num: u32,
    qp_access_flags: u32,
    pkey_index: u16,
    alt_pkey_index: u16,
    qp_state: u8,
    cur_qp_state: u8,
    path_mtu: u8,
    path_mig_state: u8,
    en_sqd_async_notify: u8,
    max_rd_atomic: u8,
    max_dest_rd_atomic: u8,
    min_rnr_timer: u8,
    port_num: u8,
    timeout: u8,
    retry_cnt: u8,
    rnr_retry: u8,
    alt_port_num: u8,
    alt_timeout: u8,
    reserved: [u8; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct IbUverbsExModifyQp {
    base: IbUverbsModifyQp,
    rate_limit: u32,
    reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct HblModifyQpReq {
    local_key: u32,
    remote_key: u32,
    congestion_wnd: u32,
    qp_num_hint: u32,
    dest_wq_size: u32,
    priority: u8,
    wq_type: u8,
    loopback: u8,
    congestion_en: u8,
    coll_lag_idx: u8,
    coll_last_in_lag: u8,
    compression_en: u8,
    sack_en: u8,
    encap_en: u8,
    encap_num: u8,
    is_coll: u8,
    wq_granularity: u8,
    coll_lag_size: u8,
    is_migration: u8,
    old_qp_num: u16,
    old_qp_port: u8,
    reserved: [u8; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct IbUverbsExModifyQpResp {
    comp_mask: u32,
    response_length: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct HblModifyQpResp {
    pub swq_mem_handle: u64,
    pub rwq_mem_handle: u64,
    pub swq_mem_size: u32,
    pub rwq_mem_size: u32,
    pub qp_num: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct IbUverbsQueryQp {
    response: u64,
    qp_handle: u32,
    attr_mask: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct IbUverbsQueryQpResp {
    dest: IbUverbsQpDest,
    alt_dest: IbUverbsQpDest,
    pub max_send_wr: u32,
    pub max_recv_wr: u32,
    pub max_send_sge: u32,
    pub max_recv_sge: u32,
    pub max_inline_data: u32,
    pub qkey: u32,
    pub rq_psn: u32,
    pub sq_psn: u32,
    pub dest_qp_num: u32,
    pub qp_access_flags: u32,
    pub pkey_index: u16,
    pub alt_pkey_index: u16,
    pub qp_state: u8,
    pub cur_qp_state: u8,
    pub path_mtu: u8,
    pub path_mig_state: u8,
    pub sq_draining: u8,
    pub max_rd_atomic: u8,
    pub max_dest_rd_atomic: u8,
    pub min_rnr_timer: u8,
    pub port_num: u8,
    pub timeout: u8,
    pub retry_cnt: u8,
    pub rnr_retry: u8,
    pub alt_port_num: u8,
    pub alt_timeout: u8,
    pub sq_sig_all: u8,
    pub reserved: [u8; 5],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct IbUverbsDestroyQp {
    response: u64,
    qp_handle: u32,
    reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct IbUverbsDestroyQpResp {
    events_reported: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct IbUverbsAttr {
    attr_id: u16,
    len: u16,
    flags: u16,
    attr_data_reserved: u16,
    data: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct IbUverbsIoctlHdr<const N: usize> {
    length: u16,
    object_id: u16,
    method_id: u16,
    num_attrs: u16,
    reserved1: i64,
    driver_id: u32,
    reserved2: u32,
    attrs: [IbUverbsAttr; N],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct HblWqArrayAttr {
    max_num_of_wqs: u32,
    max_num_of_wqes_in_wq: u32,
    mem_id: u8,
    swq_granularity: u8,
    reserved0: [u8; 6],
    reserved1: [u64; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct HblSetPortExIn {
    wq_arr_attr: [HblWqArrayAttr; 5],
    qp_wq_bp_offs: u64,
    qp_wq_bp_offs_cnt: u32,
    port_num: u32,
    atomic_fna_fifo_offs: u64,
    atomic_fna_fifo_offs_cnt: u32,
    atomic_fna_mask_size: u8,
    advanced: u8,
    reserved: [u8; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct HblQueryPortOut {
    pub max_num_of_qps: u32,
    pub num_allocated_qps: u32,
    pub max_allocated_qp_num: u32,
    pub max_cq_size: u32,
    pub max_num_of_scale_out_coll_qps: u32,
    pub max_num_of_coll_qps: u32,
    pub base_scale_out_coll_qp_num: u32,
    pub base_coll_qp_num: u32,
    pub coll_qps_offset: u32,
    pub advanced: u8,
    pub max_num_of_cqs: u8,
    pub max_num_of_usr_fifos: u8,
    pub max_num_of_encaps: u8,
    pub nic_macro_idx: u8,
    pub nic_phys_port_idx: u8,
    pub reserved: [u8; 6],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct HblUsrFifoCreateIn {
    port_num: u32,
    base_sob_addr: u32,
    num_sobs: u32,
    usr_fifo_num_hint: u32,
    mode: u8,
    dir_dup_mask: u8,
    reserved: [u8; 6],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct HblUsrFifoCreateOut {
    pub ci_handle: u64,
    pub regs_handle: u64,
    pub usr_fifo_num: u32,
    pub regs_offset: u32,
    pub size: u32,
    pub bp_thresh: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct AsyncEvent {
    pub element: u64,
    pub event_type: u32,
    pub reserved: u32,
}

const _: () = {
    assert!(size_of::<IbUverbsCmdHdr>() == 8);
    assert!(size_of::<IbUverbsExCmdHdr>() == 16);
    assert!(size_of::<IbUverbsGetContext>() == 8);
    assert!(size_of::<HblAllocUcontextReq>() == 16);
    assert!(size_of::<IbUverbsGetContextResp>() == 8);
    assert!(size_of::<HblAllocUcontextResp>() == 32);
    assert!(size_of::<IbUverbsQueryPort>() == 16);
    assert!(size_of::<IbUverbsQueryPortResp>() == 40);
    assert!(offset_of!(IbUverbsQueryPortResp, state) == 26);
    assert!(offset_of!(IbUverbsQueryPortResp, active_mtu) == 28);
    assert!(offset_of!(IbUverbsQueryPortResp, phys_state) == 36);
    assert!(size_of::<IbUverbsAllocPd>() == 8);
    assert!(size_of::<IbUverbsAllocPdResp>() == 4);
    assert!(size_of::<HblAllocPdResp>() == 8);
    assert!(size_of::<IbUverbsCreateCq>() == 32);
    assert!(size_of::<HblCreateCqReq>() == 8);
    assert!(size_of::<IbUverbsCreateCqResp>() == 8);
    assert!(size_of::<HblCreateCqResp>() == 40);
    assert!(size_of::<IbUverbsCreateQp>() == 56);
    assert!(offset_of!(IbUverbsCreateQp, qp_type) == 53);
    assert!(size_of::<IbUverbsCreateQpResp>() == 32);
    assert!(size_of::<IbUverbsQpDest>() == 32);
    assert!(size_of::<IbUverbsModifyQp>() == 112);
    assert!(size_of::<IbUverbsExModifyQp>() == 120);
    assert!(size_of::<HblModifyQpReq>() == 40);
    assert!(size_of::<IbUverbsExModifyQpResp>() == 8);
    assert!(size_of::<HblModifyQpResp>() == 32);
    assert!(size_of::<IbUverbsQueryQp>() == 16);
    assert!(size_of::<IbUverbsQueryQpResp>() == 128);
    assert!(offset_of!(IbUverbsQueryQpResp, qp_access_flags) == 100);
    assert!(offset_of!(IbUverbsQueryQpResp, qp_state) == 108);
    assert!(size_of::<IbUverbsDestroyQp>() == 16);
    assert!(size_of::<IbUverbsDestroyQpResp>() == 4);
    assert!(size_of::<IbUverbsAttr>() == 16);
    assert!(size_of::<IbUverbsIoctlHdr<0>>() == 24);
    assert!(size_of::<HblWqArrayAttr>() == 32);
    assert!(size_of::<HblSetPortExIn>() == 192);
    assert!(size_of::<HblQueryPortOut>() == 48);
    assert!(offset_of!(HblQueryPortOut, max_num_of_qps) == 0);
    assert!(offset_of!(HblQueryPortOut, max_cq_size) == 12);
    assert!(offset_of!(HblQueryPortOut, advanced) == 36);
    assert!(offset_of!(HblQueryPortOut, max_num_of_cqs) == 37);
    assert!(offset_of!(HblQueryPortOut, max_num_of_usr_fifos) == 38);
    assert!(offset_of!(HblQueryPortOut, nic_macro_idx) == 40);
    assert!(offset_of!(HblQueryPortOut, nic_phys_port_idx) == 41);
    assert!(size_of::<HblUsrFifoCreateIn>() == 24);
    assert!(size_of::<HblUsrFifoCreateOut>() == 32);
    assert!(size_of::<AsyncEvent>() == 16);
};

// ---------- Hardware syndrome and async event decoders ----------

pub fn async_event_name(event_type: u32) -> &'static str {
    match event_type {
        0 => "CQ_ERR",
        1 => "QP_FATAL",
        2 => "QP_REQ_ERR",
        3 => "QP_ACCESS_ERR",
        4 => "COMM_EST",
        5 => "SQ_DRAINED",
        6 => "PATH_MIG",
        7 => "PATH_MIG_ERR",
        8 => "DEVICE_FATAL",
        9 => "PORT_ACTIVE",
        10 => "PORT_ERR",
        _ => "UNKNOWN",
    }
}

/// Decode Gaudi 2 QPC/TXE/RXE hardware error syndrome carried in
/// `QUERY_QP`'s `qp_access_flags` (Tier B `gaudi2_cn.c`).
pub fn decode_qp_syndrome(raw_access_flags: u32) -> &'static str {
    let syn = raw_access_flags & 0xff;
    match syn {
        0x00 => "none",
        0x01 => "responder_psn_seq_err",
        0x40 => "tmr_max_retry_exceeded",
        0x41 => "qpc_not_valid",
        0x42 => "security_or_trust_violation",
        0x43 => "wq_pi_overflow",
        0x44 => "invalid_wqe_opcode",
        0x84 => "zero_size_wqe",
        0x91 => "wqe_index_mismatch",
        _ => "hardware_syndrome",
    }
}

// ---------- Sysfs discovery & 24-port link/non-interference snapshot ----------

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CardSysfs {
    pub accel_index: u32,
    pub module_id: u8,
    pub pci_bdf: String,
    pub ib_name: String,
    pub uverbs_path: PathBuf,
    pub device_hw_ports_mask: u32,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PortLinkState {
    pub ib_port: u8,
    pub state: String,
    pub phys_state: String,
    pub rate: String,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CardPortSnapshot {
    pub ib_name: String,
    pub ports: BTreeMap<u8, PortLinkState>,
}

impl CardPortSnapshot {
    pub fn read(ib_name: &str) -> Result<Self> {
        let base = PathBuf::from(format!("/sys/class/infiniband/{ib_name}/ports"));
        let mut ports = BTreeMap::new();
        for entry in fs::read_dir(&base)? {
            let entry = entry?;
            let name = entry.file_name();
            let Ok(ib_port) = name.to_string_lossy().parse::<u8>() else {
                continue;
            };
            let dir = entry.path();
            let state = fs::read_to_string(dir.join("state"))
                .unwrap_or_default()
                .trim()
                .to_owned();
            let phys_state = fs::read_to_string(dir.join("phys_state"))
                .unwrap_or_default()
                .trim()
                .to_owned();
            let rate = fs::read_to_string(dir.join("rate"))
                .unwrap_or_default()
                .trim()
                .to_owned();
            ports.insert(
                ib_port,
                PortLinkState {
                    ib_port,
                    state,
                    phys_state,
                    rate,
                },
            );
        }
        if ports.is_empty() {
            return Err(format!("no IB ports found under {}", base.display()).into());
        }
        Ok(Self {
            ib_name: ib_name.to_owned(),
            ports,
        })
    }

    /// Prove that every requested IB port in `expected_ib_mask` is `ACTIVE` and `LinkUp`.
    pub fn verify_active(&self, expected_ib_mask: u64) -> Result<()> {
        if expected_ib_mask == 0 || expected_ib_mask & 1 != 0 {
            return Err("empty or invalid expected_ib_mask".into());
        }
        for ib_port in 1..=MAX_PORTS as u8 {
            if expected_ib_mask & (1u64 << ib_port) == 0 {
                continue;
            }
            let st = self
                .ports
                .get(&ib_port)
                .ok_or_else(|| format!("{} missing IB port {ib_port}", self.ib_name))?;
            if !st.state.contains("ACTIVE") || !st.phys_state.contains("LinkUp") {
                return Err(format!(
                    "{} IB port {ib_port} not active: state='{}' phys_state='{}'",
                    self.ib_name, st.state, st.phys_state
                )
                .into());
            }
        }
        Ok(())
    }

    /// Prove that opening, using, and tearing down our assigned ports left EVERY OTHER
    /// port's link `state` and `phys_state` identical before and after.
    pub fn verify_non_interference(
        before: &Self,
        after: &Self,
        owned_ib_mask: u64,
    ) -> Result<()> {
        if before.ib_name != after.ib_name || before.ports.len() != after.ports.len() {
            return Err(format!(
                "port inventory changed on {} ({} vs {})",
                before.ib_name,
                before.ports.len(),
                after.ports.len()
            )
            .into());
        }
        for (&ib_port, pre) in &before.ports {
            if owned_ib_mask & (1u64 << ib_port) != 0 {
                continue;
            }
            let post = after
                .ports
                .get(&ib_port)
                .ok_or_else(|| format!("{} lost IB port {ib_port}", before.ib_name))?;
            if pre.state != post.state || pre.phys_state != post.phys_state {
                return Err(format!(
                    "non-owned port {} IB {ib_port} changed: ({}, {}) -> ({}, {})",
                    before.ib_name, pre.state, pre.phys_state, post.state, post.phys_state
                )
                .into());
            }
        }
        Ok(())
    }
}

fn read_trimmed(path: &Path) -> Option<String> {
    fs::read_to_string(path).ok().map(|s| s.trim().to_owned())
}

fn read_uverbs_for_ib(ib_name: &str, ib_dir: &Path, pci_bdf: Option<&str>) -> Option<PathBuf> {
    // 1. Standard sysfs symlink under device/infiniband_verbs/uverbs*
    if let Ok(rd) = fs::read_dir(ib_dir.join("device/infiniband_verbs")) {
        for u in rd.flatten() {
            let uname = u.file_name().to_string_lossy().into_owned();
            if uname.starts_with("uverbs") {
                return Some(PathBuf::from(format!("/dev/infiniband/{uname}")));
            }
        }
    }
    // 2. Scan /sys/class/infiniband_verbs/uverbs*/ibdev
    if let Ok(rd) = fs::read_dir("/sys/class/infiniband_verbs") {
        for u in rd.flatten() {
            let uname = u.file_name().to_string_lossy().into_owned();
            if uname.starts_with("uverbs")
                && read_trimmed(&u.path().join("ibdev")).as_deref() == Some(ib_name)
            {
                return Some(PathBuf::from(format!("/dev/infiniband/{uname}")));
            }
        }
    }
    // 3. Minimal container /sys/dev/char/231:*/ibdev or device BDF (major 231, minor 192+k -> uverbsK)
    if let Ok(rd) = fs::read_dir("/sys/dev/char") {
        for e in rd.flatten() {
            let cname = e.file_name().to_string_lossy().into_owned();
            let Some(minor_str) = cname.strip_prefix("231:") else {
                continue;
            };
            let Ok(minor) = minor_str.parse::<u32>() else {
                continue;
            };
            if minor < 192 {
                continue;
            }
            let by_ibdev = read_trimmed(&e.path().join("ibdev")).as_deref() == Some(ib_name);
            let by_bdf = pci_bdf.is_some()
                && read_pci_bdf(&e.path().join("device"), None).as_deref() == pci_bdf;
            if by_ibdev || by_bdf {
                return Some(PathBuf::from(format!("/dev/infiniband/uverbs{}", minor - 192)));
            }
        }
    }
    None
}

fn read_dev_major_minor(dir: &Path) -> Option<String> {
    read_trimmed(&dir.join("dev"))
}

fn read_accel_attr(accel_entry: &Path, attr: &str) -> Option<String> {
    if let Some(v) = read_trimmed(&accel_entry.join("device").join(attr)) {
        return Some(v);
    }
    if let Some(dev_mm) = read_dev_major_minor(accel_entry) {
        if let Some(v) = read_trimmed(&PathBuf::from(format!("/sys/dev/char/{dev_mm}/device/{attr}"))) {
            return Some(v);
        }
    }
    None
}

fn read_pci_bdf(dev_dir: &Path, dev_mm: Option<&str>) -> Option<String> {
    if let Some(v) = read_trimmed(&dev_dir.join("pci_addr")) {
        return Some(v);
    }
    if let Some(mm) = dev_mm {
        if let Some(v) = read_trimmed(&PathBuf::from(format!("/sys/dev/char/{mm}/device/pci_addr"))) {
            return Some(v);
        }
    }
    fs::canonicalize(dev_dir)
        .ok()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
}

/// Discover visible Gaudi 2 cards via sysfs (`/sys/class/accel` + `/sys/class/infiniband`),
/// keyed by `module_id`. Works both on full host `/sys` and minimal container `/sys`
/// bind-mounts. Does not open any device node.
pub fn discover_cards_sysfs() -> Result<BTreeMap<u8, CardSysfs>> {
    let mut ib_by_pci: BTreeMap<String, (String, Option<PathBuf>)> = BTreeMap::new();
    let mut ib_by_index: BTreeMap<u32, (String, Option<PathBuf>)> = BTreeMap::new();
    let ib_root = Path::new("/sys/class/infiniband");
    if ib_root.is_dir() {
        for entry in fs::read_dir(ib_root)? {
            let entry = entry?;
            let ib_name = entry.file_name().to_string_lossy().into_owned();
            let Some(idx_str) = ib_name.strip_prefix("hbl_") else {
                continue;
            };
            let pci_bdf = read_pci_bdf(&entry.path().join("device"), None);
            let uverbs_path = read_uverbs_for_ib(&ib_name, &entry.path(), pci_bdf.as_deref());
            if let Ok(ib_idx) = idx_str.parse::<u32>() {
                ib_by_index.insert(ib_idx, (ib_name.clone(), uverbs_path.clone()));
            }
            if let Some(bdf) = pci_bdf {
                ib_by_pci.insert(bdf, (ib_name, uverbs_path));
            }
        }
    }

    let mut out = BTreeMap::new();
    for entry in fs::read_dir("/sys/class/accel")? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(idx_str) = name.strip_prefix("accel") else {
            continue;
        };
        let Ok(accel_index) = idx_str.parse::<u32>() else {
            continue;
        };
        let Some(mod_str) = read_accel_attr(&entry.path(), "module_id") else {
            continue;
        };
        let module_id: u8 = mod_str.parse()?;
        let dev_mm = read_dev_major_minor(&entry.path());
        let pci_bdf = read_pci_bdf(&entry.path().join("device"), dev_mm.as_deref())
            .unwrap_or_else(|| format!("accel{accel_index}"));
        let (ib_name, uverbs_path) = ib_by_pci
            .get(&pci_bdf)
            .cloned()
            .or_else(|| ib_by_index.get(&accel_index).cloned())
            .map(|(ib, uv)| (ib, uv.unwrap_or_default()))
            .unwrap_or_else(|| (String::new(), PathBuf::new()));
        let ports_mask_str = (!ib_name.is_empty())
            .then(|| {
                read_trimmed(&PathBuf::from(format!(
                    "/sys/class/infiniband/{ib_name}/ports_mask"
                )))
            })
            .flatten()
            .or_else(|| read_accel_attr(&entry.path(), "nic_ports_mask"))
            .unwrap_or_else(|| "0xffffff".to_owned());
        let device_hw_ports_mask = if let Some(hex) = ports_mask_str.strip_prefix("0x") {
            u32::from_str_radix(hex, 16).unwrap_or(0x00ff_ffff)
        } else {
            ports_mask_str.parse::<u32>().unwrap_or(0x00ff_ffff)
        };
        out.insert(
            module_id,
            CardSysfs {
                accel_index,
                module_id,
                pci_bdf,
                ib_name,
                uverbs_path,
                device_hw_ports_mask,
            },
        );
    }
    Ok(out)
}

/// Sysfs card operational status & hard-reset counter snapshot for one accelerator.
///
/// Provenance (Tier B, Habana Labs driver 1.24.2 `sysfs.c:429-456`, `device.c:521-543,2480-2525`):
/// - `/sys/class/accel/accel{N}/device/status`: `"Operational"`, `"In reset"`,
///   `"In reset after device release"`, `"Needs reset"`, `"Malfunction"`, etc.
/// - `/sys/class/accel/accel{N}/device/hard_reset_cnt`: incremented at `device.c:2508`
///   AFTER `in_reset = 0` at `device.c:2493`. A hard reset triggered by an `SM2_AXI_ERROR_RESPONSE`
///   takes ~41 s on HL-225, so reading `hard_reset_cnt` immediately on close still sees 0!
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CardHealthSnapshot {
    pub accel_index: u32,
    pub module_id: u8,
    pub status: String,
    pub hard_reset_cnt: u64,
}

impl CardHealthSnapshot {
    /// Read current sysfs `status` and `hard_reset_cnt` for `accel{accel_index}`
    /// without opening any device node.
    pub fn read(accel_index: u32, module_id: u8) -> Result<Self> {
        let entry = PathBuf::from(format!("/sys/class/accel/accel{accel_index}"));
        let status = read_accel_attr(&entry, "status").ok_or_else(|| {
            format!("unable to read /sys/class/accel/accel{accel_index}/device/status")
        })?;
        let cnt_str = read_accel_attr(&entry, "hard_reset_cnt").ok_or_else(|| {
            format!("unable to read /sys/class/accel/accel{accel_index}/device/hard_reset_cnt")
        })?;
        let hard_reset_cnt: u64 = cnt_str.parse().map_err(|e| {
            format!("invalid hard_reset_cnt '{cnt_str}' on accel{accel_index}: {e}")
        })?;
        Ok(Self {
            accel_index,
            module_id,
            status,
            hard_reset_cnt,
        })
    }

    pub fn is_operational(&self) -> bool {
        self.status == "Operational"
    }

    pub fn is_resetting(&self) -> bool {
        matches!(
            self.status.as_str(),
            "In reset" | "In reset after device release" | "Needs reset"
        )
    }
}

/// Refuse to start a live test if any target card is not currently `"Operational"`.
pub fn verify_pre_open_operational(snaps: &[CardHealthSnapshot]) -> Result<()> {
    for s in snaps {
        if !s.is_operational() {
            return Err(format!(
                "refusing to open accel{} (mod {}): pre-open status='{}' (expected 'Operational', hard_reset_cnt={})",
                s.accel_index, s.module_id, s.status, s.hard_reset_cnt
            )
            .into());
        }
    }
    Ok(())
}

/// Post-close card health comparison result for one accelerator.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CardHealthCheck {
    pub accel_index: u32,
    pub module_id: u8,
    pub pre_status: String,
    pub post_status: String,
    pub pre_hard_reset_cnt: u64,
    pub post_hard_reset_cnt: u64,
    pub saw_reset_state: bool,
    pub waited: Duration,
}

impl CardHealthCheck {
    pub fn is_clean(&self) -> bool {
        self.post_status == "Operational" && self.post_hard_reset_cnt == self.pre_hard_reset_cnt
    }

    pub fn format_line(&self) -> String {
        format!(
            "RESET_CHECK accel={} mod={} status={}->{} hard_reset_cnt={}->{} saw_reset={} waited_s={:.2} ok={}",
            self.accel_index,
            self.module_id,
            self.pre_status,
            self.post_status,
            self.pre_hard_reset_cnt,
            self.post_hard_reset_cnt,
            self.saw_reset_state,
            self.waited.as_secs_f64(),
            self.is_clean()
        )
    }
}

/// Core testable post-close health check waiting for any compute/hard reset to complete
/// and crossing driver 1.24.2's `device.c:2493 -> 2508` (`in_reset = 0` before `hard_reset_cnt++`)
/// window before comparing `hard_reset_cnt`.
#[allow(clippy::too_many_arguments)]
pub fn wait_and_verify_post_close_health_with<F, S>(
    pre: &[CardHealthSnapshot],
    max_wait: Duration,
    initial_settle: Duration,
    post_op_settle: Duration,
    poll_interval: Duration,
    mut read_fn: F,
    mut sleep_fn: S,
) -> std::result::Result<Vec<CardHealthCheck>, (Vec<CardHealthCheck>, String)>
where
    F: FnMut(u32, u8) -> Result<CardHealthSnapshot>,
    S: FnMut(Duration),
{
    let t0 = Instant::now();
    let mut sim_waited = Duration::ZERO;
    if !initial_settle.is_zero() {
        sleep_fn(initial_settle);
        sim_waited += initial_settle;
    }

    let mut results = Vec::with_capacity(pre.len());
    let mut failures = Vec::new();

    for snap in pre {
        let card_start = Instant::now();
        let mut saw_reset_state = false;
        let mut settled_post: Option<CardHealthSnapshot> = None;
        let mut read_err: Option<String> = None;
        let mut polls = 0u32;

        loop {
            let cur = match read_fn(snap.accel_index, snap.module_id) {
                Ok(v) => v,
                Err(e) => {
                    read_err = Some(e.to_string());
                    break;
                }
            };
            if cur.is_resetting() {
                saw_reset_state = true;
            } else if cur.is_operational() {
                // Wait past driver 1.24.2 `device.c:2493 -> 2508` (`in_reset=0` before `hard_reset_cnt++`)
                // and re-read so a just-finished hard reset's counter increment cannot be missed.
                if !post_op_settle.is_zero() {
                    sleep_fn(post_op_settle);
                    sim_waited += post_op_settle;
                }
                let confirm = match read_fn(snap.accel_index, snap.module_id) {
                    Ok(v) => v,
                    Err(e) => {
                        read_err = Some(e.to_string());
                        break;
                    }
                };
                if confirm.is_resetting() {
                    saw_reset_state = true;
                } else {
                    settled_post = Some(confirm);
                    break;
                }
            } else {
                // Non-resetting fault state (e.g. "Malfunction") — report immediately.
                settled_post = Some(cur);
                break;
            }

            if t0.elapsed() >= max_wait || sim_waited >= max_wait || polls >= 2000 {
                settled_post = Some(cur);
                break;
            }
            polls += 1;
            if !poll_interval.is_zero() {
                sleep_fn(poll_interval);
                sim_waited += poll_interval;
            }
        }

        let waited = card_start.elapsed().max(sim_waited);
        if let Some(err) = read_err {
            failures.push(format!(
                "accel{} (mod {}): post-close sysfs read failed: {err}",
                snap.accel_index, snap.module_id
            ));
            results.push(CardHealthCheck {
                accel_index: snap.accel_index,
                module_id: snap.module_id,
                pre_status: snap.status.clone(),
                post_status: "READ_ERROR".to_owned(),
                pre_hard_reset_cnt: snap.hard_reset_cnt,
                post_hard_reset_cnt: snap.hard_reset_cnt,
                saw_reset_state,
                waited,
            });
            continue;
        }
        let post = settled_post.expect("loop sets settled_post or read_err");
        let check = CardHealthCheck {
            accel_index: snap.accel_index,
            module_id: snap.module_id,
            pre_status: snap.status.clone(),
            post_status: post.status.clone(),
            pre_hard_reset_cnt: snap.hard_reset_cnt,
            post_hard_reset_cnt: post.hard_reset_cnt,
            saw_reset_state,
            waited,
        };
        if !check.is_clean() {
            failures.push(format!(
                "accel{} (mod {}): CARD RESET/UNHEALTHY after close (status='{}'->'{}', hard_reset_cnt={}->{})",
                check.accel_index,
                check.module_id,
                check.pre_status,
                check.post_status,
                check.pre_hard_reset_cnt,
                check.post_hard_reset_cnt
            ));
        }
        results.push(check);
    }

    if failures.is_empty() {
        Ok(results)
    } else {
        Err((results, failures.join("; ")))
    }
}

/// Live post-close verification against `/sys/class/accel/accel{N}/device/{status,hard_reset_cnt}`.
/// Waits up to 90 s (covering the ~41 s HL-225 hard reset with >2x margin) for any
/// reset to finish, settles past `device.c:2493 -> 2508`, and fails if `hard_reset_cnt`
/// changed or `status != "Operational"`.
pub fn verify_post_close_health(
    pre: &[CardHealthSnapshot],
) -> std::result::Result<Vec<CardHealthCheck>, (Vec<CardHealthCheck>, String)> {
    wait_and_verify_post_close_health_with(
        pre,
        Duration::from_secs(90),
        Duration::from_millis(500),
        Duration::from_millis(500),
        Duration::from_millis(250),
        CardHealthSnapshot::read,
        std::thread::sleep,
    )
}

/// Format the exact standalone runner-script follow-up check that verifies `status`
/// and `hard_reset_cnt` after the process exits (covers hard resets that take ~41 s).
pub fn format_runner_reset_check(pre: &[CardHealthSnapshot]) -> String {
    let pairs: Vec<String> = pre
        .iter()
        .map(|s| format!("{}:{}", s.accel_index, s.hard_reset_cnt))
        .collect();
    format!(
        "RUNNER_RESET_CHECK: for pair in {}; do idx=${{pair%%:*}}; pre=${{pair##*:}}; p=/sys/class/accel/accel${{idx}}/device; for _ in $(seq 1 180); do st=$(cat \"$p/status\"); case \"$st\" in 'In reset'*|'Needs reset') sleep 0.5;; *) break;; esac; done; sleep 1; st=$(cat \"$p/status\"); post=$(cat \"$p/hard_reset_cnt\"); echo \"accel${{idx}} status=$st hard_reset_cnt=${{pre}}->${{post}}\"; [ \"$st\" = Operational ] && [ \"$post\" = \"$pre\" ] || exit 1; done",
        pairs.join(" ")
    )
}

// ---------- Low-level kernel syscall helpers ----------

fn format_uverbs_err(op: &str, details: &str, err: io::Error) -> Box<dyn std::error::Error> {
    let errno = err
        .raw_os_error()
        .map(|n| n.to_string())
        .unwrap_or_else(|| "none".to_owned());
    format!("uverbs {op} failed: {err} (errno={errno}) [{details}]").into()
}

fn write_cmd_raw(fd: RawFd, bytes: &[u8], op: &str, details: &str) -> Result<()> {
    // SAFETY: fd is an open `/dev/infiniband/uverbs*` descriptor and `bytes` is a valid slice.
    let rc = unsafe { write(fd, bytes.as_ptr().cast(), bytes.len()) };
    if rc < 0 {
        return Err(format_uverbs_err(op, details, crate::host::last_os_error()));
    }
    if rc as usize != bytes.len() {
        return Err(format!(
            "uverbs {op} short write: {rc} != {} [{details}]",
            bytes.len()
        )
        .into());
    }
    Ok(())
}

/// One `RDMA_VERBS_IOCTL`. The variadic call stays out of generic code.
///
/// # Safety
/// `hdr` points to a live, writable `struct ib_uverbs_ioctl_hdr` that is
/// followed by the attributes that its `num_attrs` counts.
unsafe fn verbs_ioctl(fd: RawFd, hdr: *mut c_void) -> c_int {
    // SAFETY: the caller's contract is the kernel's.
    unsafe { ioctl(fd, RDMA_VERBS_IOCTL, hdr) }
}

fn uverbs_ioctl<const N: usize>(
    fd: RawFd,
    object_id: u16,
    method_id: u16,
    attrs: &mut [IbUverbsAttr; N],
    op: &str,
    details: &str,
) -> Result<()> {
    let mut hdr = IbUverbsIoctlHdr {
        length: size_of::<IbUverbsIoctlHdr<N>>() as u16,
        object_id,
        method_id,
        num_attrs: N as u16,
        reserved1: 0,
        driver_id: RDMA_DRIVER_HBL,
        reserved2: 0,
        attrs: *attrs,
    };
    // SAFETY: `hdr` matches `struct ib_uverbs_ioctl_hdr` followed by `N` `ib_uverbs_attr`.
    let rc = unsafe { verbs_ioctl(fd, (&raw mut hdr).cast::<c_void>()) };
    if rc != 0 {
        return Err(format_uverbs_err(op, details, crate::host::last_os_error()));
    }
    *attrs = hdr.attrs;
    Ok(())
}

/// Owned `mmap(2)` region on a `/dev/infiniband/uverbs*` descriptor (UMR DB FIFO or SWQ/RWQ).
pub struct UverbsMmap {
    base: NonNull<u8>,
    len: usize,
}

impl UverbsMmap {
    fn map(fd: RawFd, offset: u64, len: usize, op: &str) -> Result<Self> {
        if len == 0 || !len.is_multiple_of(4096) || !offset.is_multiple_of(4096) {
            return Err(
                format!("uverbs {op} unaligned mmap offset={offset:#x} len={len}").into(),
            );
        }
        let off = i64::try_from(offset)?;
        // SAFETY: `fd` is a live uverbs context and `offset`/`len` came from kernel response.
        let addr = unsafe { mmap(ptr::null_mut(), len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, off) };
        if addr as usize == usize::MAX {
            return Err(format_uverbs_err(
                op,
                &format!("offset={offset:#x} len={len}"),
                crate::host::last_os_error(),
            ));
        }
        let Some(base) = NonNull::new(addr.cast::<u8>()) else {
            // SAFETY: valid mapping returned by mmap.
            unsafe { munmap(addr, len) };
            return Err(format!("uverbs {op} null mmap offset={offset:#x} len={len}").into());
        };
        Ok(Self { base, len })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Write aligned 32-bit words at `byte_offset` with volatile stores.
    pub fn write_u32s(&self, byte_offset: usize, words: &[u32]) -> Result<()> {
        let end = byte_offset
            .checked_add(words.len() * 4)
            .ok_or("mmap write overflow")?;
        if !byte_offset.is_multiple_of(4) || end > self.len {
            return Err("mmap write out of bounds".into());
        }
        for (i, &w) in words.iter().enumerate() {
            // SAFETY: bounds and 4-byte alignment checked above.
            unsafe {
                self.base
                    .as_ptr()
                    .add(byte_offset + i * 4)
                    .cast::<u32>()
                    .write_volatile(w);
            }
        }
        Ok(())
    }

    /// Write one 64-bit doorbell word (used for Gaudi 2 UMR DB_FIFO 8-byte DB).
    pub fn write_u64(&self, byte_offset: usize, value: u64) -> Result<()> {
        let end = byte_offset.checked_add(8).ok_or("mmap u64 overflow")?;
        if !byte_offset.is_multiple_of(8) || end > self.len {
            return Err("mmap u64 write out of bounds".into());
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        // SAFETY: aligned 64-bit MMIO store inside the mapped UMR DB page.
        unsafe {
            self.base
                .as_ptr()
                .add(byte_offset)
                .cast::<u64>()
                .write_volatile(value);
        }
        Ok(())
    }

    pub fn read_u32(&self, byte_offset: usize) -> Result<u32> {
        let end = byte_offset.checked_add(4).ok_or("mmap read overflow")?;
        if !byte_offset.is_multiple_of(4) || end > self.len {
            return Err("mmap read out of bounds".into());
        }
        // SAFETY: aligned 32-bit volatile read inside live mapping.
        Ok(unsafe { self.base.as_ptr().add(byte_offset).cast::<u32>().read_volatile() })
    }
}

impl Drop for UverbsMmap {
    fn drop(&mut self) {
        // SAFETY: sole owner of this mapping.
        let _ = unsafe { munmap(self.base.as_ptr().cast(), self.len) };
    }
}

// ---------- Safe resource handles (strict LIFO cleanup) ----------

/// Pure-Rust `/dev/infiniband/uverbs*` context bound to one `core_fd` and an exact,
/// strictly non-zero set of internal scale-up ports.
pub struct UverbsContext {
    file: File,
    async_file: File,
    pub requested_hw_mask: u32,
    pub allowed_ib_mask: u64,
    pub device_hw_mask: u32,
    pub device_ext_ib_mask: u64,
    pub cap_mask: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct PdHandle(pub u32);

#[derive(Clone, Copy, Debug)]
pub struct CqHandle {
    pub handle: u32,
    pub cqe: u32,
    pub ib_port: u8,
    pub resp: HblCreateCqResp,
}

#[derive(Clone, Copy, Debug)]
pub struct QpHandle {
    pub handle: u32,
    pub ib_port: u8,
    pub hw_port: u8,
    pub qpn: u32,
    pub wq_size: u32,
    pub swq_mem_handle: u64,
    pub swq_mem_size: u32,
    pub rwq_mem_handle: u64,
    pub rwq_mem_size: u32,
}

pub struct UsrFifoHandle {
    pub idr_handle: u32,
    pub ib_port: u8,
    pub out: HblUsrFifoCreateOut,
    pub regs_mmap: UverbsMmap,
    pub ci_mmap: Option<UverbsMmap>,
}

/// Validate `HBL_IB_METHOD_QUERY_PORT` output for Gaudi 2 (driver 1.24.2-481).
///
/// In 1.24.2-481 `gaudi2_user_get_app_params` (`gaudi2_cn.c:3585-3604`),
/// `nic_macro_idx` and `nic_phys_port_idx` are left 0 (only `gaudi3_cn.c:4416-4417`
/// populates them). We therefore require valid nonzero QP/CQ limits from the
/// kernel port table, and verify `nic_macro_idx*2 + nic_phys_port_idx == hw_port`
/// whenever the driver populates either field.
pub fn validate_hbl_query_port_gaudi2(hw_port: u8, out: &HblQueryPortOut) -> Result<()> {
    if usize::from(hw_port) >= MAX_PORTS {
        return Err(format!("invalid expected hw_port {hw_port}").into());
    }
    if out.max_num_of_qps == 0 || out.max_num_of_cqs == 0 || out.max_cq_size == 0 {
        return Err(format!(
            "HBL QUERY_PORT for HW {hw_port} returned empty limits: max_qps={} max_cqs={} max_cq_size={}",
            out.max_num_of_qps, out.max_num_of_cqs, out.max_cq_size
        )
        .into());
    }
    if out.nic_macro_idx != 0 || out.nic_phys_port_idx != 0 {
        let actual_hw = out.nic_macro_idx.saturating_mul(2).saturating_add(out.nic_phys_port_idx);
        if actual_hw != hw_port {
            return Err(format!(
                "HBL QUERY_PORT reports HW port {actual_hw} (macro={} phys={}), expected {hw_port}",
                out.nic_macro_idx, out.nic_phys_port_idx
            )
            .into());
        }
    }
    Ok(())
}

/// Confirm the card's own 1-based IB port numbering (`hbl_main.c:556`) by verifying
/// that HLS2 external HW ports (`8, 22, 23`, filtered by `device_hw_mask`) map to
/// the exact `ext_ports_mask` returned by `GET_CONTEXT` (`0x0180_0200` = IB 9, 23, 24
/// when all 24 HW ports are enabled).
pub fn verify_external_port_numbering(device_hw_mask: u32, device_ext_ib_mask: u64) -> Result<()> {
    let ext_hw = HLS2_EXTERNAL_MASK & device_hw_mask;
    let mut expected_ext_ib = 0u64;
    for hw_port in 0..MAX_PORTS as u8 {
        if ext_hw & (1u32 << hw_port) != 0 {
            let ib_port = hw_port_to_ib_port(hw_port, device_hw_mask)
                .map_err(|e| format!("external port {hw_port} numbering map failed: {e:?}"))?;
            expected_ext_ib |= 1u64 << ib_port;
        }
    }
    if device_ext_ib_mask != expected_ext_ib {
        return Err(format!(
            "card external port numbering mismatch: hw_ports_mask={device_hw_mask:#x} maps HLS2 ext HW {ext_hw:#x} to IB {expected_ext_ib:#x}, but kernel returned ext_ports_mask={device_ext_ib_mask:#x}"
        )
        .into());
    }
    Ok(())
}

/// Pure validation helper (tested offline with `requested_hw_mask == 0` too).
pub fn prepare_context_ib_mask(requested_hw_mask: u32, device_hw_ports_mask: u32) -> Result<u64> {
    if requested_hw_mask == 0 {
        return Err("refusing ports_mask == 0 (kernel interprets 0 as ALL ports)".into());
    }
    if requested_hw_mask & HLS2_EXTERNAL_MASK != 0 {
        return Err(format!(
            "refusing external port in requested_hw_mask {requested_hw_mask:#x}"
        )
        .into());
    }
    hw_mask_to_ib_mask(requested_hw_mask, device_hw_ports_mask)
        .map_err(|e| format!("invalid requested port mask {requested_hw_mask:#x}: {e:?}").into())
}

impl UverbsContext {
    /// Open `/dev/infiniband/uverbs*`, bind to `core_fd` with strict non-zero `ports_mask`,
    /// and immediately verify the kernel's opened port masks before returning.
    pub fn open(
        uverbs_path: &Path,
        core_fd: RawFd,
        requested_hw_mask: u32,
        device_hw_ports_mask: u32,
    ) -> Result<Self> {
        // Guard #1: refuse 0 or external ports BEFORE touching any file descriptor.
        let expected_ib_mask = prepare_context_ib_mask(requested_hw_mask, device_hw_ports_mask)?;
        if core_fd < 0 {
            return Err("invalid core_fd".into());
        }
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(uverbs_path)
            .map_err(|e| {
                format_uverbs_err(
                    "OPEN_UVERBS",
                    &format!("path={} req_hw={requested_hw_mask:#x}", uverbs_path.display()),
                    e,
                )
            })?;

        #[repr(C)]
        struct Req {
            hdr: IbUverbsCmdHdr,
            cmd: IbUverbsGetContext,
            hbl: HblAllocUcontextReq,
        }
        #[repr(C)]
        #[derive(Default)]
        struct Resp {
            core: IbUverbsGetContextResp,
            hbl: HblAllocUcontextResp,
        }
        let mut resp = Resp::default();
        let req = Req {
            hdr: IbUverbsCmdHdr {
                command: IB_CMD_GET_CONTEXT,
                in_words: (size_of::<Req>() / 4) as u16,
                out_words: (size_of::<Resp>() / 4) as u16,
            },
            cmd: IbUverbsGetContext {
                response: (&mut resp as *mut Resp) as u64,
            },
            hbl: HblAllocUcontextReq {
                ports_mask: expected_ib_mask,
                core_fd,
                use_dvs: 1,
                reserved: [0; 3],
            },
        };
        let bytes = unsafe {
            std::slice::from_raw_parts((&req as *const Req).cast::<u8>(), size_of::<Req>())
        };
        write_cmd_raw(
            file.as_raw_fd(),
            bytes,
            "GET_CONTEXT",
            &format!(
                "path={} core_fd={core_fd} ports_mask={expected_ib_mask:#x} use_dvs=1 in_words={} out_words={}",
                uverbs_path.display(),
                req.hdr.in_words,
                req.hdr.out_words
            ),
        )?;

        // Own async_fd immediately so any later verification error closes it cleanly.
        // SAFETY: `GET_CONTEXT` returned a fresh owned file descriptor in `resp.core.async_fd`.
        let async_file = unsafe { File::from_raw_fd(resp.core.async_fd as RawFd) };
        // Mark async_fd non-blocking for bounded event polling.
        // SAFETY: valid owned fd.
        unsafe {
            let flags = fcntl(async_file.as_raw_fd(), F_GETFL);
            if flags >= 0 {
                let _ = fcntl(async_file.as_raw_fd(), F_SETFL, flags | O_NONBLOCK);
            }
        }

        // Guard #2: read back what the kernel opened and abort immediately on ANY mismatch.
        verify_opened_ucontext_masks(
            requested_hw_mask,
            expected_ib_mask,
            resp.hbl.ports_mask,
            resp.hbl.hw_ports_mask,
            resp.hbl.ext_ports_mask,
        )
        .map_err(|e| {
            format!(
                "GET_CONTEXT mask verification failed ({e:?}): requested_hw={requested_hw_mask:#x} \
                 expected_ib={expected_ib_mask:#x} kernel_ib={:#x} kernel_hw={:#x} kernel_ext={:#x}",
                resp.hbl.ports_mask, resp.hbl.hw_ports_mask, resp.hbl.ext_ports_mask
            )
        })?;

        Ok(Self {
            file,
            async_file,
            requested_hw_mask,
            allowed_ib_mask: resp.hbl.ports_mask,
            device_hw_mask: resp.hbl.hw_ports_mask as u32,
            device_ext_ib_mask: resp.hbl.ext_ports_mask,
            cap_mask: resp.hbl.cap_mask,
        })
    }

    pub fn ib_port_for_hw(&self, hw_port: u8) -> Result<u8> {
        if self.requested_hw_mask & (1u32 << hw_port) == 0 {
            return Err(format!(
                "HW port {hw_port} is outside requested mask {:#x}",
                self.requested_hw_mask
            )
            .into());
        }
        let ib_port = hw_port_to_ib_port(hw_port, self.device_hw_mask)
            .map_err(|e| format!("hw_port {hw_port} mapping failed: {e:?}"))?;
        self.check_ib_port(ib_port)?;
        Ok(ib_port)
    }

    fn check_ib_port(&self, ib_port: u8) -> Result<()> {
        if ib_port == 0
            || usize::from(ib_port) > MAX_PORTS
            || self.allowed_ib_mask & (1u64 << ib_port) == 0
            || self.device_ext_ib_mask & (1u64 << ib_port) != 0
        {
            return Err(format!(
                "IB port {ib_port} not in allowed internal mask {:#x}",
                self.allowed_ib_mask
            )
            .into());
        }
        Ok(())
    }

    pub fn query_ib_port(&self, ib_port: u8) -> Result<IbUverbsQueryPortResp> {
        self.check_ib_port(ib_port)?;
        #[repr(C)]
        struct Req {
            hdr: IbUverbsCmdHdr,
            cmd: IbUverbsQueryPort,
        }
        let mut resp = IbUverbsQueryPortResp::default();
        let req = Req {
            hdr: IbUverbsCmdHdr {
                command: IB_CMD_QUERY_PORT,
                in_words: (size_of::<Req>() / 4) as u16,
                out_words: (size_of::<IbUverbsQueryPortResp>() / 4) as u16,
            },
            cmd: IbUverbsQueryPort {
                response: (&mut resp as *mut IbUverbsQueryPortResp) as u64,
                port_num: ib_port,
                reserved: [0; 7],
            },
        };
        let bytes = unsafe {
            std::slice::from_raw_parts((&req as *const Req).cast::<u8>(), size_of::<Req>())
        };
        write_cmd_raw(
            self.file.as_raw_fd(),
            bytes,
            "QUERY_PORT",
            &format!(
                "ib_port={ib_port} in_words={} out_words={}",
                req.hdr.in_words, req.hdr.out_words
            ),
        )?;
        Ok(resp)
    }

    /// Issue `HBL_IB_METHOD_SET_PORT_EX` for one strictly allowed internal IB port.
    pub fn set_port_ex(
        &self,
        ib_port: u8,
        max_wqs: u32,
        wq_size: u32,
        placement: WqPlacement,
        advanced: bool,
    ) -> Result<()> {
        self.check_ib_port(ib_port)?;
        if !wq_size.is_power_of_two() || !(16..=32768).contains(&wq_size) || max_wqs == 0 {
            return Err("invalid set_port_ex WQ parameters".into());
        }
        let mut input = HblSetPortExIn {
            port_num: u32::from(ib_port),
            advanced: u8::from(advanced),
            ..HblSetPortExIn::default()
        };
        input.wq_arr_attr[0] = HblWqArrayAttr {
            max_num_of_wqs: max_wqs,
            max_num_of_wqes_in_wq: wq_size,
            mem_id: placement as u8,
            swq_granularity: 0, // 32 B linear SWQ granularity
            reserved0: [0; 6],
            reserved1: [0; 2],
        };
        let mut attrs = [IbUverbsAttr {
            attr_id: HBL_ATTR_SET_PORT_EX_IN,
            len: size_of::<HblSetPortExIn>() as u16,
            flags: UVERBS_ATTR_F_MANDATORY,
            attr_data_reserved: 0,
            data: (&input as *const HblSetPortExIn) as u64,
        }];
        uverbs_ioctl(
            self.file.as_raw_fd(),
            HBL_OBJ_SET_PORT_EX,
            HBL_METHOD_SET_PORT_EX,
            &mut attrs,
            "HBL_SET_PORT_EX",
            &format!(
                "ib_port={ib_port} max_wqs={max_wqs} wq_size={wq_size} mem_id={} swq_gran=0 advanced={} len={}",
                placement as u8,
                u8::from(advanced),
                size_of::<HblSetPortExIn>()
            ),
        )
    }

    /// Issue `HBL_IB_METHOD_QUERY_PORT` to verify hardware `nic_macro_idx` / `nic_phys_port_idx`.
    pub fn query_hbl_port(&self, ib_port: u8) -> Result<HblQueryPortOut> {
        self.check_ib_port(ib_port)?;
        let mut out = HblQueryPortOut::default();
        // NOTE: `hbl_uapi_query_port_in` is 8 bytes (<= sizeof(u64)), so Linux uverbs
        // reads it INLINE from `attr.data` (`uverbs_attr_ptr_is_inline`).
        let mut attrs = [
            IbUverbsAttr {
                attr_id: HBL_ATTR_QUERY_PORT_IN,
                len: 8,
                flags: UVERBS_ATTR_F_MANDATORY,
                attr_data_reserved: 0,
                data: u64::from(ib_port),
            },
            IbUverbsAttr {
                attr_id: HBL_ATTR_QUERY_PORT_OUT,
                len: size_of::<HblQueryPortOut>() as u16,
                flags: UVERBS_ATTR_F_MANDATORY,
                attr_data_reserved: 0,
                data: (&mut out as *mut HblQueryPortOut) as u64,
            },
        ];
        uverbs_ioctl(
            self.file.as_raw_fd(),
            HBL_OBJ_QUERY_PORT,
            HBL_METHOD_QUERY_PORT,
            &mut attrs,
            "HBL_QUERY_PORT",
            &format!("ib_port={ib_port} in_len=8 out_len={}", size_of::<HblQueryPortOut>()),
        )?;
        Ok(out)
    }

    pub fn alloc_pd(&self) -> Result<PdHandle> {
        #[repr(C)]
        struct Req {
            hdr: IbUverbsCmdHdr,
            cmd: IbUverbsAllocPd,
        }
        #[repr(C)]
        #[derive(Default)]
        struct Resp {
            core: IbUverbsAllocPdResp,
            hbl: HblAllocPdResp,
        }
        let mut resp = Resp::default();
        let req = Req {
            hdr: IbUverbsCmdHdr {
                command: IB_CMD_ALLOC_PD,
                in_words: (size_of::<Req>() / 4) as u16,
                out_words: (size_of::<Resp>() / 4) as u16,
            },
            cmd: IbUverbsAllocPd {
                response: (&mut resp as *mut Resp) as u64,
            },
        };
        let bytes = unsafe {
            std::slice::from_raw_parts((&req as *const Req).cast::<u8>(), size_of::<Req>())
        };
        write_cmd_raw(
            self.file.as_raw_fd(),
            bytes,
            "ALLOC_PD",
            &format!(
                "in_words={} out_words={}",
                req.hdr.in_words, req.hdr.out_words
            ),
        )?;
        Ok(PdHandle(resp.core.pd_handle))
    }

    pub fn dealloc_pd(&self, pd: PdHandle) -> Result<()> {
        #[repr(C)]
        struct Req {
            hdr: IbUverbsCmdHdr,
            cmd: IbUverbsDeallocPd,
        }
        let req = Req {
            hdr: IbUverbsCmdHdr {
                command: IB_CMD_DEALLOC_PD,
                in_words: (size_of::<Req>() / 4) as u16,
                out_words: 0,
            },
            cmd: IbUverbsDeallocPd { pd_handle: pd.0 },
        };
        let bytes = unsafe {
            std::slice::from_raw_parts((&req as *const Req).cast::<u8>(), size_of::<Req>())
        };
        write_cmd_raw(
            self.file.as_raw_fd(),
            bytes,
            "DEALLOC_PD",
            &format!("pd_handle={} in_words={} out_words=0", pd.0, req.hdr.in_words),
        )
    }

    pub fn create_cq(&self, ib_port: u8, cqe: u32) -> Result<CqHandle> {
        self.check_ib_port(ib_port)?;
        #[repr(C)]
        struct Req {
            hdr: IbUverbsCmdHdr,
            cmd: IbUverbsCreateCq,
            hbl: HblCreateCqReq,
        }
        #[repr(C)]
        #[derive(Default)]
        struct Resp {
            core: IbUverbsCreateCqResp,
            hbl: HblCreateCqResp,
        }
        let mut resp = Resp::default();
        let req = Req {
            hdr: IbUverbsCmdHdr {
                command: IB_CMD_CREATE_CQ,
                in_words: (size_of::<Req>() / 4) as u16,
                out_words: (size_of::<Resp>() / 4) as u16,
            },
            cmd: IbUverbsCreateCq {
                response: (&mut resp as *mut Resp) as u64,
                user_handle: u64::from(ib_port),
                cqe,
                comp_vector: 0,
                comp_channel: -1,
                reserved: 0,
            },
            hbl: HblCreateCqReq {
                port_num: u32::from(ib_port),
                cq_type: HBL_CQ_TYPE_QP,
                flags: 0,
                reserved: [0; 2],
            },
        };
        let bytes = unsafe {
            std::slice::from_raw_parts((&req as *const Req).cast::<u8>(), size_of::<Req>())
        };
        write_cmd_raw(
            self.file.as_raw_fd(),
            bytes,
            "CREATE_CQ",
            &format!(
                "ib_port={ib_port} cqe={cqe} comp_vector=0 comp_channel=-1 cq_type={HBL_CQ_TYPE_QP} flags=0 in_words={} out_words={}",
                req.hdr.in_words, req.hdr.out_words
            ),
        )?;
        Ok(CqHandle {
            handle: resp.core.cq_handle,
            cqe: resp.core.cqe,
            ib_port,
            resp: resp.hbl,
        })
    }

    pub fn destroy_cq(&self, cq: CqHandle) -> Result<()> {
        #[repr(C)]
        struct Req {
            hdr: IbUverbsCmdHdr,
            cmd: IbUverbsDestroyCq,
        }
        let mut resp = IbUverbsDestroyCqResp::default();
        let req = Req {
            hdr: IbUverbsCmdHdr {
                command: IB_CMD_DESTROY_CQ,
                in_words: (size_of::<Req>() / 4) as u16,
                out_words: (size_of::<IbUverbsDestroyCqResp>() / 4) as u16,
            },
            cmd: IbUverbsDestroyCq {
                response: (&mut resp as *mut IbUverbsDestroyCqResp) as u64,
                cq_handle: cq.handle,
                reserved: 0,
            },
        };
        let bytes = unsafe {
            std::slice::from_raw_parts((&req as *const Req).cast::<u8>(), size_of::<Req>())
        };
        write_cmd_raw(
            self.file.as_raw_fd(),
            bytes,
            "DESTROY_CQ",
            &format!(
                "ib_port={} cq_handle={} cq_num={} in_words={} out_words={}",
                cq.ib_port, cq.handle, cq.resp.cq_num, req.hdr.in_words, req.hdr.out_words
            ),
        )
    }

    /// Create an RC QP in `RESET` state and immediately transition `RESET -> INIT`
    /// to obtain the hardware `qpn` (`conn_id`).
    pub fn create_and_init_qp(
        &self,
        pd: PdHandle,
        cq: CqHandle,
        hw_port: u8,
        wq_size: u32,
    ) -> Result<QpHandle> {
        let ib_port = self.ib_port_for_hw(hw_port)?;
        if cq.ib_port != ib_port {
            return Err("CQ port does not match QP port".into());
        }
        #[repr(C)]
        struct CreateReq {
            hdr: IbUverbsCmdHdr,
            cmd: IbUverbsCreateQp,
        }
        let mut cresp = IbUverbsCreateQpResp::default();
        let creq = CreateReq {
            hdr: IbUverbsCmdHdr {
                command: IB_CMD_CREATE_QP,
                in_words: (size_of::<CreateReq>() / 4) as u16,
                out_words: (size_of::<IbUverbsCreateQpResp>() / 4) as u16,
            },
            cmd: IbUverbsCreateQp {
                response: (&mut cresp as *mut IbUverbsCreateQpResp) as u64,
                user_handle: u64::from(hw_port),
                pd_handle: pd.0,
                send_cq_handle: cq.handle,
                recv_cq_handle: cq.handle,
                srq_handle: 0,
                max_send_wr: wq_size,
                max_recv_wr: wq_size,
                max_send_sge: 1,
                max_recv_sge: 1,
                max_inline_data: 0,
                sq_sig_all: 0,
                qp_type: IB_QPT_RC,
                is_srq: 0,
                reserved: 0,
            },
        };
        let cbytes = unsafe {
            std::slice::from_raw_parts(
                (&creq as *const CreateReq).cast::<u8>(),
                size_of::<CreateReq>(),
            )
        };
        write_cmd_raw(
            self.file.as_raw_fd(),
            cbytes,
            "CREATE_QP",
            &format!(
                "ib_port={ib_port} hw_port={hw_port} pd={} cq={} max_wr={wq_size} max_sge=1 qp_type={IB_QPT_RC} in_words={} out_words={}",
                pd.0, cq.handle, creq.hdr.in_words, creq.hdr.out_words
            ),
        )?;

        // Transition RESET -> INIT to allocate the real hardware QPN.
        let mut core = IbUverbsExModifyQp::default();
        core.base.qp_handle = cresp.qp_handle;
        core.base.attr_mask = IB_QP_STATE | IB_QP_PKEY_INDEX | IB_QP_PORT | IB_QP_ACCESS_FLAGS;
        core.base.qp_state = IB_QPS_INIT;
        core.base.port_num = ib_port;
        core.base.pkey_index = 0;
        core.base.qp_access_flags =
            IB_ACCESS_LOCAL_WRITE | IB_ACCESS_REMOTE_WRITE | IB_ACCESS_REMOTE_READ;

        let hbl = HblModifyQpReq {
            wq_type: HBL_WQ_WRITE,
            wq_granularity: 0,
            ..HblModifyQpReq::default()
        };
        let mresp = match self.modify_qp_ex(
            core,
            hbl,
            "EX_MODIFY_QP(RESET->INIT)",
            &format!(
                "ib_port={ib_port} hw_port={hw_port} qp_handle={} attr_mask={:#x} state=1 pkey=0 access={:#x} wq_type={HBL_WQ_WRITE} wq_gran=0",
                cresp.qp_handle, core.base.attr_mask, core.base.qp_access_flags
            ),
        ) {
            Ok(r) => r,
            Err(e) => {
                let _ = self.destroy_qp_raw(cresp.qp_handle);
                return Err(e);
            }
        };
        if mresp.qp_num == 0 || mresp.qp_num > 65535 {
            let _ = self.destroy_qp_raw(cresp.qp_handle);
            return Err(format!(
                "EX_MODIFY_QP(RESET->INIT) returned unexpected QPN {} on ib_port={ib_port} hw_port={hw_port}",
                mresp.qp_num
            )
            .into());
        }
        Ok(QpHandle {
            handle: cresp.qp_handle,
            ib_port,
            hw_port,
            qpn: mresp.qp_num,
            wq_size,
            swq_mem_handle: 0,
            swq_mem_size: 0,
            rwq_mem_handle: 0,
            rwq_mem_size: 0,
        })
    }

    /// Transition an initialized QP `INIT -> RTR` only (zero wire packets).
    pub fn transition_qp_rtr(&self, qp: &QpHandle, remote_qpn: u32, loopback: bool) -> Result<()> {
        self.check_ib_port(qp.ib_port)?;
        if remote_qpn == 0 || remote_qpn > 65535 {
            return Err(format!("invalid remote_qpn {remote_qpn}").into());
        }
        let mut rtr = IbUverbsExModifyQp::default();
        rtr.base.qp_handle = qp.handle;
        rtr.base.attr_mask = IB_QP_STATE
            | IB_QP_AV
            | IB_QP_PATH_MTU
            | IB_QP_DEST_QPN
            | IB_QP_RQ_PSN
            | IB_QP_MAX_DEST_RD_ATOMIC
            | IB_QP_MIN_RNR_TIMER;
        rtr.base.qp_state = IB_QPS_RTR;
        rtr.base.path_mtu = HBL_IB_MTU_8192;
        rtr.base.dest_qp_num = remote_qpn;
        rtr.base.rq_psn = 0;
        rtr.base.max_dest_rd_atomic = 1;
        rtr.base.min_rnr_timer = 12;
        rtr.base.dest.dgid = [0xff; 16];
        rtr.base.dest.is_global = 1;
        rtr.base.dest.hop_limit = 0xff;
        rtr.base.dest.sgid_index = 0;
        rtr.base.dest.port_num = qp.ib_port;

        let rtr_hbl = HblModifyQpReq {
            local_key: 0,
            priority: 0, // responder priority = 0 (kernel normalizes to driver priority)
            loopback: u8::from(loopback),
            congestion_en: 0, // HW bug H6-3280: MUST be 0 on internal ports
            encap_en: 0,      // HW bug H6-3399: MUST be 0 on internal ports
            encap_num: 0,
            wq_type: HBL_WQ_WRITE,
            wq_granularity: 0,
            ..HblModifyQpReq::default()
        };
        let _ = self.modify_qp_ex(
            rtr,
            rtr_hbl,
            "EX_MODIFY_QP(INIT->RTR)",
            &format!(
                "ib_port={} hw_port={} qp_handle={} qpn={} remote_qpn={remote_qpn} attr_mask={:#x} state=2 mtu={HBL_IB_MTU_8192} dest_port={} is_global=1 sgid=0 hop=0xff prio=0 loopback={} cong=0 encap=0 wq_type={HBL_WQ_WRITE}",
                qp.ib_port,
                qp.hw_port,
                qp.handle,
                qp.qpn,
                rtr.base.attr_mask,
                qp.ib_port,
                u8::from(loopback),
            ),
        )?;
        Ok(())
    }

    /// Transition an initialized QP `INIT -> RTR -> RTS` against `remote_qpn`.
    /// Enforces Gaudi 2 internal-port HW bug guards:
    /// - H6-3280: `congestion_en = 0` on internal ports
    /// - H6-3399: `encap_en = 0, encap_num = 0` on internal ports
    /// - SW-61290 (`gaudi2_cn.c:2856`): `dest_wq_size = 0` for non-RDV `HBL_WQ_WRITE`
    ///   (nonzero `dest_wq_size` triggers `wq_size * 4 > dest_wq_size` -> `-EINVAL`)
    /// - `priority = 1` (1..=3) on RTS, `path_mtu = 8192`.
    pub fn connect_qp(&self, qp: &mut QpHandle, remote_qpn: u32, loopback: bool) -> Result<()> {
        self.transition_qp_rtr(qp, remote_qpn, loopback)?;

        // RTR -> RTS
        let mut rts = IbUverbsExModifyQp::default();
        rts.base.qp_handle = qp.handle;
        rts.base.attr_mask = IB_QP_STATE
            | IB_QP_TIMEOUT
            | IB_QP_RETRY_CNT
            | IB_QP_RNR_RETRY
            | IB_QP_SQ_PSN
            | IB_QP_MAX_QP_RD_ATOMIC;
        rts.base.qp_state = IB_QPS_RTS;
        rts.base.timeout = 13; // ~32.768 ms
        rts.base.retry_cnt = 7;
        rts.base.rnr_retry = 7;
        rts.base.sq_psn = 0;
        rts.base.max_rd_atomic = 1;

        let rts_hbl = HblModifyQpReq {
            remote_key: 0,
            dest_wq_size: 0, // SW-61290: MUST be 0 for non-RDV HBL_WQ_WRITE (driver uses HW min 2)
            priority: 1, // Gaudi 2 requester priority MUST be 1..=3
            loopback: u8::from(loopback),
            congestion_en: 0, // HW bug H6-3280
            encap_en: 0,      // HW bug H6-3399
            encap_num: 0,
            wq_type: HBL_WQ_WRITE,
            wq_granularity: 0,
            ..HblModifyQpReq::default()
        };
        let mresp = self.modify_qp_ex(
            rts,
            rts_hbl,
            "EX_MODIFY_QP(RTR->RTS)",
            &format!(
                "ib_port={} hw_port={} qp_handle={} qpn={} remote_qpn={remote_qpn} attr_mask={:#x} state=3 timeout=13 retry=7 rnr=7 dest_wq_size=0 prio=1 loopback={} cong=0 encap=0 wq_type={HBL_WQ_WRITE}",
                qp.ib_port,
                qp.hw_port,
                qp.handle,
                qp.qpn,
                rts.base.attr_mask,
                u8::from(loopback),
            ),
        )?;
        qp.swq_mem_handle = mresp.swq_mem_handle;
        qp.swq_mem_size = mresp.swq_mem_size;
        qp.rwq_mem_handle = mresp.rwq_mem_handle;
        qp.rwq_mem_size = mresp.rwq_mem_size;
        Ok(())
    }

    /// Gracefully transition QP to `RESET` (invokes `hbl_cn` drain + RXE invalidation, no card reset).
    pub fn reset_qp(&self, qp: &QpHandle) -> Result<()> {
        let mut req = IbUverbsExModifyQp::default();
        req.base.qp_handle = qp.handle;
        req.base.attr_mask = IB_QP_STATE;
        req.base.qp_state = IB_QPS_RESET;
        let _ = self.modify_qp_ex(
            req,
            HblModifyQpReq::default(),
            "EX_MODIFY_QP(->RESET)",
            &format!(
                "ib_port={} hw_port={} qp_handle={} qpn={} attr_mask=0x1 state=0",
                qp.ib_port, qp.hw_port, qp.handle, qp.qpn
            ),
        )?;
        Ok(())
    }

    pub fn query_qp(&self, qp: &QpHandle) -> Result<IbUverbsQueryQpResp> {
        #[repr(C)]
        struct Req {
            hdr: IbUverbsCmdHdr,
            cmd: IbUverbsQueryQp,
        }
        let mut resp = IbUverbsQueryQpResp::default();
        let req = Req {
            hdr: IbUverbsCmdHdr {
                command: IB_CMD_QUERY_QP,
                in_words: (size_of::<Req>() / 4) as u16,
                out_words: (size_of::<IbUverbsQueryQpResp>() / 4) as u16,
            },
            cmd: IbUverbsQueryQp {
                response: (&mut resp as *mut IbUverbsQueryQpResp) as u64,
                qp_handle: qp.handle,
                attr_mask: IB_QP_STATE | IB_QP_ACCESS_FLAGS | IB_QP_DEST_QPN | IB_QP_PORT,
            },
        };
        let bytes = unsafe {
            std::slice::from_raw_parts((&req as *const Req).cast::<u8>(), size_of::<Req>())
        };
        write_cmd_raw(
            self.file.as_raw_fd(),
            bytes,
            "QUERY_QP",
            &format!(
                "ib_port={} hw_port={} qp_handle={} qpn={} attr_mask={:#x} in_words={} out_words={}",
                qp.ib_port,
                qp.hw_port,
                qp.handle,
                qp.qpn,
                req.cmd.attr_mask,
                req.hdr.in_words,
                req.hdr.out_words
            ),
        )?;
        Ok(resp)
    }

    pub fn destroy_qp(&self, qp: QpHandle) -> Result<()> {
        let _ = self.reset_qp(&qp);
        self.destroy_qp_raw(qp.handle)
    }

    fn destroy_qp_raw(&self, qp_handle: u32) -> Result<()> {
        #[repr(C)]
        struct Req {
            hdr: IbUverbsCmdHdr,
            cmd: IbUverbsDestroyQp,
        }
        let mut resp = IbUverbsDestroyQpResp::default();
        let req = Req {
            hdr: IbUverbsCmdHdr {
                command: IB_CMD_DESTROY_QP,
                in_words: (size_of::<Req>() / 4) as u16,
                out_words: (size_of::<IbUverbsDestroyQpResp>() / 4) as u16,
            },
            cmd: IbUverbsDestroyQp {
                response: (&mut resp as *mut IbUverbsDestroyQpResp) as u64,
                qp_handle,
                reserved: 0,
            },
        };
        let bytes = unsafe {
            std::slice::from_raw_parts((&req as *const Req).cast::<u8>(), size_of::<Req>())
        };
        write_cmd_raw(
            self.file.as_raw_fd(),
            bytes,
            "DESTROY_QP",
            &format!(
                "qp_handle={qp_handle} in_words={} out_words={}",
                req.hdr.in_words, req.hdr.out_words
            ),
        )
    }

    fn modify_qp_ex(
        &self,
        core: IbUverbsExModifyQp,
        hbl: HblModifyQpReq,
        op: &str,
        details: &str,
    ) -> Result<HblModifyQpResp> {
        #[repr(C)]
        struct Req {
            hdr: IbUverbsCmdHdr,
            ex: IbUverbsExCmdHdr,
            core: IbUverbsExModifyQp,
            hbl: HblModifyQpReq,
        }
        #[repr(C)]
        #[derive(Default)]
        struct Resp {
            core: IbUverbsExModifyQpResp,
            hbl: HblModifyQpResp,
        }
        // Linux v6.8 `drivers/infiniband/core/uverbs_main.c:515-535` (`verify_hdr`):
        // extended (`IB_USER_VERBS_CMD_FLAG_EXTENDED`) commands measure ALL four
        // word counts (`in_words`, `out_words`, `provider_in_words`, `provider_out_words`)
        // in 8-byte (64-bit) words, excluding `hdr` + `ex_hdr` (24 bytes).
        const CORE_IN_W8: u16 = (size_of::<IbUverbsExModifyQp>() / 8) as u16;
        const CORE_OUT_W8: u16 = (size_of::<IbUverbsExModifyQpResp>() / 8) as u16;
        const PROV_IN_W8: u16 = (size_of::<HblModifyQpReq>() / 8) as u16;
        const PROV_OUT_W8: u16 = (size_of::<HblModifyQpResp>() / 8) as u16;
        const _: () = {
            assert!(size_of::<IbUverbsExModifyQp>().is_multiple_of(8));
            assert!(size_of::<IbUverbsExModifyQpResp>().is_multiple_of(8));
            assert!(size_of::<HblModifyQpReq>().is_multiple_of(8));
            assert!(size_of::<HblModifyQpResp>().is_multiple_of(8));
            assert!(
                (CORE_IN_W8 as usize + PROV_IN_W8 as usize) * 8
                    == size_of::<Req>() - size_of::<IbUverbsCmdHdr>() - size_of::<IbUverbsExCmdHdr>()
            );
            assert!(
                (CORE_OUT_W8 as usize + PROV_OUT_W8 as usize) * 8 == size_of::<Resp>()
            );
        };

        let mut resp = Resp::default();
        let req = Req {
            hdr: IbUverbsCmdHdr {
                command: IB_CMD_EX_MODIFY_QP,
                in_words: CORE_IN_W8,
                out_words: CORE_OUT_W8,
            },
            ex: IbUverbsExCmdHdr {
                response: (&mut resp as *mut Resp) as u64,
                provider_in_words: PROV_IN_W8,
                provider_out_words: PROV_OUT_W8,
                cmd_hdr_reserved: 0,
            },
            core,
            hbl,
        };
        let bytes = unsafe {
            std::slice::from_raw_parts((&req as *const Req).cast::<u8>(), size_of::<Req>())
        };
        write_cmd_raw(
            self.file.as_raw_fd(),
            bytes,
            op,
            &format!(
                "{details} in_w8={CORE_IN_W8} prov_in_w8={PROV_IN_W8} out_w8={CORE_OUT_W8} prov_out_w8={PROV_OUT_W8} count={}",
                bytes.len()
            ),
        )?;
        Ok(resp.hbl)
    }

    /// Create and mmap one UMR `DB_FIFO` (`HBL_CNI_DB_FIFO_TYPE_DB`) for raw host
    /// SWQ/RWQ + UMR doorbell posting (zero `libibverbs`).
    pub fn create_usr_fifo(&self, ib_port: u8) -> Result<UsrFifoHandle> {
        self.check_ib_port(ib_port)?;
        let input = HblUsrFifoCreateIn {
            port_num: u32::from(ib_port),
            base_sob_addr: 0,
            num_sobs: 0,
            usr_fifo_num_hint: 0,
            mode: HBL_CNI_DB_FIFO_TYPE_DB,
            dir_dup_mask: 0,
            reserved: [0; 6],
        };
        let mut out = HblUsrFifoCreateOut::default();
        let mut attrs = [
            IbUverbsAttr {
                attr_id: HBL_ATTR_USR_FIFO_CREATE_HANDLE,
                len: 0,
                flags: UVERBS_ATTR_F_MANDATORY,
                attr_data_reserved: 0,
                data: 0,
            },
            IbUverbsAttr {
                attr_id: HBL_ATTR_USR_FIFO_CREATE_IN,
                len: size_of::<HblUsrFifoCreateIn>() as u16,
                flags: UVERBS_ATTR_F_MANDATORY,
                attr_data_reserved: 0,
                data: (&input as *const HblUsrFifoCreateIn) as u64,
            },
            IbUverbsAttr {
                attr_id: HBL_ATTR_USR_FIFO_CREATE_OUT,
                len: size_of::<HblUsrFifoCreateOut>() as u16,
                flags: UVERBS_ATTR_F_MANDATORY,
                attr_data_reserved: 0,
                data: (&mut out as *mut HblUsrFifoCreateOut) as u64,
            },
        ];
        uverbs_ioctl(
            self.file.as_raw_fd(),
            HBL_OBJ_USR_FIFO,
            HBL_METHOD_USR_FIFO_CREATE,
            &mut attrs,
            "HBL_USR_FIFO_CREATE",
            &format!(
                "ib_port={ib_port} mode={HBL_CNI_DB_FIFO_TYPE_DB} in_len={} out_len={}",
                size_of::<HblUsrFifoCreateIn>(),
                size_of::<HblUsrFifoCreateOut>()
            ),
        )?;
        let idr_handle = attrs[0].data as u32;
        if out.regs_handle == 0
            || !out.regs_offset.is_multiple_of(4)
            || (out.regs_offset as usize) + 8 > 4096
        {
            let _ = self.destroy_usr_fifo_raw(idr_handle);
            return Err(format!(
                "HBL_USR_FIFO_CREATE invalid response regs_handle={:#x} regs_offset={:#x}",
                out.regs_handle, out.regs_offset
            )
            .into());
        }
        let regs_mmap = match UverbsMmap::map(
            self.file.as_raw_fd(),
            out.regs_handle,
            4096,
            "USR_FIFO_REGS",
        ) {
            Ok(m) => m,
            Err(e) => {
                let _ = self.destroy_usr_fifo_raw(idr_handle);
                return Err(e);
            }
        };
        let ci_mmap = if out.ci_handle != 0 {
            match UverbsMmap::map(self.file.as_raw_fd(), out.ci_handle, 4096, "USR_FIFO_CI") {
                Ok(m) => Some(m),
                Err(e) => {
                    drop(regs_mmap);
                    let _ = self.destroy_usr_fifo_raw(idr_handle);
                    return Err(e);
                }
            }
        } else {
            None
        };
        Ok(UsrFifoHandle {
            idr_handle,
            ib_port,
            out,
            regs_mmap,
            ci_mmap,
        })
    }

    pub fn destroy_usr_fifo(&self, fifo: UsrFifoHandle) -> Result<()> {
        let idr = fifo.idr_handle;
        // Unmap before destroying the kernel object.
        drop(fifo);
        self.destroy_usr_fifo_raw(idr)
    }

    fn destroy_usr_fifo_raw(&self, idr_handle: u32) -> Result<()> {
        let mut attrs = [IbUverbsAttr {
            attr_id: HBL_ATTR_USR_FIFO_DESTROY_HANDLE,
            len: 0,
            flags: UVERBS_ATTR_F_MANDATORY,
            attr_data_reserved: 0,
            data: u64::from(idr_handle),
        }];
        uverbs_ioctl(
            self.file.as_raw_fd(),
            HBL_OBJ_USR_FIFO,
            HBL_METHOD_USR_FIFO_DESTROY,
            &mut attrs,
            "HBL_USR_FIFO_DESTROY",
            &format!("idr_handle={idr_handle}"),
        )
    }

    /// Mmap host-resident SWQ or RWQ buffer returned by `connect_qp` when `WqPlacement::Host`.
    pub fn mmap_wq(&self, mem_handle: u64, mem_size: u32) -> Result<UverbsMmap> {
        if mem_handle == 0 || mem_size == 0 {
            return Err("missing WQ mmap handle (port configured for Device WQ?)".into());
        }
        UverbsMmap::map(self.file.as_raw_fd(), mem_handle, mem_size as usize, "MMAP_WQ")
    }

    /// Non-blocking drain of all pending IB async events (`QP_REQ_ERR`, `QP_FATAL`, etc.).
    pub fn poll_async_events(&self) -> Vec<AsyncEvent> {
        let mut events = Vec::new();
        loop {
            let mut ev = AsyncEvent::default();
            // SAFETY: non-blocking read of 16-byte `ib_uverbs_async_event_desc`.
            let rc = unsafe {
                read(
                    self.async_file.as_raw_fd(),
                    (&mut ev as *mut AsyncEvent).cast(),
                    size_of::<AsyncEvent>(),
                )
            };
            if rc == size_of::<AsyncEvent>() as isize {
                events.push(ev);
            } else {
                break;
            }
        }
        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_and_external_ports_masks_are_always_refused_before_open() {
        // Guard #1: 0 means ALL ports in hbl_verbs.c — MUST be refused unconditionally.
        assert!(prepare_context_ib_mask(0, 0x00ff_ffff).is_err());
        assert!(prepare_context_ib_mask(1 << 8, 0x00ff_ffff).is_err());
        assert!(prepare_context_ib_mask(1 << 22, 0x00ff_ffff).is_err());
        assert!(prepare_context_ib_mask(1 << 23, 0x00ff_ffff).is_err());
        // Mutual ports 19..=21 between module 0 and module 5.
        let m0_m5_hw = (1u32 << 19) | (1u32 << 20) | (1u32 << 21);
        assert_eq!(m0_m5_hw, 0x0038_0000);
        let ib = prepare_context_ib_mask(m0_m5_hw, 0x00ff_ffff).unwrap();
        assert_eq!(ib, (1u64 << 20) | (1u64 << 21) | (1u64 << 22));
        // Disabled port refused.
        assert!(prepare_context_ib_mask(m0_m5_hw, 0x0030_0000).is_err());
    }

    #[test]
    fn ucontext_readback_rejects_extra_missing_zero_or_external_ports() {
        let req_hw = 0x0038_0000u32;
        let exp_ib = 0x0070_0000u64;
        let dev_hw = 0x00ff_ffffu64;
        let dev_ext_ib = (1u64 << 9) | (1u64 << 23) | (1u64 << 24);
        assert!(verify_opened_ucontext_masks(req_hw, exp_ib, exp_ib, dev_hw, dev_ext_ib).is_ok());
        // Kernel opened ALL ports (e.g. if 0 leaked through): MUST reject.
        assert!(
            verify_opened_ucontext_masks(req_hw, exp_ib, 0x01ff_fffe, dev_hw, dev_ext_ib).is_err()
        );
        // Kernel opened one extra port: MUST reject.
        assert!(
            verify_opened_ucontext_masks(
                req_hw,
                exp_ib,
                exp_ib | (1u64 << 19),
                dev_hw,
                dev_ext_ib
            )
            .is_err()
        );
        // Kernel opened fewer ports: MUST reject.
        assert!(
            verify_opened_ucontext_masks(
                req_hw,
                exp_ib,
                exp_ib & !(1u64 << 20),
                dev_hw,
                dev_ext_ib
            )
            .is_err()
        );
        // Zero mask anywhere: MUST reject.
        assert!(verify_opened_ucontext_masks(0, exp_ib, exp_ib, dev_hw, dev_ext_ib).is_err());
        assert!(verify_opened_ucontext_masks(req_hw, 0, 0, dev_hw, dev_ext_ib).is_err());
        // External port overlap: MUST reject.
        assert!(
            verify_opened_ucontext_masks(req_hw, exp_ib, exp_ib, dev_hw, dev_ext_ib | (1u64 << 20))
                .is_err()
        );
    }

    #[test]
    fn port_snapshot_non_interference_catches_any_unowned_port_drift() {
        let mk = |down_port: Option<u8>| {
            let mut ports = BTreeMap::new();
            for p in 1..=24u8 {
                let active = down_port != Some(p);
                ports.insert(
                    p,
                    PortLinkState {
                        ib_port: p,
                        state: if active {
                            "4: ACTIVE".to_owned()
                        } else {
                            "1: DOWN".to_owned()
                        },
                        phys_state: if active {
                            "5: LinkUp".to_owned()
                        } else {
                            "2: Polling".to_owned()
                        },
                        rate: "100 Gb/sec".to_owned(),
                    },
                );
            }
            CardPortSnapshot {
                ib_name: "hbl_test".to_owned(),
                ports,
            }
        };
        let owned = (1u64 << 20) | (1u64 << 21) | (1u64 << 22);
        let pre = mk(None);
        assert!(pre.verify_active(owned).is_ok());
        assert!(CardPortSnapshot::verify_non_interference(&pre, &mk(None), owned).is_ok());
        // Any drift on an unowned port fails immediately.
        assert!(CardPortSnapshot::verify_non_interference(&pre, &mk(Some(10)), owned).is_err());
        // An inactive owned port fails pre-traffic link proof.
        assert!(mk(Some(21)).verify_active(owned).is_err());
    }

    #[test]
    fn syndrome_and_async_event_decoders_cover_hardware_codes() {
        assert_eq!(decode_qp_syndrome(0x40), "tmr_max_retry_exceeded");
        assert_eq!(decode_qp_syndrome(0x41), "qpc_not_valid");
        assert_eq!(decode_qp_syndrome(0x91), "wqe_index_mismatch");
        assert_eq!(async_event_name(2), "QP_REQ_ERR");
        assert_eq!(async_event_name(1), "QP_FATAL");
        assert_eq!(async_event_name(10), "PORT_ERR");
    }

    #[test]
    fn gaudi2_query_port_accepts_zero_macro_phys_and_rejects_empty_or_mismatch() {
        // Exact 1.24.2-481 `gaudi2_user_get_app_params` (`gaudi2_cn.c:3585-3604`) reply:
        // nic_macro_idx and nic_phys_port_idx remain 0 on Gaudi 2.
        let g2_reply = HblQueryPortOut {
            max_num_of_qps: 16384,
            num_allocated_qps: 1,
            max_allocated_qp_num: 0,
            max_cq_size: 4096 * 16,
            max_num_of_cqs: 30,
            max_num_of_usr_fifos: 30,
            max_num_of_encaps: 4,
            nic_macro_idx: 0,
            nic_phys_port_idx: 0,
            ..HblQueryPortOut::default()
        };
        assert!(validate_hbl_query_port_gaudi2(19, &g2_reply).is_ok());
        assert!(validate_hbl_query_port_gaudi2(20, &g2_reply).is_ok());
        assert!(validate_hbl_query_port_gaudi2(21, &g2_reply).is_ok());

        // Empty limits (unpopulated or corrupt struct) MUST fail.
        assert!(validate_hbl_query_port_gaudi2(19, &HblQueryPortOut::default()).is_err());

        // When a driver DOES populate macro/phys, matching passes and mismatching fails.
        let mut with_hw = g2_reply;
        with_hw.nic_macro_idx = 9;
        with_hw.nic_phys_port_idx = 1; // 9*2 + 1 = 19
        assert!(validate_hbl_query_port_gaudi2(19, &with_hw).is_ok());
        assert!(validate_hbl_query_port_gaudi2(20, &with_hw).is_err());
    }

    #[test]
    fn external_port_numbering_confirms_ib_equals_hw_plus_one() {
        // Full 24-port Gaudi 2 HLS2: external HW 8, 22, 23 -> IB 9, 23, 24 = 0x0180_0200.
        assert!(verify_external_port_numbering(0x00ff_ffff, 0x0180_0200).is_ok());
        // Shifted / wrong numbering MUST fail.
        assert!(verify_external_port_numbering(0x00ff_ffff, 0x00c0_0100).is_err());
        assert!(verify_external_port_numbering(0x00ff_ffff, 0x0180_0400).is_err());
    }

    /// Exact Rust mirror of Linux v6.8 `drivers/infiniband/core/uverbs_main.c:511-568`
    /// (`verify_hdr`) to catch any 4-byte vs 8-byte word-count or payload-size mismatch
    /// offline before touching live silicon.
    fn kernel_verify_hdr(
        hdr: &IbUverbsCmdHdr,
        ex_hdr: Option<&IbUverbsExCmdHdr>,
        count: usize,
        is_ex: bool,
        req_size: usize,
        resp_size: usize,
    ) -> std::result::Result<(), &'static str> {
        if is_ex {
            let ex = ex_hdr.ok_or("missing ex_hdr")?;
            let payload = count
                .checked_sub(size_of::<IbUverbsCmdHdr>() + size_of::<IbUverbsExCmdHdr>())
                .ok_or("EINVAL: short ex write")?;
            if (usize::from(hdr.in_words) + usize::from(ex.provider_in_words)) * 8 != payload {
                return Err("EINVAL: (in_words + provider_in_words) * 8 != count - 24");
            }
            if usize::from(hdr.in_words) * 8 < req_size {
                return Err("ENOSPC: in_words * 8 < req_size");
            }
            if ex.cmd_hdr_reserved != 0 {
                return Err("EINVAL: cmd_hdr_reserved != 0");
            }
            if ex.response != 0 {
                if hdr.out_words == 0 && ex.provider_out_words == 0 {
                    return Err("EINVAL: response != 0 with zero out_words");
                }
                if usize::from(hdr.out_words) * 8 < resp_size {
                    return Err("ENOSPC: out_words * 8 < resp_size");
                }
            } else if hdr.out_words != 0 || ex.provider_out_words != 0 {
                return Err("EINVAL: response == 0 with non-zero out_words");
            }
            return Ok(());
        }
        if usize::from(hdr.in_words) * 4 != count {
            return Err("EINVAL: in_words * 4 != count");
        }
        if count < req_size + size_of::<IbUverbsCmdHdr>() {
            return Err("ENOSPC: count < req_size + 8");
        }
        if usize::from(hdr.out_words) * 4 < resp_size {
            return Err("ENOSPC: out_words * 4 < resp_size");
        }
        Ok(())
    }

    #[test]
    fn all_uverbs_write_headers_pass_linux_6_8_verify_hdr() {
        // Non-extended commands (4-byte words; in_words includes 8-byte IbUverbsCmdHdr).
        let legacy: &[(&str, u32, usize, usize, usize, usize)] = &[
            (
                "GET_CONTEXT",
                IB_CMD_GET_CONTEXT,
                8 + size_of::<IbUverbsGetContext>() + size_of::<HblAllocUcontextReq>(),
                size_of::<IbUverbsGetContextResp>() + size_of::<HblAllocUcontextResp>(),
                size_of::<IbUverbsGetContext>(),
                size_of::<IbUverbsGetContextResp>(),
            ),
            (
                "QUERY_PORT",
                IB_CMD_QUERY_PORT,
                8 + size_of::<IbUverbsQueryPort>(),
                size_of::<IbUverbsQueryPortResp>(),
                size_of::<IbUverbsQueryPort>(),
                size_of::<IbUverbsQueryPortResp>(),
            ),
            (
                "ALLOC_PD",
                IB_CMD_ALLOC_PD,
                8 + size_of::<IbUverbsAllocPd>(),
                size_of::<IbUverbsAllocPdResp>() + size_of::<HblAllocPdResp>(),
                size_of::<IbUverbsAllocPd>(),
                size_of::<IbUverbsAllocPdResp>(),
            ),
            (
                "DEALLOC_PD",
                IB_CMD_DEALLOC_PD,
                8 + size_of::<IbUverbsDeallocPd>(),
                0,
                size_of::<IbUverbsDeallocPd>(),
                0,
            ),
            (
                "CREATE_CQ",
                IB_CMD_CREATE_CQ,
                8 + size_of::<IbUverbsCreateCq>() + size_of::<HblCreateCqReq>(),
                size_of::<IbUverbsCreateCqResp>() + size_of::<HblCreateCqResp>(),
                size_of::<IbUverbsCreateCq>(),
                size_of::<IbUverbsCreateCqResp>(),
            ),
            (
                "DESTROY_CQ",
                IB_CMD_DESTROY_CQ,
                8 + size_of::<IbUverbsDestroyCq>(),
                size_of::<IbUverbsDestroyCqResp>(),
                size_of::<IbUverbsDestroyCq>(),
                size_of::<IbUverbsDestroyCqResp>(),
            ),
            (
                "CREATE_QP",
                IB_CMD_CREATE_QP,
                8 + size_of::<IbUverbsCreateQp>(),
                size_of::<IbUverbsCreateQpResp>(),
                size_of::<IbUverbsCreateQp>(),
                size_of::<IbUverbsCreateQpResp>(),
            ),
            (
                "QUERY_QP",
                IB_CMD_QUERY_QP,
                8 + size_of::<IbUverbsQueryQp>(),
                size_of::<IbUverbsQueryQpResp>(),
                size_of::<IbUverbsQueryQp>(),
                size_of::<IbUverbsQueryQpResp>(),
            ),
            (
                "DESTROY_QP",
                IB_CMD_DESTROY_QP,
                8 + size_of::<IbUverbsDestroyQp>(),
                size_of::<IbUverbsDestroyQpResp>(),
                size_of::<IbUverbsDestroyQp>(),
                size_of::<IbUverbsDestroyQpResp>(),
            ),
        ];
        for &(name, cmd, count, resp_bytes, req_size, resp_size) in legacy {
            assert_eq!(count % 4, 0, "{name} count not 4-byte aligned");
            assert_eq!(resp_bytes % 4, 0, "{name} resp not 4-byte aligned");
            let hdr = IbUverbsCmdHdr {
                command: cmd,
                in_words: (count / 4) as u16,
                out_words: (resp_bytes / 4) as u16,
            };
            assert!(
                kernel_verify_hdr(&hdr, None, count, false, req_size, resp_size).is_ok(),
                "{name} failed verify_hdr"
            );
        }

        // Extended command EX_MODIFY_QP (8-byte words; excludes 24-byte hdr+ex_hdr).
        let ex_count = size_of::<IbUverbsCmdHdr>()
            + size_of::<IbUverbsExCmdHdr>()
            + size_of::<IbUverbsExModifyQp>()
            + size_of::<HblModifyQpReq>();
        assert_eq!(ex_count, 184);
        let good_hdr = IbUverbsCmdHdr {
            command: IB_CMD_EX_MODIFY_QP,
            in_words: (size_of::<IbUverbsExModifyQp>() / 8) as u16,
            out_words: (size_of::<IbUverbsExModifyQpResp>() / 8) as u16,
        };
        let good_ex = IbUverbsExCmdHdr {
            response: 0x1000,
            provider_in_words: (size_of::<HblModifyQpReq>() / 8) as u16,
            provider_out_words: (size_of::<HblModifyQpResp>() / 8) as u16,
            cmd_hdr_reserved: 0,
        };
        assert_eq!((good_hdr.in_words, good_hdr.out_words), (15, 1));
        assert_eq!((good_ex.provider_in_words, good_ex.provider_out_words), (5, 4));
        assert!(
            kernel_verify_hdr(
                &good_hdr,
                Some(&good_ex),
                ex_count,
                true,
                size_of::<IbUverbsExModifyQp>(),
                size_of::<IbUverbsExModifyQpResp>(),
            )
            .is_ok()
        );

        // Regression check: the Run A #2 bug (dividing by 4 instead of 8) MUST be caught.
        let bad_hdr = IbUverbsCmdHdr {
            command: IB_CMD_EX_MODIFY_QP,
            in_words: (size_of::<IbUverbsExModifyQp>() / 4) as u16,
            out_words: (size_of::<IbUverbsExModifyQpResp>() / 4) as u16,
        };
        let bad_ex = IbUverbsExCmdHdr {
            response: 0x1000,
            provider_in_words: (size_of::<HblModifyQpReq>() / 4) as u16,
            provider_out_words: (size_of::<HblModifyQpResp>() / 4) as u16,
            cmd_hdr_reserved: 0,
        };
        assert!(
            kernel_verify_hdr(
                &bad_hdr,
                Some(&bad_ex),
                ex_count,
                true,
                size_of::<IbUverbsExModifyQp>(),
                size_of::<IbUverbsExModifyQpResp>(),
            )
            .is_err()
        );
    }

    #[test]
    fn post_close_health_check_catches_delayed_41s_hard_reset_and_malfunction() {
        let pre = vec![CardHealthSnapshot {
            accel_index: 7,
            module_id: 7,
            status: "Operational".to_owned(),
            hard_reset_cnt: 0,
        }];
        verify_pre_open_operational(&pre).unwrap();

        // Pre-open refuses non-Operational card.
        assert!(verify_pre_open_operational(&[CardHealthSnapshot {
            accel_index: 7,
            module_id: 7,
            status: "In reset".to_owned(),
            hard_reset_cnt: 0,
        }])
        .is_err());

        // Case 1: Clean close (brief compute reset after device release, hard_reset_cnt unchanged).
        let mut seq1 = vec![
            ("In reset after device release", 0u64),
            ("Operational", 0u64),
            ("Operational", 0u64),
        ]
        .into_iter();
        let ok = wait_and_verify_post_close_health_with(
            &pre,
            Duration::from_secs(90),
            Duration::from_millis(500),
            Duration::from_millis(500),
            Duration::from_millis(250),
            |idx, m| {
                let (st, cnt) = seq1.next().unwrap_or(("Operational", 0));
                Ok(CardHealthSnapshot {
                    accel_index: idx,
                    module_id: m,
                    status: st.to_owned(),
                    hard_reset_cnt: cnt,
                })
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(ok.len(), 1);
        assert!(ok[0].is_clean());
        assert!(ok[0].saw_reset_state);

        // Case 2: Delayed ~41 s hard reset where in_reset clears BEFORE hard_reset_cnt++ (device.c:2493->2508).
        let mut seq2 = vec![
            ("In reset", 0u64),
            ("In reset", 0u64),
            ("Operational", 0u64), // device.c:2493 before line 2508!
            ("Operational", 1u64), // re-read after post_op_settle catches hard_reset_cnt++!
        ]
        .into_iter();
        let (checks2, err2) = wait_and_verify_post_close_health_with(
            &pre,
            Duration::from_secs(90),
            Duration::from_millis(500),
            Duration::from_millis(500),
            Duration::from_millis(250),
            |idx, m| {
                let (st, cnt) = seq2.next().unwrap_or(("Operational", 1));
                Ok(CardHealthSnapshot {
                    accel_index: idx,
                    module_id: m,
                    status: st.to_owned(),
                    hard_reset_cnt: cnt,
                })
            },
            |_| {},
        )
        .unwrap_err();
        assert!(!checks2[0].is_clean());
        assert_eq!(checks2[0].post_hard_reset_cnt, 1);
        assert!(err2.contains("hard_reset_cnt=0->1"), "{err2}");

        // Case 3: Card enters Malfunction.
        let (checks3, err3) = wait_and_verify_post_close_health_with(
            &pre,
            Duration::from_secs(90),
            Duration::from_millis(500),
            Duration::from_millis(500),
            Duration::from_millis(250),
            |idx, m| {
                Ok(CardHealthSnapshot {
                    accel_index: idx,
                    module_id: m,
                    status: "Malfunction".to_owned(),
                    hard_reset_cnt: 0,
                })
            },
            |_| {},
        )
        .unwrap_err();
        assert!(!checks3[0].is_clean());
        assert!(err3.contains("Malfunction"), "{err3}");

        let cmd = format_runner_reset_check(&pre);
        assert!(cmd.contains("7:0") && cmd.contains("hard_reset_cnt"));
    }
}
