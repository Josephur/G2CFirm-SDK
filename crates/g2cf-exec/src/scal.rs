// SPDX-License-Identifier: MIT OR Apache-2.0
//! Linux LP64 SCAL and hl-thunk bindings for the Gaudi 2 runtime (1.24.2).
//!
//! ABI sources: HabanaAI/HCL 11f9114, `dependencies/scal/scal.h` and
//! `dependencies/qman_fw/engines-arc/include/gaudi2_arc_host_packets.h`,
//! plus HabanaAI/hl-thunk-open `include/uapi/hlthunk.h`.
//!
//! Loading the vendor libraries can replace application signal handlers.
//! See [`install_signal_restore_hook`] before the first loader call.
//!
//! # Safety
//!
//! All function pointers are unsafe. Keep their owning [`Api`] alive until
//! every call finishes, all buffers have been released, the SCAL instance
//! has been destroyed and the device fd closed. Each handle must have the
//! correct kind and belong to the same live instance. Pass valid C strings
//! and writable output objects of the declared type. Check return codes
//! before using outputs, including pointers borrowed from the driver.
//! Never unmap, free or reuse memory the device can still access.

use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::ptr::NonNull;

mod signals;
pub(crate) use signals::restore as restore_signals;
pub use signals::{install_signal_restore_hook, signal_restore_status};

/// Opaque C handles. Null is appropriate for an unfilled out-parameter.
pub type Handle = *mut c_void;

pub const HLTHUNK_DEVICE_GAUDI2: c_uint = 5;
pub const SCAL_SUCCESS: c_int = 0;
pub const SCAL_TIMED_OUT: c_int = -2;
pub const SCAL_TIMEOUT_NOT_SET: u64 = u64::MAX;
pub const SCAL_RESERVED_SRAM_SIZE_H6: u32 = 0x800;
pub const MAX_NUM_ARC_CPUS: usize = 69;
pub const MAX_SLAVES_PER_CQ: usize = 5;

/// The fourth argument of `scal_init` points to this 64-byte union. Select
/// ARC_FW_GAUDI2_SYNC_SCHEME and leave the network signal counts at zero.
/// Passing null selects the legacy sync scheme.
pub const GAUDI2_COMPUTE_CONFIG: [u32; 16] = {
    let mut params = [0; 16];
    params[0] = 1;
    params
};

// SCAL's C++ bool outputs use byte storage. Represent them as u8 so all
// bit patterns remain valid when receiving data across the FFI boundary.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct StreamInfo {
    pub name: *const c_char,
    pub scheduler_handle: Handle,
    pub index: u32,
    pub type_: u32,
    pub current_pi: u32,
    pub control_core_buffer: Handle,
    pub submission_alignment: u32,
    pub command_alignment: u32,
    pub priority: u32,
    pub is_direct_mode: u8,
    pub fence_counter_address: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CompletionGroupInfoV2 {
    pub scheduler_handle: Handle,
    pub index_in_scheduler: u32,
    pub dcore: u32,
    pub sm: u32,
    pub sm_base_addr: u64,
    pub sos_base: u32,
    pub sos_num: u32,
    pub long_so_dcore: u32,
    pub long_so_sm: u32,
    pub long_so_sm_base_addr: u64,
    pub long_so_index: u32,
    pub current_value: u64,
    pub tdr_value: u64,
    pub tdr_enabled: u8,
    pub tdr_sos: u32,
    pub tdr_sos_dcore: u32,
    pub timeout_us: u64,
    pub timeout_disabled: u8,
    pub force_order: u8,
    pub num_slave_schedulers: u32,
    pub slave_schedulers: [Handle; MAX_SLAVES_PER_CQ],
    pub index_in_slave_schedulers: [u32; MAX_SLAVES_PER_CQ],
    pub is_direct_mode: u8,
}

/// SCAL V3 omits the legacy dcore fields. Apply its in-order signal credit
/// to the scheduler's barrier target. The host still waits for one increment.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CompletionGroupInfoV3 {
    pub scheduler_handle: Handle,
    pub index_in_scheduler: u32,
    pub sm: u32,
    pub sm_base_addr: u64,
    pub sos_base: u32,
    pub sos_num: u32,
    pub long_so_sm: u32,
    pub long_so_sm_base_addr: u64,
    pub long_so_index: u32,
    pub current_value: u64,
    pub tdr_value: u64,
    pub tdr_enabled: u8,
    pub tdr_sos: u32,
    pub timeout_us: u64,
    pub timeout_disabled: u8,
    pub force_order: u8,
    pub force_order_inc_value: u32,
    pub num_slave_schedulers: u32,
    pub slave_schedulers: [Handle; MAX_SLAVES_PER_CQ],
    pub index_in_slave_schedulers: [u32; MAX_SLAVES_PER_CQ],
    pub is_direct_mode: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BufferInfo {
    pub pool: Handle,
    pub core_address: u32,
    pub host_address: *mut c_void,
    pub device_address: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CoreInfo {
    pub scal: Handle,
    pub name: *const c_char,
    pub idx: u32,
    pub dccm_message_queue_address: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PoolInfo {
    pub scal: Handle,
    pub name: *const c_char,
    pub idx: u32,
    pub device_base_address: u64,
    pub host_base_address: *mut c_void,
    pub core_base_address: u32,
    pub total_size: u64,
    pub free_size: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PoolInfoV2 {
    pub scal: Handle,
    pub name: *const c_char,
    pub idx: u32,
    pub device_base_address: u64,
    pub host_base_address: *mut c_void,
    pub core_base_address: u32,
    pub total_size: u64,
    pub free_size: u64,
    pub device_base_allocated_address: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SoPoolInfo {
    pub scal: Handle,
    pub sm_index: u32,
    pub sm_base_addr: u64,
    pub name: *const c_char,
    pub size: u32,
    pub base_idx: u32,
    pub dcore_index: u32,
}

/// The SCAL SO and monitor pool query structures have identical layouts.
pub type MonitorPoolInfo = SoPoolInfo;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ClusterInfo {
    pub name: *const c_char,
    pub engines: [Handle; MAX_NUM_ARC_CPUS],
    pub num_engines: u32,
    pub num_completions: u32,
}

impl Default for ClusterInfo {
    fn default() -> Self {
        Self {
            name: std::ptr::null(),
            engines: [std::ptr::null_mut(); MAX_NUM_ARC_CPUS],
            num_engines: 0,
            num_completions: 0,
        }
    }
}

/// Both pointers can be null. For mapped MMIO use volatile accesses only.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SmInfo {
    pub idx: u32,
    pub objs: *mut u32,
    pub glbl: *mut u32,
}

// Raw pointers do not implement Default on Rust 1.87. Use C zero
// initializers for the SCAL output records, including handle arrays.
macro_rules! default_scal_output {
    ($($record:ty),+ $(,)?) => {$(
        impl Default for $record {
            fn default() -> Self {
                // SAFETY: these repr(C) records contain only fixed-width
                // integers, thin raw pointers and arrays of those types.
                // Null pointers are placeholders until the FFI succeeds.
                const { unsafe { std::mem::zeroed() } }
            }
        }
    )+};
}

default_scal_output!(
    StreamInfo,
    CompletionGroupInfoV2,
    CompletionGroupInfoV3,
    BufferInfo,
    CoreInfo,
    PoolInfo,
    PoolInfoV2,
    SoPoolInfo,
    SmInfo,
);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Timeouts {
    pub timeout_us: u64,
    pub timeout_no_progress_us: u64,
}

#[cfg_attr(not(feature = "host-adapter"), link(name = "dl"))]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
    fn dlclose(handle: *mut c_void) -> c_int;
}

struct Library(NonNull<c_void>);

impl Library {
    fn open(name: &CStr) -> Result<Self, String> {
        const RTLD_NOW: c_int = 2; // RTLD_LOCAL is the Linux default.
        // SAFETY: name is a terminated library name. As with link-time
        // dependencies, we require a trusted system loader search path.
        let handle = unsafe { dlopen(name.as_ptr(), RTLD_NOW) };
        // Own the handle or copy dlerror before running application code.
        let loaded = NonNull::new(handle)
            .map(Self)
            .ok_or_else(|| Self::error(name));
        let restored = restore_signals();
        let library = loaded?;
        restored?;
        Ok(library)
    }

    fn symbol(&self, name: &CStr) -> Result<NonNull<c_void>, String> {
        // SAFETY: self owns a successful dlopen and name is terminated.
        // Clear stale errors first. A null symbol is never callable.
        let address = unsafe {
            dlerror();
            dlsym(self.0.as_ptr(), name.as_ptr())
        };
        NonNull::new(address).ok_or_else(|| Self::error(name))
    }

    fn error(name: &CStr) -> String {
        // SAFETY: copy the thread-local dlerror string before the next
        // dynamic loader call, accounting for an absent diagnostic.
        let detail = unsafe {
            let error = dlerror();
            if error.is_null() {
                "null address".to_owned()
            } else {
                CStr::from_ptr(error).to_string_lossy().into_owned()
            }
        };
        format!("{}: {detail}", name.to_string_lossy())
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: exactly one matching dlclose per successful dlopen.
        unsafe { dlclose(self.0.as_ptr()) };
        // Drop cannot return an error. A failed hook latches the status.
        let _ = restore_signals();
    }
}

struct Libraries {
    // Fields drop in declaration order. Release SCAL before its dependency.
    scal: Library,
    thunk: Library,
}

// Keep each symbol's C name and signature in a single declaration. The
// concrete transmute checks that each function pointer has pointer size.
macro_rules! bindings {
    ($($lib:ident { $(fn $name:ident($($arg:ty),*) $(-> $ret:ty)?;)+ })+) => {
        /// Eagerly resolved entry points. Function pointers must never be
        /// used after dropping this object. See the module safety contract.
        #[allow(non_snake_case)]
        pub struct Api {
            $($(pub $name: unsafe extern "C" fn($($arg),*) $(-> $ret)?,)+)+
            _libraries: Libraries,
        }

        impl Api {
            /// Resolve the complete API before opening a device. An absent
            /// library or symbol fails the load and releases both handles.
            /// Even a failed load can change SIGINT, SIGTERM and SIGPIPE.
            /// See [`install_signal_restore_hook`] before first use.
            pub fn load() -> Result<Self, String> {
                signals::before_load()?;
                let thunk = Library::open(c"libhl-thunk.so")?;
                let scal = Library::open(c"libscal.so")?;
                Self::resolve(Libraries { scal, thunk })
            }

            fn resolve(libs: Libraries) -> Result<Self, String> {
                Ok(Self {
                    $($($name: {
                        let name = CStr::from_bytes_with_nul(concat!(stringify!($name), "\0").as_bytes())
                            .expect("Rust identifiers contain no NUL");
                        let addr = libs.$lib.symbol(name)?;
                        // SAFETY: POSIX permits dlsym's non-null result to be
                        // called with the declared C signature for this name.
                        // Both libraries remain owned by the resulting Api.
                        unsafe {
                            std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($arg),*) $(-> $ret)?>(addr.as_ptr())
                        }
                    },)+)+
                    _libraries: libs,
                })
            }
        }
    }
}

bindings! {
    thunk {
        fn hlthunk_open(c_uint, *const c_char) -> c_int;
        fn hlthunk_open_by_module_id(u32) -> c_int;
        fn hlthunk_get_device_name_from_fd(c_int) -> c_uint;
        fn hlthunk_close(c_int) -> c_int;
        fn hlthunk_get_hw_block(c_int, u64, *mut u32, *mut u64) -> c_int;
    }
    scal {
        fn scal_init(c_int, *const c_char, *mut Handle, Handle) -> c_int;
        fn scal_destroy(Handle);
        fn scal_get_sram_size(Handle) -> u32;

        fn scal_get_pool_handle_by_name(Handle, *const c_char, *mut Handle) -> c_int;
        fn scal_pool_get_info(Handle, *mut PoolInfo) -> c_int;
        fn scal_pool_get_infoV2(Handle, *mut PoolInfoV2) -> c_int;
        fn scal_allocate_buffer(Handle, u64, *mut Handle) -> c_int;
        fn scal_allocate_aligned_buffer(Handle, u64, u64, *mut Handle) -> c_int;
        fn scal_buffer_get_info(Handle, *mut BufferInfo) -> c_int;
        fn scal_free_buffer(Handle) -> c_int;

        fn scal_get_cluster_handle_by_name(Handle, *const c_char, *mut Handle) -> c_int;
        fn scal_cluster_get_info(Handle, *mut ClusterInfo) -> c_int;
        fn scal_get_core_handle_by_id(Handle, u32, *mut Handle) -> c_int;
        fn scal_get_core_handle_by_name(Handle, *const c_char, *mut Handle) -> c_int;
        fn scal_control_core_get_info(Handle, *mut CoreInfo) -> c_int;

        fn scal_get_stream_handle_by_name(Handle, *const c_char, *mut Handle) -> c_int;
        fn scal_stream_get_commands_buffer_alignment(Handle, *mut u32) -> c_int;
        fn scal_stream_set_commands_buffer(Handle, Handle) -> c_int;
        // Query submission_alignment only after binding the commands buffer.
        fn scal_stream_get_info(Handle, *mut StreamInfo) -> c_int;
        fn scal_stream_submit(Handle, u32, u32) -> c_int;

        fn scal_get_completion_group_handle_by_name(Handle, *const c_char, *mut Handle) -> c_int;
        fn scal_completion_group_get_infoV2(Handle, *mut CompletionGroupInfoV2) -> c_int;
        fn scal_completion_group_get_infoV3(Handle, *mut CompletionGroupInfoV3) -> c_int;
        fn scal_completion_group_get_expected_ctr(Handle, *mut u64) -> c_int;
        fn scal_completion_group_set_expected_ctr(Handle, u64) -> c_int;
        fn scal_completion_group_wait(Handle, u64, u64) -> c_int;
        fn scal_get_timeouts(Handle, *mut Timeouts) -> c_int;
        fn scal_set_timeouts(Handle, *const Timeouts) -> c_int;

        fn scal_get_so_pool_handle_by_name(Handle, *const c_char, *mut Handle) -> c_int;
        fn scal_so_pool_get_info(Handle, *mut SoPoolInfo) -> c_int;
        fn scal_get_so_monitor_handle_by_name(Handle, *const c_char, *mut Handle) -> c_int;
        fn scal_monitor_pool_get_info(Handle, *mut MonitorPoolInfo) -> c_int;
        fn scal_write_mapped_reg(*mut u32, u32);
        fn scal_read_mapped_reg(*mut u32) -> u32;
        fn scal_get_sm_info(Handle, u32, *mut SmInfo) -> c_int;
    }
}

#[cfg(target_arch = "x86_64")]
impl Api {
    /// What this build of `libhl-thunk.so` says about itself: its version text,
    /// and the first function that the runtime calls and it does not export.
    /// [`Api::load`] has resolved those of the main table already.
    pub(crate) fn thunk_build(&self) -> (String, Result<(), String>) {
        let version = self.thunk_version().unwrap_or_else(|error| error);
        (version, self.check_time_sync_symbol())
    }

    // Tier B hl-thunk-open include/uapi/hlthunk.h: the text is the caller's
    // and goes back through hlthunk_free.
    fn thunk_version(&self) -> Result<String, String> {
        let version = self._libraries.thunk.symbol(c"hlthunk_get_version")?;
        let free = self._libraries.thunk.symbol(c"hlthunk_free")?;
        // SAFETY: both entries belong to the live thunk and have the C
        // signatures of its header. The text is terminated, copied once and
        // then released. Neither entry touches a device.
        unsafe {
            let version = std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> *mut c_char>(
                version.as_ptr(),
            );
            let free =
                std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void)>(free.as_ptr());
            let text = version();
            if text.is_null() {
                return Err("hlthunk_get_version returned null".into());
            }
            let copy = CStr::from_ptr(text).to_string_lossy().into_owned();
            free(text.cast());
            Ok(copy)
        }
    }
}

/// Tier B hl-thunk-open include/uapi/hlthunk.h, hlthunk_time_sync_info.
#[cfg(any(test, target_arch = "x86_64"))]
#[derive(Debug, Default)]
#[repr(C)]
pub(crate) struct TimeSync {
    pub device_time: u64,
    pub host_time: u64,
    pub tsc_time: u64,
}

#[cfg(target_arch = "x86_64")]
impl Api {
    const TIME_SYNC: &CStr = c"hlthunk_get_time_sync_info";

    pub(crate) fn check_time_sync_symbol(&self) -> Result<(), String> {
        self._libraries.thunk.symbol(Self::TIME_SYNC).map(drop)
    }

    // Resolve only on the opt-in path. Existing sessions have no new symbol
    // requirement. Read the device counter through the open owner's fd.
    pub(crate) fn time_sync(&self, fd: c_int) -> Result<TimeSync, String> {
        let address = self._libraries.thunk.symbol(Self::TIME_SYNC)?;
        let mut sample = TimeSync::default();
        // SAFETY: the pinned thunk is live throughout the call. The C entry
        // takes one fd and an output pointer to three aligned uint64_t fields.
        let rc = unsafe {
            let sample_clock = std::mem::transmute::<
                *mut c_void,
                unsafe extern "C" fn(c_int, *mut TimeSync) -> c_int,
            >(address.as_ptr());
            sample_clock(fd, &mut sample)
        };
        if rc != 0 {
            return Err(format!("hlthunk_get_time_sync_info returned {rc}"));
        }
        Ok(sample)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of, size_of_val};

    // SCAL sizes, alignments and every field offset measured with sizeof,
    // alignof and offsetof on the HCL 11f9114 C++ header on x86_64.
    macro_rules! layout {
        ($ty:ty, $size:literal, $($field:ident = $offset:literal),+ $(,)?) => {
            assert_eq!(size_of::<$ty>(), $size, stringify!($ty));
            assert_eq!(align_of::<$ty>(), 8, stringify!($ty));
            $(assert_eq!(
                offset_of!($ty, $field), $offset, concat!(stringify!($ty), ".", stringify!($field))
            );)+
        };
    }

    #[test]
    fn thunk_time_sync_abi() {
        // hl-thunk-open 2a06732 include/uapi/hlthunk.h, three uint64_t fields.
        layout!(TimeSync, 24, device_time = 0, host_time = 8, tsc_time = 16);
    }

    #[test]
    fn stream_and_completion_abi() {
        layout!(
            StreamInfo,
            64,
            name = 0,
            scheduler_handle = 8,
            index = 16,
            type_ = 20,
            current_pi = 24,
            control_core_buffer = 32,
            submission_alignment = 40,
            command_alignment = 44,
            priority = 48,
            is_direct_mode = 52,
            fence_counter_address = 56,
        );
        layout!(
            CompletionGroupInfoV2,
            176,
            scheduler_handle = 0,
            index_in_scheduler = 8,
            dcore = 12,
            sm = 16,
            sm_base_addr = 24,
            sos_base = 32,
            sos_num = 36,
            long_so_dcore = 40,
            long_so_sm = 44,
            long_so_sm_base_addr = 48,
            long_so_index = 56,
            current_value = 64,
            tdr_value = 72,
            tdr_enabled = 80,
            tdr_sos = 84,
            tdr_sos_dcore = 88,
            timeout_us = 96,
            timeout_disabled = 104,
            force_order = 105,
            num_slave_schedulers = 108,
            slave_schedulers = 112,
            index_in_slave_schedulers = 152,
            is_direct_mode = 172,
        );
        layout!(Timeouts, 16, timeout_us = 0, timeout_no_progress_us = 8);
    }

    #[test]
    fn completion_group_v3_abi() {
        layout!(
            CompletionGroupInfoV3,
            168,
            scheduler_handle = 0,
            index_in_scheduler = 8,
            sm = 12,
            sm_base_addr = 16,
            sos_base = 24,
            sos_num = 28,
            long_so_sm = 32,
            long_so_sm_base_addr = 40,
            long_so_index = 48,
            current_value = 56,
            tdr_value = 64,
            tdr_enabled = 72,
            tdr_sos = 76,
            timeout_us = 80,
            timeout_disabled = 88,
            force_order = 89,
            force_order_inc_value = 92,
            num_slave_schedulers = 96,
            slave_schedulers = 104,
            index_in_slave_schedulers = 144,
            is_direct_mode = 164,
        );
    }

    #[test]
    fn buffer_and_memory_pool_abi() {
        layout!(
            BufferInfo,
            32,
            pool = 0,
            core_address = 8,
            host_address = 16,
            device_address = 24
        );
        layout!(
            PoolInfo,
            64,
            scal = 0,
            name = 8,
            idx = 16,
            device_base_address = 24,
            host_base_address = 32,
            core_base_address = 40,
            total_size = 48,
            free_size = 56,
        );
        layout!(
            PoolInfoV2,
            72,
            scal = 0,
            name = 8,
            idx = 16,
            device_base_address = 24,
            host_base_address = 32,
            core_base_address = 40,
            total_size = 48,
            free_size = 56,
            device_base_allocated_address = 64,
        );
    }

    #[test]
    fn sync_and_engine_abi() {
        layout!(
            CoreInfo,
            32,
            scal = 0,
            name = 8,
            idx = 16,
            dccm_message_queue_address = 24
        );
        layout!(
            ClusterInfo,
            568,
            name = 0,
            engines = 8,
            num_engines = 560,
            num_completions = 564
        );
        layout!(
            SoPoolInfo,
            48,
            scal = 0,
            sm_index = 8,
            sm_base_addr = 16,
            name = 24,
            size = 32,
            base_idx = 36,
            dcore_index = 40,
        );
        layout!(
            MonitorPoolInfo,
            48,
            scal = 0,
            sm_index = 8,
            sm_base_addr = 16,
            name = 24,
            size = 32,
            base_idx = 36,
            dcore_index = 40,
        );
        layout!(SmInfo, 24, idx = 0, objs = 8, glbl = 16);
        assert_eq!(size_of_val(&GAUDI2_COMPUTE_CONFIG), 64);
        assert_eq!(GAUDI2_COMPUTE_CONFIG[0], 1);
        assert_eq!(GAUDI2_COMPUTE_CONFIG[1..], [0; 15]);
    }

    #[test]
    fn missing_library_names_the_dependency() {
        let Err(error) = Library::open(c"libg2cf_missing_test_dependency.so") else {
            panic!("unexpected test dependency");
        };
        assert!(error.contains("libg2cf_missing_test_dependency.so"));
    }

    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    #[test]
    fn missing_export_stops_api_construction() {
        // Use the host C library in place of both GPU libraries. Successful
        // dlsym works, but the incomplete export set must never produce Api.
        let scal = Library::open(c"libc.so.6").unwrap();
        let thunk = Library::open(c"libc.so.6").unwrap();
        scal.symbol(c"strlen").unwrap();
        let Err(error) = Api::resolve(Libraries { scal, thunk }) else {
            panic!("incomplete API was accepted");
        };
        assert!(error.contains("hlthunk_open"), "{error}");
    }
}
