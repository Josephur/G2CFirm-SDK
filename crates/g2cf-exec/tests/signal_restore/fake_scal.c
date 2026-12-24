// SPDX-License-Identifier: MIT OR Apache-2.0
// Benign CPU-only offline test fixture implementing the public SCAL symbols
// resolved by g2cf_exec::scal::Api. Links libfake_hl_logger.so so dlopen
// reproduces the pinned SCAL 1.24.2 logger constructor signal replacement.

#define _GNU_SOURCE
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

extern int g2cf_fake_logger_touch(void);
extern void g2cf_fake_logger_clobber_signals(void);

#ifdef G2CF_TEST_LINK_SYNAPSE
extern int g2cf_fake_synapse_marker(void);
#endif

typedef void *Handle;

// As in src/scal.rs.
typedef struct BufferInfo {
    Handle pool;
    uint32_t core_address;
    void *host_address;
    uint64_t device_address;
} BufferInfo;
typedef struct ClusterInfo ClusterInfo;
typedef struct CompletionGroupInfoV2 CompletionGroupInfoV2;
typedef struct CompletionGroupInfoV3 CompletionGroupInfoV3;
typedef struct CoreInfo CoreInfo;
typedef struct PoolInfo {
    Handle scal;
    const char *name;
    uint32_t idx;
    uint64_t device_base_address;
    void *host_base_address;
    uint32_t core_base_address;
    uint64_t total_size;
    uint64_t free_size;
} PoolInfo;
typedef struct PoolInfoV2 PoolInfoV2;
typedef struct SmInfo SmInfo;
typedef struct SoPoolInfo SoPoolInfo;
typedef struct StreamInfo StreamInfo;
typedef struct Timeouts Timeouts;

static int g_scal_tag;

// One small host pool with stale contents. Unmapped by scal_destroy, so a
// later access faults.
#define POOL_PAGES 64
#define POOL_BYTES (POOL_PAGES * 4096ull)
#define POOL_DEVICE 0xfff0100000000000ull
static uint8_t *g_pool;
// Pages of the buffer that starts here, and pages in use.
static int g_length[POOL_PAGES], g_used[POOL_PAGES];

static void fake_scal_handler(int signo) {
    (void)signo;
}

static void clobber_from_scal(void) {
    struct sigaction act;
    memset(&act, 0, sizeof(act));
    sigemptyset(&act.sa_mask);
    act.sa_flags = 0;
    act.sa_handler = fake_scal_handler;
    (void)sigaction(SIGINT, &act, NULL);
    (void)sigaction(SIGTERM, &act, NULL);
    (void)sigaction(SIGPIPE, &act, NULL);
}

static void trace_event(const char *tag) {
    const char *path = getenv("G2CF_TEST_TRACE_FILE");
    if (path == NULL || path[0] == '\0') {
        return;
    }
    FILE *f = fopen(path, "a");
    if (f != NULL) {
        fprintf(f, "%s\n", tag);
        fclose(f);
    }
}

__attribute__((constructor)) static void fake_scal_ctor(void) {
    (void)g2cf_fake_logger_touch();
#ifdef G2CF_TEST_LINK_SYNAPSE
    (void)g2cf_fake_synapse_marker();
#endif
    trace_event("scal:ctor");
}

__attribute__((destructor)) static void fake_scal_dtor(void) {
    trace_event("scal:dtor");
    const char *fini = getenv("G2CF_TEST_CLOBBER_ON_FINI");
    if (fini != NULL && strcmp(fini, "1") == 0) {
        clobber_from_scal();
    }
}

int scal_init(int fd, const char *config_file_path, Handle *scal_handle, Handle fw_cfg) {
    (void)config_file_path;
    (void)fw_cfg;
    trace_event("scal:init");
    const char *api_clobber = getenv("G2CF_TEST_CLOBBER_ON_SCAL_API");
    if (api_clobber != NULL && strcmp(api_clobber, "1") == 0) {
        g2cf_fake_logger_clobber_signals();
    }
    if (getenv("G2CF_FAIL_INIT") || fd < 0 || scal_handle == NULL) {
        return -1;
    }
    *scal_handle = getenv("G2CF_NULL_HANDLE") ? NULL : &g_scal_tag;
    return 0;
}

void scal_destroy(Handle scal_handle) {
    (void)scal_handle;
    if (g_pool != NULL) {
        munmap(g_pool, POOL_BYTES);
        g_pool = NULL;
    }
    trace_event("scal:destroy");
    const char *api_clobber = getenv("G2CF_TEST_CLOBBER_ON_SCAL_API");
    if (api_clobber != NULL && strcmp(api_clobber, "1") == 0) {
        clobber_from_scal();
    }
}

// The loader resolves all symbols eagerly. Apart from the host pool, no
// workload calls are expected.
#pragma GCC diagnostic ignored "-Wunused-parameter"
uint32_t scal_get_sram_size(Handle scal_handle) { abort(); }
int scal_get_pool_handle_by_name(Handle scal_handle, const char *name, Handle *pool_handle) {
    if (strcmp(name, "host_shared") != 0) {
        abort();
    }
    if (g_pool == NULL) {
        g_pool = mmap(NULL, POOL_BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (g_pool == MAP_FAILED) {
            abort();
        }
        memset(g_pool, 0xee, POOL_BYTES);
    }
    *pool_handle = &g_pool;
    return 0;
}
int scal_pool_get_info(Handle pool_handle, PoolInfo *info) {
    memset(info, 0, sizeof(*info));
    info->scal = &g_scal_tag;
    info->device_base_address = POOL_DEVICE;
    info->host_base_address = g_pool;
    info->total_size = POOL_BYTES;
    for (int i = 0; i < POOL_PAGES; i++) {
        info->free_size += g_used[i] ? 0 : 4096;
    }
    return 0;
}
int scal_pool_get_infoV2(Handle pool_handle, PoolInfoV2 *info) { abort(); }
int scal_allocate_buffer(Handle pool_handle, uint64_t size, Handle *buffer_handle) { abort(); }
int scal_allocate_aligned_buffer(Handle pool_handle, uint64_t size, uint64_t alignment, Handle *buffer_handle) {
    const char *limit = getenv("G2CF_BUFFER_LIMIT");
    int need = (int)((size + 4095) / 4096), run = 0, live = 0;
    for (int i = 0; i < POOL_PAGES; i++) {
        live += g_length[i] != 0;
    }
    if (alignment != 4096 || (limit != NULL && live >= atoi(limit))) {
        return -1;
    }
    for (int i = 0; i < POOL_PAGES; i++) {
        run = g_used[i] ? 0 : run + 1;
        if (run == need) {
            int first = i + 1 - need;
            for (int j = first; j <= i; j++) {
                g_used[j] = 1;
            }
            g_length[first] = need;
            *buffer_handle = &g_length[first];
            return 0;
        }
    }
    return -1;
}
int scal_buffer_get_info(Handle buffer_handle, BufferInfo *info) {
    uint64_t offset = (uint64_t)((int *)buffer_handle - g_length) * 4096;
    memset(info, 0, sizeof(*info));
    info->pool = &g_pool;
    info->host_address = g_pool + offset;
    info->device_address = POOL_DEVICE + offset;
    return 0;
}
int scal_free_buffer(Handle buffer_handle) {
    int first = (int)((int *)buffer_handle - g_length);
    if (g_pool == NULL || first < 0 || first >= POOL_PAGES || g_length[first] == 0) {
        abort(); // Freed twice or after the pool.
    }
    for (int i = first; i < first + g_length[first]; i++) {
        g_used[i] = 0;
    }
    g_length[first] = 0;
    trace_event("scal:free");
    return 0;
}
int scal_get_cluster_handle_by_name(Handle scal_handle, const char *name, Handle *cluster_handle) { abort(); }
int scal_cluster_get_info(Handle cluster_handle, ClusterInfo *info) { abort(); }
int scal_get_core_handle_by_id(Handle scal_handle, uint32_t core_id, Handle *core_handle) { abort(); }
int scal_get_core_handle_by_name(Handle scal_handle, const char *name, Handle *core_handle) { abort(); }
int scal_control_core_get_info(Handle core_handle, CoreInfo *info) { abort(); }
int scal_get_stream_handle_by_name(Handle scal_handle, const char *name, Handle *stream_handle) { abort(); }
int scal_stream_get_commands_buffer_alignment(Handle stream_handle, uint32_t *alignment) { abort(); }
int scal_stream_set_commands_buffer(Handle stream_handle, Handle buffer_handle) { abort(); }
int scal_stream_get_info(Handle stream_handle, StreamInfo *info) { abort(); }
int scal_stream_submit(Handle stream_handle, uint32_t pi, uint32_t submission_alignment) { abort(); }
int scal_get_completion_group_handle_by_name(Handle scal_handle, const char *name, Handle *cg_handle) { abort(); }
int scal_completion_group_get_infoV2(Handle cg_handle, CompletionGroupInfoV2 *info) { abort(); }
int scal_completion_group_get_infoV3(Handle cg_handle, CompletionGroupInfoV3 *info) { abort(); }
int scal_completion_group_get_expected_ctr(Handle cg_handle, uint64_t *expected_ctr) { abort(); }
int scal_completion_group_set_expected_ctr(Handle cg_handle, uint64_t expected_ctr) { abort(); }
int scal_completion_group_wait(Handle cg_handle, uint64_t target, uint64_t timeout) { abort(); }
int scal_get_timeouts(Handle scal_handle, Timeouts *timeouts) { abort(); }
int scal_set_timeouts(Handle scal_handle, const Timeouts *timeouts) { abort(); }
int scal_get_so_pool_handle_by_name(Handle scal_handle, const char *name, Handle *pool_handle) { abort(); }
int scal_so_pool_get_info(Handle pool_handle, SoPoolInfo *info) { abort(); }
int scal_get_so_monitor_handle_by_name(Handle scal_handle, const char *name, Handle *pool_handle) { abort(); }
int scal_monitor_pool_get_info(Handle pool_handle, SoPoolInfo *info) { abort(); }
void scal_write_mapped_reg(uint32_t *reg, uint32_t val) { abort(); }
uint32_t scal_read_mapped_reg(uint32_t *reg) { abort(); }
#ifndef G2CF_TEST_OMIT_SM_INFO
int scal_get_sm_info(Handle scal_handle, uint32_t sm_id, SmInfo *info) { abort(); }
#endif
