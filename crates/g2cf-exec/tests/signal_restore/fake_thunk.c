// SPDX-License-Identifier: MIT OR Apache-2.0
// Benign CPU-only offline test fixture implementing the public hl-thunk
// symbols resolved by g2cf_exec::scal::Api.

#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    FAKE_HLTHUNK_DEVICE_GAUDI2 = 5u,
    FAKE_FD = 42,
};

struct g2cf_time_sync_info {
    uint64_t device_time;
    uint64_t host_time;
    uint64_t tsc_time;
};

static int g_fd_open = 0;
static int g_open_calls = 0;

static void fake_thunk_handler(int signo) {
    (void)signo;
}

static void clobber_from_thunk(void) {
    struct sigaction act;
    memset(&act, 0, sizeof(act));
    sigemptyset(&act.sa_mask);
    act.sa_flags = 0;
    act.sa_handler = fake_thunk_handler;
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

__attribute__((constructor)) static void fake_thunk_ctor(void) {
    trace_event("thunk:ctor");
    const char *clobber = getenv("G2CF_TEST_CLOBBER_ON_THUNK_INIT");
    if (clobber != NULL && strcmp(clobber, "1") == 0) {
        clobber_from_thunk();
    }
}

__attribute__((destructor)) static void fake_thunk_dtor(void) {
    trace_event("thunk:dtor");
    const char *fini = getenv("G2CF_TEST_CLOBBER_ON_FINI");
    if (fini != NULL && strcmp(fini, "1") == 0) {
        clobber_from_thunk();
    }
}

int hlthunk_open(unsigned int device_type, const char *busid) {
    const int entry_errno = errno;
    (void)busid;
    trace_event("thunk:open");
    const char *api_clobber = getenv("G2CF_TEST_CLOBBER_ON_THUNK_API");
    if (api_clobber != NULL && strcmp(api_clobber, "1") == 0) {
        clobber_from_thunk();
    }
    const char *fail = getenv("G2CF_FAIL_OPEN");
    if (g_open_calls++ > 0 && fail != NULL) {
        if (strcmp(fail, "enomem-once") == 0) {
            fail = NULL;
        } else if (strcmp(fail, "open-enomem-then-code") == 0) {
            fail = "open-code-errno";
        } else if (strcmp(fail, "open-enomem-then-unset") == 0) {
            fail = "open";
        }
    }
    if (fail != NULL) {
        /* Undo errno changes made by the fixture's own tracing and sigaction. */
        if (strcmp(fail, "open-code-errno") == 0) {
            errno = ENOENT;
            return -EBUSY;
        }
        const int result = strncmp(fail, "open-code", 9) == 0 ? -EBUSY : -1;
        errno = strstr(fail, "enomem") != NULL ? ENOMEM : entry_errno;
        return result;
    }
    if (device_type != FAKE_HLTHUNK_DEVICE_GAUDI2) {
        return -1;
    }
    g_fd_open = 1;
    return FAKE_FD;
}

int hlthunk_open_by_module_id(uint32_t module_id) {
    (void)module_id;
    trace_event("thunk:open_by_module_id");
    g_fd_open = 1;
    return FAKE_FD;
}

unsigned int hlthunk_get_device_name_from_fd(int fd) {
    return (g_fd_open && fd == FAKE_FD && !getenv("G2CF_BAD_MODEL")) ? FAKE_HLTHUNK_DEVICE_GAUDI2 : 0u;
}

int hlthunk_close(int fd) {
    trace_event("thunk:close");
    const char *api_clobber = getenv("G2CF_TEST_CLOBBER_ON_THUNK_API");
    if (api_clobber != NULL && strcmp(api_clobber, "1") == 0) {
        clobber_from_thunk();
    }
    if (!g_fd_open || fd != FAKE_FD) {
        return -1;
    }
    g_fd_open = 0;
    return getenv("G2CF_FAIL_CLOSE") ? -5 : 0;
}

int hlthunk_get_hw_block(
    int fd,
    uint64_t block_address,
    uint32_t *block_size,
    uint64_t *handle
) {
    (void)block_address;
    if (!g_fd_open || fd != FAKE_FD) {
        return -1;
    }
    if (block_size != NULL) {
        *block_size = 4096u;
    }
    if (handle != NULL) {
        *handle = 0x1000ull;
    }
    return 0;
}

char *hlthunk_get_version(void) {
    const char *ver = getenv("G2CF_TEST_THUNK_VERSION");
    if (ver != NULL && strcmp(ver, "null") == 0) {
        return NULL;
    }
    if (ver == NULL) {
        ver = "1.24.2-";
    }
    size_t len = strlen(ver) + 1u;
    char *copy = (char *)malloc(len);
    if (copy != NULL) {
        memcpy(copy, ver, len);
    }
    return copy;
}

void hlthunk_free(void *ptr) {
    free(ptr);
}

#ifndef G2CF_TEST_OMIT_TIME_SYNC_INFO
int hlthunk_get_time_sync_info(int fd, struct g2cf_time_sync_info *info) {
    if (!g_fd_open || fd != FAKE_FD || info == NULL) {
        return -1;
    }
    info->device_time = 1000ull;
    info->host_time = 2000ull;
    info->tsc_time = 3000ull;
    return 0;
}
#endif
