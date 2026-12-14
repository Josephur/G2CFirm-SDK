// SPDX-License-Identifier: MIT OR Apache-2.0
// Benign offline test fixture simulating the pinned SCAL 1.24.2 logger
// dependency replacing SIGINT, SIGTERM and SIGPIPE during dlopen.

#define _GNU_SOURCE
#include <signal.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Alternate stacks are thread-local. A NODELETE object's finalizer can
// run on a different thread from the one which first loaded it.
static _Thread_local unsigned char g_fake_altstack[131072];
static _Thread_local stack_t previous_stack;
static _Thread_local int changed_stack;

static void fake_logger_handler(int signo) {
    (void)signo;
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

void g2cf_fake_logger_clobber_signals(void) {
    struct sigaction act;
    memset(&act, 0, sizeof(act));
    sigemptyset(&act.sa_mask);
    act.sa_flags = 0;
    act.sa_handler = fake_logger_handler;
    (void)sigaction(SIGINT, &act, NULL);
    (void)sigaction(SIGTERM, &act, NULL);
    (void)sigaction(SIGPIPE, &act, NULL);

    const char *alt = getenv("G2CF_TEST_LOGGER_ALTSTACK");
    if (alt != NULL && strcmp(alt, "1") == 0) {
        stack_t ss;
        memset(&ss, 0, sizeof(ss));
        ss.ss_sp = g_fake_altstack;
        ss.ss_size = sizeof(g_fake_altstack);
        ss.ss_flags = 0;
        if (!changed_stack && sigaltstack(&ss, &previous_stack) == 0) {
            changed_stack = 1;
        }
    }
}

int g2cf_fake_logger_touch(void) {
    return 1;
}

__attribute__((constructor)) static void fake_logger_ctor(void) {
    trace_event("logger:ctor");
    const char *skip = getenv("G2CF_TEST_NO_LOGGER_CTOR");
    if (skip != NULL && strcmp(skip, "1") == 0) {
        return;
    }
    g2cf_fake_logger_clobber_signals();
}

__attribute__((destructor)) static void fake_logger_dtor(void) {
    trace_event("logger:dtor");
    const char *fini = getenv("G2CF_TEST_CLOBBER_ON_FINI");
    if (fini != NULL && strcmp(fini, "1") == 0) {
        g2cf_fake_logger_clobber_signals();
    }
    // Do not leave an alternate stack pointing into an unloaded object.
    if (changed_stack && sigaltstack(&previous_stack, NULL) != 0) abort();
}
