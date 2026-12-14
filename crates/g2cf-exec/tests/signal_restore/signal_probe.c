// SPDX-License-Identifier: MIT OR Apache-2.0
// Portable POSIX/C11 signal inspection and safe self-delivery helper for
// offline signal-restoration regression tests. Compiled against the host C
// library headers so struct sigaction and sigset_t match the host ABI exactly.

#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <signal.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>

enum {
    PROBE_KIND_OTHER = 0,
    PROBE_KIND_DFL = 1,
    PROBE_KIND_IGN = 2,
    PROBE_KIND_APP_INT = 3,
    PROBE_KIND_APP_TERM_SIGINFO = 4,
    PROBE_KIND_APP_USR1 = 5,
    PROBE_KIND_FAKE_LOGGER = 6,
    PROBE_KIND_FAKE_SCAL = 7,
    PROBE_KIND_FAKE_THUNK = 8,
};

enum {
    PROBE_MASK_WINCH = 1u << 0,
    PROBE_MASK_USR2 = 1u << 1,
    PROBE_MASK_ALRM = 1u << 2,
    PROBE_MASK_INT = 1u << 3,
    PROBE_MASK_TERM = 1u << 4,
    PROBE_MASK_PIPE = 1u << 5,
    PROBE_MASK_USR1 = 1u << 6,
    PROBE_MASK_HUP = 1u << 7,
};

enum {
    PROBE_FLAG_RESTART = 1u << 0,
    PROBE_FLAG_SIGINFO = 1u << 1,
    PROBE_FLAG_ONSTACK = 1u << 2,
    PROBE_FLAG_NODEFER = 1u << 3,
    PROBE_FLAG_RESETHAND = 1u << 4,
    PROBE_FLAG_NOCLDSTOP = 1u << 5,
    PROBE_FLAG_NOCLDWAIT = 1u << 6,
};

typedef struct ProbeSigState {
    uint64_t handler_addr;
    uint64_t flags;
    uint64_t raw_flags;
    uint32_t handler_kind;
    uint32_t mask_bits;
    uint32_t mask_extra_count;
    uint32_t has_altstack;
    uint64_t altstack_size;
} ProbeSigState;

typedef struct ProbeDelivery {
    uint32_t sigint_count;
    uint32_t sigterm_count;
    uint32_t sigusr1_count;
    uint32_t sigint_seen_mask_bits;
    uint32_t sigterm_seen_mask_bits;
    uint32_t sigusr1_seen_mask_bits;
    int32_t sigterm_last_signo;
    int32_t sigterm_last_pid;
} ProbeDelivery;

static volatile sig_atomic_t g_sigint_count = 0;
static volatile sig_atomic_t g_sigterm_count = 0;
static volatile sig_atomic_t g_sigusr1_count = 0;
static volatile sig_atomic_t g_sigint_seen_mask = 0;
static volatile sig_atomic_t g_sigterm_seen_mask = 0;
static volatile sig_atomic_t g_sigusr1_seen_mask = 0;
static volatile sig_atomic_t g_sigterm_last_signo = 0;
static volatile sig_atomic_t g_sigterm_last_pid = 0;

static uint32_t encode_mask_bits(const sigset_t *set, uint32_t *extra_out) {
    static const struct {
        int signo;
        uint32_t bit;
    } tracked[] = {
        { SIGWINCH, PROBE_MASK_WINCH },
        { SIGUSR2, PROBE_MASK_USR2 },
        { SIGALRM, PROBE_MASK_ALRM },
        { SIGINT, PROBE_MASK_INT },
        { SIGTERM, PROBE_MASK_TERM },
        { SIGPIPE, PROBE_MASK_PIPE },
        { SIGUSR1, PROBE_MASK_USR1 },
        { SIGHUP, PROBE_MASK_HUP },
    };
    uint32_t bits = 0;
    for (size_t i = 0; i < sizeof(tracked) / sizeof(tracked[0]); ++i) {
        if (sigismember(set, tracked[i].signo) == 1) {
            bits |= tracked[i].bit;
        }
    }
    if (extra_out != NULL) {
        uint32_t extra = 0;
        for (int s = 1; s <= 31; ++s) {
            if (s == SIGKILL || s == SIGSTOP) {
                continue;
            }
            int is_tracked = 0;
            for (size_t i = 0; i < sizeof(tracked) / sizeof(tracked[0]); ++i) {
                if (tracked[i].signo == s) {
                    is_tracked = 1;
                    break;
                }
            }
            if (!is_tracked && sigismember(set, s) == 1) {
                ++extra;
            }
        }
        *extra_out = extra;
    }
    return bits;
}

static uint64_t encode_flags(int sa_flags) {
    uint64_t out = 0;
    if (sa_flags & SA_RESTART) {
        out |= PROBE_FLAG_RESTART;
    }
    if (sa_flags & SA_SIGINFO) {
        out |= PROBE_FLAG_SIGINFO;
    }
    if (sa_flags & SA_ONSTACK) {
        out |= PROBE_FLAG_ONSTACK;
    }
    if (sa_flags & SA_NODEFER) {
        out |= PROBE_FLAG_NODEFER;
    }
    if (sa_flags & SA_RESETHAND) {
        out |= PROBE_FLAG_RESETHAND;
    }
    if (sa_flags & SA_NOCLDSTOP) {
        out |= PROBE_FLAG_NOCLDSTOP;
    }
    if (sa_flags & SA_NOCLDWAIT) {
        out |= PROBE_FLAG_NOCLDWAIT;
    }
    return out;
}

static uint32_t current_blocked_bits_async_safe(void) {
    sigset_t active;
    sigemptyset(&active);
    if (sigprocmask(SIG_SETMASK, NULL, &active) != 0) {
        return 0;
    }
    return encode_mask_bits(&active, NULL);
}

static void app_int_handler(int signo) {
    (void)signo;
    g_sigint_seen_mask = (sig_atomic_t)current_blocked_bits_async_safe();
    g_sigint_count += 1;
}

static void app_term_siginfo_handler(int signo, siginfo_t *info, void *ucontext) {
    (void)ucontext;
    g_sigterm_seen_mask = (sig_atomic_t)current_blocked_bits_async_safe();
    g_sigterm_last_signo = (sig_atomic_t)(info != NULL ? info->si_signo : signo);
    g_sigterm_last_pid = (sig_atomic_t)(info != NULL ? info->si_pid : 0);
    g_sigterm_count += 1;
}

static void app_usr1_handler(int signo) {
    (void)signo;
    g_sigusr1_seen_mask = (sig_atomic_t)current_blocked_bits_async_safe();
    g_sigusr1_count += 1;
}

int probe_sigint(void) { return SIGINT; }
int probe_sigterm(void) { return SIGTERM; }
int probe_sigpipe(void) { return SIGPIPE; }
int probe_sigusr1(void) { return SIGUSR1; }
int probe_sighup(void) { return SIGHUP; }

int probe_restore_service_signals(void) {
    struct sigaction act;

    memset(&act, 0, sizeof(act));
    sigemptyset(&act.sa_mask);
    sigaddset(&act.sa_mask, SIGWINCH);
    sigaddset(&act.sa_mask, SIGUSR2);
    act.sa_flags = SA_RESTART;
    act.sa_handler = app_int_handler;
    if (sigaction(SIGINT, &act, NULL) != 0) {
        return -1;
    }

    memset(&act, 0, sizeof(act));
    sigemptyset(&act.sa_mask);
    sigaddset(&act.sa_mask, SIGWINCH);
    sigaddset(&act.sa_mask, SIGUSR2);
    act.sa_flags = SA_SIGINFO | SA_RESTART;
    act.sa_sigaction = app_term_siginfo_handler;
    if (sigaction(SIGTERM, &act, NULL) != 0) {
        return -1;
    }

    memset(&act, 0, sizeof(act));
    sigemptyset(&act.sa_mask);
    sigaddset(&act.sa_mask, SIGWINCH);
    act.sa_flags = SA_RESTART;
    act.sa_handler = SIG_IGN;
    if (sigaction(SIGPIPE, &act, NULL) != 0) {
        return -1;
    }

    return 0;
}

int probe_install_full_app_policy(void) {
    if (probe_restore_service_signals() != 0) {
        return -1;
    }

    struct sigaction act;
    memset(&act, 0, sizeof(act));
    sigemptyset(&act.sa_mask);
    sigaddset(&act.sa_mask, SIGALRM);
    act.sa_flags = SA_RESTART;
    act.sa_handler = app_usr1_handler;
    if (sigaction(SIGUSR1, &act, NULL) != 0) {
        return -1;
    }

    memset(&act, 0, sizeof(act));
    sigemptyset(&act.sa_mask);
    act.sa_flags = 0;
    act.sa_handler = SIG_IGN;
    if (sigaction(SIGHUP, &act, NULL) != 0) {
        return -1;
    }

    return 0;
}

int probe_snapshot_signal(int signo, ProbeSigState *out) {
    if (out == NULL) {
        return -1;
    }
    memset(out, 0, sizeof(*out));

    struct sigaction cur;
    memset(&cur, 0, sizeof(cur));
    if (sigaction(signo, NULL, &cur) != 0) {
        return -1;
    }

    out->raw_flags = (uint64_t)(unsigned int)cur.sa_flags;
    out->flags = encode_flags(cur.sa_flags);
    out->mask_bits = encode_mask_bits(&cur.sa_mask, &out->mask_extra_count);

    uintptr_t addr = 0;
    if (cur.sa_flags & SA_SIGINFO) {
        addr = (uintptr_t)cur.sa_sigaction;
        if (cur.sa_sigaction == app_term_siginfo_handler) {
            out->handler_kind = PROBE_KIND_APP_TERM_SIGINFO;
        }
    } else {
        addr = (uintptr_t)cur.sa_handler;
        if (cur.sa_handler == SIG_DFL) {
            out->handler_kind = PROBE_KIND_DFL;
        } else if (cur.sa_handler == SIG_IGN) {
            out->handler_kind = PROBE_KIND_IGN;
        } else if (cur.sa_handler == app_int_handler) {
            out->handler_kind = PROBE_KIND_APP_INT;
        } else if (cur.sa_handler == app_usr1_handler) {
            out->handler_kind = PROBE_KIND_APP_USR1;
        }
    }
    out->handler_addr = (uint64_t)addr;

    if (out->handler_kind == PROBE_KIND_OTHER && addr != 0) {
        Dl_info info;
        memset(&info, 0, sizeof(info));
        if (dladdr((void *)addr, &info) != 0 && info.dli_fname != NULL) {
            if (strstr(info.dli_fname, "libfake_hl_logger.so") != NULL) {
                out->handler_kind = PROBE_KIND_FAKE_LOGGER;
            } else if (strstr(info.dli_fname, "libscal.so") != NULL) {
                out->handler_kind = PROBE_KIND_FAKE_SCAL;
            } else if (strstr(info.dli_fname, "libhl-thunk.so") != NULL) {
                out->handler_kind = PROBE_KIND_FAKE_THUNK;
            }
        }
    }

    stack_t alt;
    memset(&alt, 0, sizeof(alt));
    if (sigaltstack(NULL, &alt) == 0) {
        out->altstack_size = (uint64_t)alt.ss_size;
        out->has_altstack = (alt.ss_size > 0 && !(alt.ss_flags & SS_DISABLE)) ? 1u : 0u;
    }

    return 0;
}

// Refuse to raise any signal unless the active disposition belongs to our own
// test handler or is SIG_IGN. Guarantees zero signals sent to third-party or
// simulated-vendor handlers.
int probe_raise_self_if_app_owned(int signo) {
    struct sigaction cur;
    memset(&cur, 0, sizeof(cur));
    if (sigaction(signo, NULL, &cur) != 0) {
        return -1;
    }

    int safe = 0;
    if (cur.sa_flags & SA_SIGINFO) {
        if (cur.sa_sigaction == app_term_siginfo_handler) {
            safe = 1;
        }
    } else {
        if (cur.sa_handler == app_int_handler || cur.sa_handler == app_usr1_handler) {
            safe = 1;
        } else if (cur.sa_handler == SIG_IGN && (signo == SIGPIPE || signo == SIGHUP)) {
            safe = 1;
        }
    }
    if (!safe) {
        return -2;
    }
    return raise(signo) == 0 ? 0 : -3;
}

int probe_test_closed_pipe_epipe(void) {
    struct sigaction cur;
    memset(&cur, 0, sizeof(cur));
    if (sigaction(SIGPIPE, NULL, &cur) != 0) {
        return -1;
    }
    if ((cur.sa_flags & SA_SIGINFO) || cur.sa_handler != SIG_IGN) {
        return -2;
    }

    int fds[2] = { -1, -1 };
    if (pipe(fds) != 0) {
        return -3;
    }
    (void)close(fds[0]);
    const char byte = 'x';
    errno = 0;
    ssize_t n = write(fds[1], &byte, 1);
    int saved = errno;
    (void)close(fds[1]);
    return (n == -1 && saved == EPIPE) ? 1 : -4;
}

void probe_get_delivery(ProbeDelivery *out) {
    if (out == NULL) {
        return;
    }
    out->sigint_count = (uint32_t)g_sigint_count;
    out->sigterm_count = (uint32_t)g_sigterm_count;
    out->sigusr1_count = (uint32_t)g_sigusr1_count;
    out->sigint_seen_mask_bits = (uint32_t)g_sigint_seen_mask;
    out->sigterm_seen_mask_bits = (uint32_t)g_sigterm_seen_mask;
    out->sigusr1_seen_mask_bits = (uint32_t)g_sigusr1_seen_mask;
    out->sigterm_last_signo = (int32_t)g_sigterm_last_signo;
    out->sigterm_last_pid = (int32_t)g_sigterm_last_pid;
}
