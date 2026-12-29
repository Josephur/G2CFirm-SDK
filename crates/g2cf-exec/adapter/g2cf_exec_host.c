/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/*
 * Host adapter of g2cf-exec for the `host-adapter` feature.
 *
 * The crate then takes from here what its own compiler or standard library
 * cannot give it: the SFENCE instruction, a handler that the kernel may
 * enter asynchronously, and child processes. Nothing here knows a device,
 * an engine or a workload.
 *
 * Build with the system C compiler for x86-64 Linux and put the object into
 * the final link:   cc -O2 -c g2cf_exec_host.c
 */
#define _GNU_SOURCE /* pipe2, and sigaction under -std=c11 */
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <stdatomic.h>
#include <string.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <xmmintrin.h>

#if !defined(__x86_64__) || !defined(__linux__)
#error "g2cf_exec_host.c is for x86-64 Linux"
#endif

extern char **environ;

/* A lock-free flag is the only state. The handler may run on any thread. */
static atomic_int stop_requested;
_Static_assert(ATOMIC_INT_LOCK_FREE == 2, "the stop flag must be lock-free");

/*
 * Order every earlier store of the calling thread, non-temporal ones
 * included, before any later store. Out of line on purpose: the one
 * instruction must be in the object, whatever the caller's compiler inlines.
 */
__attribute__((noinline)) void g2cf_exec_host_sfence(void) { _mm_sfence(); }

static void on_stop(int number) {
  (void)number;
  atomic_store_explicit(&stop_requested, 1, memory_order_seq_cst);
}

/*
 * SIGINT and SIGTERM set the flag. No flags and an empty mask, so a blocked
 * system call returns EINTR. Idempotent, and never clears a pending request.
 * Results are ignored, as a failed installation leaves the old disposition.
 */
void g2cf_exec_host_install_stop_handlers(void) {
  struct sigaction action;
  memset(&action, 0, sizeof action);
  action.sa_handler = on_stop;
  sigemptyset(&action.sa_mask);
  action.sa_flags = 0;
  (void)sigaction(SIGINT, &action, NULL);
  (void)sigaction(SIGTERM, &action, NULL);
}

/* Nonzero once either signal has arrived. */
int g2cf_exec_host_stop_requested(void) {
  return atomic_load_explicit(&stop_requested, memory_order_seq_cst);
}

/*
 * Start argv[0], searched on PATH, with envp or, when it is NULL, the
 * calling process's C environment. The
 * child gets the default action for SIGPIPE and blocks no signal.
 *
 * capture != 0: no input, standard error dropped, and standard output in a
 * pipe whose read end is *out_fd. That descriptor is close-on-exec and the
 * caller's to close.
 * capture == 0: the child shares this process's three streams, and *out_fd
 * is -1.
 *
 * Gives the child's id, which the caller passes to g2cf_exec_host_wait once,
 * or -1 with errno set. A program that can't be executed is such an error.
 */
int g2cf_exec_host_spawn(const char *const argv[], const char *const envp[],
                         int capture, int *out_fd) {
  posix_spawn_file_actions_t actions;
  posix_spawnattr_t attributes;
  sigset_t signals;
  int ends[2] = {-1, -1};
  pid_t child = -1;
  int error;

  *out_fd = -1;
  if ((error = posix_spawn_file_actions_init(&actions)) != 0) {
    errno = error;
    return -1;
  }
  if ((error = posix_spawnattr_init(&attributes)) != 0) {
    posix_spawn_file_actions_destroy(&actions);
    errno = error;
    return -1;
  }
  sigemptyset(&signals);
  error = posix_spawnattr_setsigmask(&attributes, &signals);
  sigaddset(&signals, SIGPIPE);
  if (error == 0) error = posix_spawnattr_setsigdefault(&attributes, &signals);
  if (error == 0)
    error = posix_spawnattr_setflags(&attributes, POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF);
  if (error == 0 && capture) {
    if (pipe2(ends, O_CLOEXEC) != 0) error = errno;
    if (error == 0) error = posix_spawn_file_actions_addopen(&actions, 0, "/dev/null", O_RDONLY, 0);
    if (error == 0) error = posix_spawn_file_actions_adddup2(&actions, ends[1], 1);
    if (error == 0) error = posix_spawn_file_actions_addopen(&actions, 2, "/dev/null", O_WRONLY, 0);
  }
  if (error == 0)
    error = posix_spawnp(&child, argv[0], &actions, &attributes, (char *const *)argv,
                         envp ? (char *const *)envp : environ);
  posix_spawnattr_destroy(&attributes);
  posix_spawn_file_actions_destroy(&actions);
  if (ends[1] >= 0) close(ends[1]);
  if (error != 0) {
    if (ends[0] >= 0) close(ends[0]);
    errno = error;
    return -1;
  }
  *out_fd = ends[0];
  return (int)child;
}

/*
 * Wait for a child of g2cf_exec_host_spawn and reap it. Gives 1 if it exited
 * with status 0, 0 if it ended in any other way, or -1 with errno set.
 */
int g2cf_exec_host_wait(int child) {
  int status;
  while (waitpid((pid_t)child, &status, 0) < 0) {
    if (errno != EINTR) return -1;
  }
  return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}
