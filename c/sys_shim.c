// Portable low-level OS shim for blender-blood.
// Compiled and linked directly into the Blood binary via package.blood Ffi.

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <process.h>
#include <windows.h>
#else
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

int32_t bb_platform_id(void) {
#if defined(__APPLE__)
    return 1; // macOS
#elif defined(__linux__)
    return 2; // Linux
#elif defined(_WIN32)
    return 3; // Windows
#else
    return 0; // Other
#endif
}

int32_t bb_is_arm64(void) {
#if defined(__aarch64__) || defined(_M_ARM64)
    return 1;
#else
    return 0;
#endif
}

uint64_t bb_cpu_count(void) {
#if defined(__APPLE__)
    uint64_t n = 0;
    size_t len = sizeof(n);
    if (sysctlbyname("hw.logicalcpu", &n, &len, NULL, 0) == 0) {
        if (len == 4) {
            uint32_t n32 = (uint32_t)n;
            if (n32 > 0) return (uint64_t)n32;
        } else if (n > 0) {
            return n;
        }
    }
    return 1;
#elif defined(_WIN32)
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    return info.dwNumberOfProcessors > 0 ? (uint64_t)info.dwNumberOfProcessors : 1;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (uint64_t)n : 1;
#endif
}

static char **bb_unpack_argv(const uint8_t *buf, size_t len, uint64_t argc, char **copy_out) {
    char *copy = (char *)malloc(len + 1);
    if (!copy) return NULL;
    if (len > 0) memcpy(copy, buf, len);
    copy[len] = '\0';

    char **argv = (char **)calloc((size_t)argc + 1, sizeof(char *));
    if (!argv) {
        free(copy);
        return NULL;
    }

    size_t off = 0;
    uint64_t idx = 0;
    while (idx < argc && off <= len) {
        argv[idx] = copy + off;
        size_t slen = strlen(copy + off);
        off += slen + 1;
        idx++;
    }
    argv[idx] = NULL;
    *copy_out = copy;
    return argv;
}

// Zero-overhead in-place exec for transparent fallback to upstream Blender
// strictly before any side effects occur.
int32_t bb_exec_packed(
    const uint8_t *prog_ptr, size_t prog_len,
    const uint8_t *argv_ptr, size_t argv_len,
    uint64_t argc
) {
    char *prog = (char *)malloc(prog_len + 1);
    if (!prog) return 127;
    if (prog_len > 0) memcpy(prog, prog_ptr, prog_len);
    prog[prog_len] = '\0';

    char *copy = NULL;
    char **argv = bb_unpack_argv(argv_ptr, argv_len, argc, &copy);
    if (!argv) {
        free(prog);
        return 127;
    }

#if defined(_WIN32)
    intptr_t rc = _spawnvp(_P_WAIT, prog, (const char *const *)argv);
    free(argv);
    free(copy);
    free(prog);
    if (rc < 0) return 127;
    return (int32_t)rc;
#else
    execv(prog, argv);
    if (strchr(prog, '/') == NULL) {
        execvp(prog, argv);
    }
    fprintf(stderr, "blender-blood: exec %s failed: %s\n", prog, strerror(errno));
    free(argv);
    free(copy);
    free(prog);
    return 127;
#endif
}

int32_t bb_is_executable_file(const uint8_t *path_ptr, size_t path_len) {
    char *path = (char *)malloc(path_len + 1);
    if (!path) return 0;
    if (path_len > 0) memcpy(path, path_ptr, path_len);
    path[path_len] = '\0';
#if defined(_WIN32)
    DWORD attr = GetFileAttributesA(path);
    free(path);
    return (attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY)) ? 1 : 0;
#else
    struct stat st;
    int ok = (stat(path, &st) == 0 && S_ISREG(st.st_mode) && access(path, X_OK) == 0) ? 1 : 0;
    free(path);
    return ok;
#endif
}

int32_t bb_spawn_wait(
    const uint8_t *prog_ptr, size_t prog_len,
    const uint8_t *argv_ptr, size_t argv_len,
    uint64_t argc
) {
    char *prog = (char *)malloc(prog_len + 1);
    if (!prog) return 127;
    if (prog_len > 0) memcpy(prog, prog_ptr, prog_len);
    prog[prog_len] = '\0';

    char *copy = NULL;
    char **argv = bb_unpack_argv(argv_ptr, argv_len, argc, &copy);
    if (!argv) {
        free(prog);
        return 127;
    }

#if defined(_WIN32)
    intptr_t rc = _spawnvp(_P_WAIT, prog, (const char *const *)argv);
    free(argv);
    free(copy);
    free(prog);
    return rc < 0 ? 127 : (int32_t)rc;
#else
    pid_t pid = fork();
    if (pid < 0) {
        free(argv);
        free(copy);
        free(prog);
        return 127;
    }
    if (pid == 0) {
        execvp(prog, argv);
        _exit(127);
    }
    free(argv);
    free(copy);
    free(prog);
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) return 1;
    }
    if (WIFEXITED(status)) return (int32_t)WEXITSTATUS(status);
    return 128;
#endif
}

typedef struct {
    int fd;
    pid_t pid;
} bb_pipe_proc;

uint64_t bb_pipe_open(
    const uint8_t *prog_ptr, size_t prog_len,
    const uint8_t *argv_ptr, size_t argv_len,
    uint64_t argc
) {
#if defined(_WIN32)
    (void)prog_ptr; (void)prog_len; (void)argv_ptr; (void)argv_len; (void)argc;
    return 0;
#else
    char *prog = (char *)malloc(prog_len + 1);
    if (!prog) return 0;
    if (prog_len > 0) memcpy(prog, prog_ptr, prog_len);
    prog[prog_len] = '\0';

    char *copy = NULL;
    char **argv = bb_unpack_argv(argv_ptr, argv_len, argc, &copy);
    if (!argv) {
        free(prog);
        return 0;
    }

    int fds[2];
    if (pipe(fds) != 0) {
        free(argv);
        free(copy);
        free(prog);
        return 0;
    }
    pid_t pid = fork();
    if (pid < 0) {
        close(fds[0]);
        close(fds[1]);
        free(argv);
        free(copy);
        free(prog);
        return 0;
    }
    if (pid == 0) {
        close(fds[1]);
        if (dup2(fds[0], STDIN_FILENO) < 0) _exit(127);
        close(fds[0]);
        execvp(prog, argv);
        _exit(127);
    }
    close(fds[0]);
    free(argv);
    free(copy);
    free(prog);

    bb_pipe_proc *p = (bb_pipe_proc *)malloc(sizeof(bb_pipe_proc));
    if (!p) {
        close(fds[1]);
        waitpid(pid, NULL, 0);
        return 0;
    }
    p->fd = fds[1];
    p->pid = pid;
    return (uint64_t)(uintptr_t)p;
#endif
}

int32_t bb_pipe_write(uint64_t handle, const uint8_t *data, size_t len) {
#if defined(_WIN32)
    (void)handle; (void)data; (void)len;
    return -1;
#else
    if (handle == 0) return -1;
    bb_pipe_proc *p = (bb_pipe_proc *)(uintptr_t)handle;
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(p->fd, data + off, len - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        off += (size_t)n;
    }
    return 0;
#endif
}

int32_t bb_pipe_close(uint64_t handle) {
#if defined(_WIN32)
    (void)handle;
    return -1;
#else
    if (handle == 0) return -1;
    bb_pipe_proc *p = (bb_pipe_proc *)(uintptr_t)handle;
    int fd = p->fd;
    pid_t pid = p->pid;
    free(p);
    close(fd);
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) return 1;
    }
    if (WIFEXITED(status)) return (int32_t)WEXITSTATUS(status);
    return 128;
#endif
}
