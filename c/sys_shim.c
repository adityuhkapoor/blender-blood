// Portable low-level OS shim for blender-blood.
// Compiled and linked directly into the Blood binary via package.blood Ffi.

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <process.h>
#include <windows.h>
#else
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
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

int32_t bb_is_x86_64(void) {
#if defined(__x86_64__) || defined(_M_X64)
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
            uint32_t n32 = 0;
            memcpy(&n32, &n, sizeof(n32));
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

#if defined(_WIN32)
static int bb_append_char(char **buf, size_t *len, size_t *cap, char ch) {
    if (*len + 2 > *cap) {
        size_t ncap = (*cap == 0) ? 256 : (*cap * 2);
        char *nb = (char *)realloc(*buf, ncap);
        if (!nb) return -1;
        *buf = nb;
        *cap = ncap;
    }
    (*buf)[(*len)++] = ch;
    (*buf)[*len] = '\0';
    return 0;
}

// Quote one argv token following standard Windows CreateProcessW/CRT parsing rules.
static int bb_append_win_arg(char **buf, size_t *len, size_t *cap, const char *arg) {
    if (*len > 0 && bb_append_char(buf, len, cap, ' ') != 0) return -1;
    int need_quote = (arg[0] == '\0');
    for (const char *p = arg; *p != '\0'; ++p) {
        if (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\v' || *p == '"') {
            need_quote = 1;
            break;
        }
    }
    if (!need_quote) {
        for (const char *p = arg; *p != '\0'; ++p) {
            if (bb_append_char(buf, len, cap, *p) != 0) return -1;
        }
        return 0;
    }
    if (bb_append_char(buf, len, cap, '"') != 0) return -1;
    const char *p = arg;
    while (*p != '\0') {
        size_t bs = 0;
        while (*p == '\\') {
            bs++;
            p++;
        }
        if (*p == '\0') {
            for (size_t i = 0; i < bs * 2; ++i) {
                if (bb_append_char(buf, len, cap, '\\') != 0) return -1;
            }
            break;
        } else if (*p == '"') {
            for (size_t i = 0; i < bs * 2 + 1; ++i) {
                if (bb_append_char(buf, len, cap, '\\') != 0) return -1;
            }
            if (bb_append_char(buf, len, cap, '"') != 0) return -1;
            p++;
        } else {
            for (size_t i = 0; i < bs; ++i) {
                if (bb_append_char(buf, len, cap, '\\') != 0) return -1;
            }
            if (bb_append_char(buf, len, cap, *p) != 0) return -1;
            p++;
        }
    }
    if (bb_append_char(buf, len, cap, '"') != 0) return -1;
    return 0;
}

static char *bb_build_win_cmdline(char **argv, uint64_t argc) {
    char *cmd = NULL;
    size_t len = 0, cap = 0;
    for (uint64_t i = 0; i < argc && argv[i] != NULL; ++i) {
        if (bb_append_win_arg(&cmd, &len, &cap, argv[i]) != 0) {
            free(cmd);
            return NULL;
        }
    }
    if (!cmd) {
        cmd = (char *)calloc(1, 1);
    }
    return cmd;
}
#endif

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

#if defined(_WIN32)
typedef struct {
    HANDLE write_pipe;
    HANDLE process;
} bb_pipe_proc;
#else
typedef struct {
    int fd;
    pid_t pid;
} bb_pipe_proc;
#endif

uint64_t bb_pipe_open(
    const uint8_t *prog_ptr, size_t prog_len,
    const uint8_t *argv_ptr, size_t argv_len,
    uint64_t argc
) {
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

#if defined(_WIN32)
    char *cmdline = bb_build_win_cmdline(argv, argc);
    free(argv);
    free(copy);
    if (!cmdline) {
        free(prog);
        return 0;
    }

    SECURITY_ATTRIBUTES sa;
    ZeroMemory(&sa, sizeof(sa));
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;

    HANDLE read_pipe = NULL;
    HANDLE write_pipe = NULL;
    if (!CreatePipe(&read_pipe, &write_pipe, &sa, 0)) {
        free(cmdline);
        free(prog);
        return 0;
    }
    if (!SetHandleInformation(write_pipe, HANDLE_FLAG_INHERIT, 0)) {
        CloseHandle(read_pipe);
        CloseHandle(write_pipe);
        free(cmdline);
        free(prog);
        return 0;
    }

    STARTUPINFOA si;
    PROCESS_INFORMATION pi;
    ZeroMemory(&si, sizeof(si));
    ZeroMemory(&pi, sizeof(pi));
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = read_pipe;
    si.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE);
    si.hStdError = GetStdHandle(STD_ERROR_HANDLE);

    const char *app = (strchr(prog, '\\') != NULL || strchr(prog, '/') != NULL) ? prog : NULL;
    BOOL ok = CreateProcessA(app, cmdline, NULL, NULL, TRUE, 0, NULL, NULL, &si, &pi);
    CloseHandle(read_pipe);
    free(cmdline);
    free(prog);
    if (!ok) {
        CloseHandle(write_pipe);
        return 0;
    }
    CloseHandle(pi.hThread);

    bb_pipe_proc *p = (bb_pipe_proc *)malloc(sizeof(bb_pipe_proc));
    if (!p) {
        CloseHandle(write_pipe);
        WaitForSingleObject(pi.hProcess, INFINITE);
        CloseHandle(pi.hProcess);
        return 0;
    }
    p->write_pipe = write_pipe;
    p->process = pi.hProcess;
    return (uint64_t)(uintptr_t)p;
#else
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
    if (handle == 0) return -1;
    bb_pipe_proc *p = (bb_pipe_proc *)(uintptr_t)handle;
#if defined(_WIN32)
    size_t off = 0;
    while (off < len) {
        size_t rem = len - off;
        DWORD chunk = (rem > (size_t)0x40000000u) ? (DWORD)0x40000000u : (DWORD)rem;
        DWORD written = 0;
        if (!WriteFile(p->write_pipe, data + off, chunk, &written, NULL) || written == 0) {
            return -1;
        }
        off += (size_t)written;
    }
    return 0;
#else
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
    if (handle == 0) return -1;
    bb_pipe_proc *p = (bb_pipe_proc *)(uintptr_t)handle;
#if defined(_WIN32)
    HANDLE wp = p->write_pipe;
    HANDLE proc = p->process;
    free(p);
    CloseHandle(wp);
    DWORD wait_rc = WaitForSingleObject(proc, INFINITE);
    DWORD exit_code = 1;
    if (wait_rc == WAIT_OBJECT_0) {
        GetExitCodeProcess(proc, &exit_code);
    }
    CloseHandle(proc);
    return (int32_t)exit_code;
#else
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

#if defined(_WIN32)
typedef struct {
    HANDLE process;
} bb_async_proc;
#else
typedef struct {
    pid_t pid;
} bb_async_proc;
#endif

uint64_t bb_spawn_async(
    const uint8_t *prog_ptr, size_t prog_len,
    const uint8_t *argv_ptr, size_t argv_len,
    uint64_t argc
) {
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

#if defined(_WIN32)
    char *cmdline = bb_build_win_cmdline(argv, argc);
    free(argv);
    free(copy);
    if (!cmdline) {
        free(prog);
        return 0;
    }
    STARTUPINFOA si;
    PROCESS_INFORMATION pi;
    ZeroMemory(&si, sizeof(si));
    ZeroMemory(&pi, sizeof(pi));
    si.cb = sizeof(si);
    const char *app = (strchr(prog, '\\') != NULL || strchr(prog, '/') != NULL) ? prog : NULL;
    BOOL ok = CreateProcessA(app, cmdline, NULL, NULL, FALSE, 0, NULL, NULL, &si, &pi);
    free(cmdline);
    free(prog);
    if (!ok) return 0;
    CloseHandle(pi.hThread);
    bb_async_proc *p = (bb_async_proc *)malloc(sizeof(bb_async_proc));
    if (!p) {
        WaitForSingleObject(pi.hProcess, INFINITE);
        CloseHandle(pi.hProcess);
        return 0;
    }
    p->process = pi.hProcess;
    return (uint64_t)(uintptr_t)p;
#else
    pid_t pid = fork();
    if (pid < 0) {
        free(argv);
        free(copy);
        free(prog);
        return 0;
    }
    if (pid == 0) {
        execvp(prog, argv);
        _exit(127);
    }
    free(argv);
    free(copy);
    free(prog);
    bb_async_proc *p = (bb_async_proc *)malloc(sizeof(bb_async_proc));
    if (!p) {
        waitpid(pid, NULL, 0);
        return 0;
    }
    p->pid = pid;
    return (uint64_t)(uintptr_t)p;
#endif
}

// Returns -1 if still running, or non-negative exit code (and frees handle) when finished.
int32_t bb_poll_proc(uint64_t handle) {
    if (handle == 0) return 1;
    bb_async_proc *p = (bb_async_proc *)(uintptr_t)handle;
#if defined(_WIN32)
    DWORD rc = WaitForSingleObject(p->process, 0);
    if (rc == WAIT_TIMEOUT) return -1;
    DWORD exit_code = 1;
    if (rc == WAIT_OBJECT_0) {
        GetExitCodeProcess(p->process, &exit_code);
    }
    CloseHandle(p->process);
    free(p);
    return (int32_t)exit_code;
#else
    int status = 0;
    pid_t rc = waitpid(p->pid, &status, WNOHANG);
    if (rc == 0) return -1;
    free(p);
    if (rc < 0) return 1;
    if (WIFEXITED(status)) return (int32_t)WEXITSTATUS(status);
    return 128;
#endif
}

int32_t bb_wait_proc(uint64_t handle) {
    if (handle == 0) return 1;
    bb_async_proc *p = (bb_async_proc *)(uintptr_t)handle;
#if defined(_WIN32)
    DWORD rc = WaitForSingleObject(p->process, INFINITE);
    DWORD exit_code = 1;
    if (rc == WAIT_OBJECT_0) {
        GetExitCodeProcess(p->process, &exit_code);
    }
    CloseHandle(p->process);
    free(p);
    return (int32_t)exit_code;
#else
    pid_t pid = p->pid;
    free(p);
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) return 1;
    }
    if (WIFEXITED(status)) return (int32_t)WEXITSTATUS(status);
    return 128;
#endif
}

void bb_sleep_ms(uint32_t ms) {
    if (ms == 0) return;
#if defined(_WIN32)
    Sleep((DWORD)ms);
#else
    struct timespec req;
    req.tv_sec = (time_t)(ms / 1000u);
    req.tv_nsec = (long)((ms % 1000u) * 1000000u);
    while (nanosleep(&req, &req) < 0 && errno == EINTR) {}
#endif
}
