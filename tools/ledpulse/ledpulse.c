// SPDX-License-Identifier: Apache-2.0
// ledpulse: square-wave a sysfs LED from userspace and log when every write happened (phase-0 flash measurement,
// docs/studies/flash.md). Root only (adb root). Busy-waits on CLOCK_BOOTTIME, the clock the app stamps frames with,
// so the log lines up with the capture's frame timestamps.
//
//   ledpulse <brightness_path> <on_level> <freq_hz> <duty_0_1> <seconds> <log_path> [delay_s]
//
// Log: one line per write, "t_req_ns t_before_ns t_after_ns level" (BOOTTIME). t_req is when the write was due;
// before/after bracket the write() call. The LED is left at 0.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static int64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_BOOTTIME, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

static int put(int fd, const char* s) {
    if (lseek(fd, 0, SEEK_SET) < 0) return -1;
    return write(fd, s, strlen(s)) < 0 ? -1 : 0;
}

int main(int argc, char** argv) {
    if (argc < 7) {
        fprintf(stderr, "usage: %s <brightness_path> <on_level> <freq_hz> <duty> <seconds> <log> [delay_s]\n", argv[0]);
        return 2;
    }
    const char* path = argv[1];
    const int level = atoi(argv[2]);
    const double freq = atof(argv[3]), duty = atof(argv[4]), secs = atof(argv[5]);
    const double delay = argc > 7 ? atof(argv[7]) : 0.0;
    if (!(freq > 0) || !(duty > 0 && duty < 1) || !(secs > 0)) {
        fprintf(stderr, "freq > 0, 0 < duty < 1, seconds > 0\n");
        return 2;
    }
    int fd = open(path, O_WRONLY);
    if (fd < 0) {
        fprintf(stderr, "open %s: %s\n", path, strerror(errno));
        return 1;
    }
    // a real-time priority keeps the scheduler from preempting the busy loop; not fatal without it
    struct sched_param sp = {.sched_priority = 50};
    const int rt = sched_setscheduler(0, SCHED_FIFO, &sp) == 0;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(7, &set);  // one big core (Exynos 8895: cpus 4-7)
    sched_setaffinity(0, sizeof set, &set);
    const int64_t period = (int64_t)(1e9 / freq), on = (int64_t)(1e9 / freq * duty);
    const int64_t n_writes = (int64_t)(secs * freq) * 2;
    int64_t* log = calloc((size_t)n_writes * 4, sizeof(int64_t));
    if (!log) return 1;
    char on_s[16];
    snprintf(on_s, sizeof on_s, "%d", level);
    const int64_t t0 = now_ns() + (int64_t)(delay * 1e9);
    int64_t k = 0;
    for (int64_t c = 0; 2 * c + 1 < n_writes; ++c) {
        for (int half = 0; half < 2; ++half) {
            const int64_t due = t0 + c * period + (half ? on : 0);
            while (now_ns() < due) {
            }
            const int64_t b = now_ns();
            if (put(fd, half ? "0" : on_s) < 0) {
                fprintf(stderr, "write: %s\n", strerror(errno));
                put(fd, "0");
                return 1;
            }
            const int64_t a = now_ns();
            log[4 * k] = due;
            log[4 * k + 1] = b;
            log[4 * k + 2] = a;
            log[4 * k + 3] = half ? 0 : level;
            ++k;
        }
    }
    put(fd, "0");
    close(fd);
    FILE* f = fopen(argv[6], "w");
    if (!f) return 1;
    fprintf(f, "# ledpulse path=%s level=%d freq_hz=%.3f duty=%.4f rt=%d\n", path, level, freq, duty, rt);
    for (int64_t i = 0; i < k; ++i)
        fprintf(f, "%lld %lld %lld %lld\n", (long long)log[4 * i], (long long)log[4 * i + 1], (long long)log[4 * i + 2],
                (long long)log[4 * i + 3]);
    fclose(f);
    printf("writes=%lld rt=%d\n", (long long)k, rt);
    return 0;
}
