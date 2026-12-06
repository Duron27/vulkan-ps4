/*
 * vk_ps4_log.c — Breadcrumb logging for PS4 hardware debugging.
 *
 * Writes timestamped breadcrumbs to a log file so crashes can be traced
 * after the fact.  The log file path is configurable via vk_ps4_log_open();
 * on PS4 the default is "/data/vk_ps4_breadcrumb.log".
 *
 * The log is flushed after every write so breadcrumbs survive crashes.
 */

#include <stdio.h>
#include <string.h>
#include <stdarg.h>
#include <time.h>

#ifdef __ORBIS__
#include <orbis/libkernel.h>
#endif

#include "vk_ps4_internal.h"

static FILE *g_log_file = NULL;
static uint64_t g_log_counter = 0;
static uint64_t g_start_ticks = 0;

int vk_ps4_log_quiet;
int vk_ps4_debug_enabled;

/* Get monotonic time in microseconds */
static uint64_t get_time_us(void) {
#ifdef __ORBIS__
    /* Not sceKernelGetProcessTime: a system call, and VK_PS4_PROF reads this
     * twice in every profiled entry point -- tens of thousands of times a
     * frame for an emulator drawing a thousand batches, a fifth of its
     * render thread. The invariant TSC is a user-mode read. */
    extern uint64_t sceKernelGetTscFrequency(void);
    static uint64_t per_us;
    uint32_t lo, hi;
    if (!per_us) {
        per_us = sceKernelGetTscFrequency() / 1000000u;
        if (!per_us)
            return (uint64_t)sceKernelGetProcessTime();
    }
    __asm__ __volatile__("rdtsc" : "=a"(lo), "=d"(hi));
    return (((uint64_t)hi << 32) | lo) / per_us;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)ts.tv_nsec / 1000ULL;
#endif
}

void vk_ps4_log_open(const char *path) {
    if (g_log_file) {
        fclose(g_log_file);
        g_log_file = NULL;
    }
    if (!path) {
#ifdef __ORBIS__
        path = "/data/vk_ps4_breadcrumb.log";
#else
        path = "/tmp/vk_ps4_breadcrumb.log";
#endif
    }
    g_log_file = fopen(path, "w");
    g_start_ticks = get_time_us();
    g_log_counter = 0;
    /* Debug output (per-call log, command-buffer dumps, frame grabs) costs
     * about 60 ms a frame and makes the first seconds of every app crawl, so
     * it is opt-in: create /data/vkps4_debug to get it for the first 205
     * frames, /data/vkps4_verbose to keep it on after that too. */
    FILE *dbg = fopen(VK_PS4_DEBUG_FLAG_FILE, "rb");
    vk_ps4_debug_enabled = dbg != NULL;
    if (dbg) fclose(dbg);
    if (g_log_file) {
        fprintf(g_log_file, "=== vulkan-ps4 breadcrumb log ===\n");
        fprintf(g_log_file, "opened: %s  process age %.2fs  debug=%d\n", path,
                g_start_ticks / 1e6, vk_ps4_debug_enabled);
        fflush(g_log_file);
    }
    vk_ps4_log_quiet = !vk_ps4_debug_enabled;
}

void vk_ps4_log_close(void) {
    if (g_log_file) {
        fprintf(g_log_file, "[%06llu] === log closed (counter=%llu) ===\n",
                (unsigned long long)(get_time_us() - g_start_ticks),
                (unsigned long long)g_log_counter);
        fflush(g_log_file);
        fclose(g_log_file);
        g_log_file = NULL;
    }
}

uint64_t vk_ps4_prof_us[VK_PS4_PROF_N];
uint32_t vk_ps4_prof_calls[VK_PS4_PROF_N];

uint64_t vk_ps4_now_us(void) { return get_time_us(); }

/* Called once per present.  Every 60 presents, print FPS and the average
 * per-frame milliseconds spent in each driver bucket straight to klog;
 * "app" is wall time not inside any profiled driver call (nested calls,
 * e.g. WaitForFences inside Acquire, are counted twice). */
void vk_ps4_prof_frame(void) {
    static uint64_t t_last; static uint32_t frames;
    static const char *names[VK_PS4_PROF_N] = { "waitfence", "acquire", "submit", "present",
        "cmdbuf", "map", "desc", "binddesc", "draw", "copy", "bind", "rp/barrier", "create" };
    uint64_t now = get_time_us();
    if (!t_last) { t_last = now; memset(vk_ps4_prof_us, 0, sizeof(vk_ps4_prof_us));
                   memset(vk_ps4_prof_calls, 0, sizeof(vk_ps4_prof_calls)); return; }
    if (++frames < 60) return;
    uint64_t wall = now - t_last, sum = 0;
    char buf[1024]; int n = 0;
    n += snprintf(buf + n, sizeof(buf) - n, "[vkps4 prof] fps=%.2f frame=%.2fms |",
                  frames * 1e6 / (double)wall, wall / 1000.0 / frames);
    for (int i = 0; i < VK_PS4_PROF_N; i++) {
        sum += vk_ps4_prof_us[i];
        if (vk_ps4_prof_us[i] >= 50 * frames / 1000 + 1 || vk_ps4_prof_calls[i])
            n += snprintf(buf + n, sizeof(buf) - n, " %s=%.2f(%u)", names[i],
                          vk_ps4_prof_us[i] / 1000.0 / frames, vk_ps4_prof_calls[i] / frames);
    }
    n += snprintf(buf + n, sizeof(buf) - n, " | app~=%.2fms",
                  wall > sum ? (wall - sum) / 1000.0 / frames : 0.0);
#ifdef __ORBIS__
    {   /* free flexible memory (the heap's budget): a falling number is a leak */
        size_t flex = 0;
        ((int32_t (*)(size_t *))sceKernelAvailableFlexibleMemorySize)(&flex);
        n += snprintf(buf + n, sizeof(buf) - n, " flexfree=%zuMB", flex >> 20);
    }
#endif
    n += snprintf(buf + n, sizeof(buf) - n, "\n");
#ifdef __ORBIS__
    sceKernelDebugOutText(0, buf);
#else
    fputs(buf, stderr);
#endif
    if (g_log_file) { fputs(buf, g_log_file); fflush(g_log_file); }
    memset(vk_ps4_prof_us, 0, sizeof(vk_ps4_prof_us));
    memset(vk_ps4_prof_calls, 0, sizeof(vk_ps4_prof_calls));
    t_last = now; frames = 0;
}

void vk_ps4_log(const char *fmt, ...) {
    if (!g_log_file || vk_ps4_log_quiet) return;
    uint64_t elapsed = get_time_us() - g_start_ticks;
    g_log_counter++;
    fprintf(g_log_file, "[%06llu] #%llu ",
            (unsigned long long)elapsed,
            (unsigned long long)g_log_counter);
    va_list ap;
    va_start(ap, fmt);
    vfprintf(g_log_file, fmt, ap);
    va_end(ap);
    fprintf(g_log_file, "\n");
    fflush(g_log_file);
#ifdef __ORBIS__
    /* Mirror to klog (port 3232) so breadcrumbs stream live. */
    char kbuf[512];
    int kn = snprintf(kbuf, sizeof(kbuf), "[vkps4] #%llu ", (unsigned long long)g_log_counter);
    va_start(ap, fmt);
    vsnprintf(kbuf + kn, sizeof(kbuf) - (size_t)kn - 2, fmt, ap);
    va_end(ap);
    strcat(kbuf, "\n");
    sceKernelDebugOutText(0, kbuf);
#endif
}

void vk_ps4_log_raw(const char *msg) {
    if (!g_log_file || vk_ps4_log_quiet) return;
    uint64_t elapsed = get_time_us() - g_start_ticks;
    g_log_counter++;
    fprintf(g_log_file, "[%06llu] #%llu %s\n",
            (unsigned long long)elapsed,
            (unsigned long long)g_log_counter, msg);
    fflush(g_log_file);
#ifdef __ORBIS__
    char kbuf[512];
    snprintf(kbuf, sizeof(kbuf), "[vkps4] #%llu %s\n", (unsigned long long)g_log_counter, msg);
    sceKernelDebugOutText(0, kbuf);
#endif
}

bool vk_ps4_log_is_open(void) {
    return g_log_file != NULL;
}
