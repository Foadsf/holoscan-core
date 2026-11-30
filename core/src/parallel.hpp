// holoscan-core (internal): a minimal parallel-for over independent indices. Each index writes only its own
// outputs, so results do not depend on the thread count. HOLOSCAN_CORE_THREADS (env) caps the workers.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <sched.h>
#include <unistd.h>
#endif

namespace holoscan_core {

// The cores to run on: all but the slowest tier of a heterogeneous (big.LITTLE) CPU. Tiers are distinct values of
// cpu_capacity, else of cpuinfo_max_freq. Frequency understates the gap between core types: the SM-N950F's
// Cortex-A53s run at 73 % of the big cores' clock but were 3.5x slower on the pose stages (414 s vs 117 s), so
// with frequency alone any slower tier counts as slow; with cpu_capacity a tier within 80 % of the best is kept.
// Tri-cluster SoCs keep their big and prime cores. Only applied when at least 4 cores remain. Empty when all cores
// are alike, off Linux, or with HOLOSCAN_CORE_AFFINITY=0.
// On the SM-N950F (4 big + 4 A53) the pose stages ran 152 s on all eight cores and 117 s on the four big ones:
// the serial parts and the stragglers of each parallel loop landed on slow cores.
// The decision itself, from per-core capacities (cpu_capacity when have_capacity, else max frequencies).
inline std::vector<int> pick_fast_cores(const std::vector<long>& cap, bool have_capacity) {
    std::vector<int> out;
    long lo = 0, best = 0;
    for (long v : cap) {
        if (v <= 0) return out;  // unknown core: do not guess
        lo = lo == 0 ? v : std::min(lo, v);
        best = std::max(best, v);
    }
    if (best <= lo) return out;                            // homogeneous
    if (have_capacity && lo * 10 >= best * 8) return out;  // tiers close enough to count as alike
    for (size_t c = 0; c < cap.size(); ++c)
        if (cap[c] > lo) out.push_back(static_cast<int>(c));
    if (out.size() < 4) out.clear();
    return out;
}

inline const std::vector<int>& big_cores() {
    static const std::vector<int> big = [] {
        std::vector<int> out;
#if defined(__linux__)
        if (const char* e = std::getenv("HOLOSCAN_CORE_AFFINITY"))
            if (e[0] == '0') return out;
        const long n = sysconf(_SC_NPROCESSORS_CONF);
        std::vector<long> cap(static_cast<size_t>(std::max(0L, n)), 0);
        auto read_long = [](const char* path) -> long {
            long v = 0;
            if (FILE* f = std::fopen(path, "r")) {
                if (std::fscanf(f, "%ld", &v) != 1) v = 0;
                std::fclose(f);
            }
            return v;
        };
        bool have_capacity = n > 0;
        for (long c = 0; c < n && have_capacity; ++c) {
            char p[96];
            std::snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%ld/cpu_capacity", c);
            cap[static_cast<size_t>(c)] = read_long(p);
            have_capacity = cap[static_cast<size_t>(c)] > 0;
        }
        if (!have_capacity)
            for (long c = 0; c < n; ++c) {
                char p[96];
                std::snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%ld/cpufreq/cpuinfo_max_freq", c);
                cap[static_cast<size_t>(c)] = read_long(p);
            }
        out = pick_fast_cores(cap, have_capacity);
#endif
        return out;
    }();
    return big;
}

inline int worker_count() {
    static const int n = [] {
        int hw = static_cast<int>(std::thread::hardware_concurrency());
        if (hw <= 0) hw = 1;
        if (!big_cores().empty()) hw = static_cast<int>(big_cores().size());
        if (const char* e = std::getenv("HOLOSCAN_CORE_THREADS")) {
            const int v = std::atoi(e);
            if (v > 0) hw = std::min(static_cast<int>(std::thread::hardware_concurrency()), v);
        }
        return std::max(1, hw);
    }();
    return n;
}

// Pins the calling thread to the big cores while in scope (threads it starts inherit the mask) and restores the
// previous mask on exit. A no-op where big_cores() is empty.
class BigCoreScope {
public:
    BigCoreScope() {
#if defined(__linux__)
        if (big_cores().empty()) return;
        CPU_ZERO(&old_);
        if (sched_getaffinity(0, sizeof old_, &old_) != 0) return;
        cpu_set_t s;
        CPU_ZERO(&s);
        for (int c : big_cores())
            if (CPU_ISSET(c, &old_)) CPU_SET(c, &s);
        if (CPU_COUNT(&s) > 0 && sched_setaffinity(0, sizeof s, &s) == 0) active_ = true;
#endif
    }
    ~BigCoreScope() {
#if defined(__linux__)
        if (active_) sched_setaffinity(0, sizeof old_, &old_);
#endif
    }
    bool active() const { return active_; }
    BigCoreScope(const BigCoreScope&) = delete;
    BigCoreScope& operator=(const BigCoreScope&) = delete;

private:
    bool active_ = false;
#if defined(__linux__)
    cpu_set_t old_;
#endif
};

// fn(i) for i in [0, n); indices are claimed in chunks of `grain`.
template <class F>
void parallel_for(int n, F&& fn, int grain = 1) {
    if (n <= 0) return;
    const int workers = std::min(worker_count(), (n + grain - 1) / grain);
    if (workers <= 1) {
        for (int i = 0; i < n; ++i) fn(i);
        return;
    }
    std::atomic<int> next{0};
    auto body = [&] {
        for (;;) {
            const int s = next.fetch_add(grain);
            if (s >= n) break;
            const int e = std::min(n, s + grain);
            for (int i = s; i < e; ++i) fn(i);
        }
    };
    std::vector<std::thread> th;
    th.reserve(workers - 1);
    for (int t = 0; t + 1 < workers; ++t) th.emplace_back(body);
    body();
    for (auto& t : th) t.join();
}

}  // namespace holoscan_core
