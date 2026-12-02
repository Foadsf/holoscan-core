// holoscan-core (internal): a minimal parallel-for over independent indices. Each index writes only its own
// outputs, so results do not depend on the thread count. HOLOSCAN_CORE_THREADS (env) caps the workers.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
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

namespace detail {

// True on a thread that is inside a pooled parallel_for (the caller while its job runs, a pool worker always): a
// parallel_for nested inside one starts its own threads, as every parallel_for did before the pool.
inline bool& in_pool_job() {
    static thread_local bool v = false;
    return v;
}

template <class B>
void call_body(void* b) {
    (*static_cast<B*>(b))();
}

// Persistent workers for parallel_for. A pose stage runs tens of thousands of short parallel sections (one per
// conjugate-gradient iteration, several per frame in the tracker); starting and joining threads for each cost more
// than many of the sections themselves (SM-N950F, 302-frame scan: 6.5 s of system time in a 68 s pose stage).
// One job at a time: a second thread asking while a job runs gets false and starts its own threads. Workers take
// the caller's CPU affinity for each job (BigCoreScope pins the caller, not them). Never destroyed: idle workers
// wait on the pool's own condition variable until the process ends.
class WorkerPool {
public:
    static WorkerPool& instance() {
        static WorkerPool* p = new WorkerPool;
        return *p;
    }
    // Runs fn(ctx) on up to `extra` workers and on the caller; returns once every worker that entered has left.
    bool run(int extra, void (*fn)(void*), void* ctx) {
        std::unique_lock<std::mutex> job(job_mu_, std::try_to_lock);
        if (!job.owns_lock()) return false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            while (threads_ < extra) {
                std::thread(&WorkerPool::loop, this).detach();
                ++threads_;
            }
#if defined(__linux__)
            have_mask_ = sched_getaffinity(0, sizeof mask_, &mask_) == 0;
#endif
            fn_ = fn;
            ctx_ = ctx;
            want_ = extra;
            taken_ = 0;
            ++gen_;
            gen_seen_.store(gen_, std::memory_order_release);
        }
        cv_.notify_all();
        fn(ctx);
        std::unique_lock<std::mutex> lk(mu_);
        want_ = taken_;  // the caller's pass claimed every index: nobody else needs to enter
        done_.wait(lk, [&] { return running_ == 0; });
        return true;
    }

private:
    void loop() {
        in_pool_job() = true;
        uint64_t seen = 0;
#if defined(__linux__)
        cpu_set_t mine;
        bool have_mine = false;
#endif
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            // Sections come in bursts (one per solver iteration): look for the next one for a moment before
            // sleeping, or the caller has finished it alone by the time a sleeping worker is scheduled again.
            lk.unlock();
            const auto t0 = std::chrono::steady_clock::now();
            while (gen_seen_.load(std::memory_order_acquire) == seen &&
                   std::chrono::steady_clock::now() - t0 < std::chrono::microseconds(200))
                std::this_thread::yield();
            lk.lock();
            cv_.wait(lk, [&] { return gen_ != seen && taken_ < want_; });
            seen = gen_;
            ++taken_;
            ++running_;
            void (*fn)(void*) = fn_;
            void* ctx = ctx_;
#if defined(__linux__)
            const bool set = have_mask_ && (!have_mine || !CPU_EQUAL(&mine, &mask_));
            if (set) {
                mine = mask_;
                have_mine = true;
            }
#endif
            lk.unlock();
#if defined(__linux__)
            if (set) sched_setaffinity(0, sizeof mine, &mine);
#endif
            fn(ctx);
            lk.lock();
            if (--running_ == 0) done_.notify_all();
        }
    }

    std::mutex job_mu_, mu_;
    std::condition_variable cv_, done_;
    int threads_ = 0, want_ = 0, taken_ = 0, running_ = 0;
    uint64_t gen_ = 0;
    std::atomic<uint64_t> gen_seen_{0};  // gen_, readable without the lock
    void (*fn_)(void*) = nullptr;
    void* ctx_ = nullptr;
#if defined(__linux__)
    cpu_set_t mask_;
    bool have_mask_ = false;
#endif
};

inline bool pool_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("HOLOSCAN_CORE_POOL");
        return !(e && e[0] == '0');
    }();
    return on;
}

}  // namespace detail

// One helper thread that runs the tasks posted to it one at a time, in the order posted: CPU work that can proceed
// while the caller waits on something else (the GPU). Order is fixed, so results do not depend on timing. The thread
// inherits the caller's affinity. With HOLOSCAN_CORE_OVERLAP=0 (or overlap = false) post() runs the task at once on
// the caller (the serial schedule, for comparison). Destroying the lane drops tasks not yet started and waits for
// the running one, so it must be declared after everything its tasks touch.
class SerialLane {
public:
    explicit SerialLane(bool overlap = true) {
        if (const char* e = std::getenv("HOLOSCAN_CORE_OVERLAP"))
            if (e[0] == '0') overlap = false;
        if (overlap) th_ = std::thread([this] { loop(); });
    }
    ~SerialLane() {
        if (!th_.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            q_.clear();
        }
        cv_.notify_all();
        th_.join();
    }
    SerialLane(const SerialLane&) = delete;
    SerialLane& operator=(const SerialLane&) = delete;

    bool overlapped() const { return th_.joinable(); }
    void post(std::function<void()> fn) {
        if (!th_.joinable()) {
            fn();
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            q_.push_back(std::move(fn));
        }
        cv_.notify_all();
    }
    // Blocks until every task posted so far has finished.
    void wait() {
        if (!th_.joinable()) return;
        std::unique_lock<std::mutex> lk(mu_);
        idle_.wait(lk, [&] { return q_.empty() && !busy_; });
    }
    double busy_ms() const { return busy_ms_; }  // time spent in tasks; read after wait()

private:
    void loop() {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            cv_.wait(lk, [&] { return stop_ || !q_.empty(); });
            if (stop_) return;
            std::function<void()> fn = std::move(q_.front());
            q_.pop_front();
            busy_ = true;
            lk.unlock();
            const auto t0 = std::chrono::steady_clock::now();
            fn();
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            lk.lock();
            busy_ms_ += ms;
            busy_ = false;
            if (q_.empty()) idle_.notify_all();
        }
    }

    std::thread th_;
    std::mutex mu_;
    std::condition_variable cv_, idle_;
    std::deque<std::function<void()>> q_;
    bool stop_ = false, busy_ = false;
    double busy_ms_ = 0;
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
    if (detail::pool_enabled() && !detail::in_pool_job()) {
        using Body = decltype(body);
        detail::in_pool_job() = true;
        const bool ran = detail::WorkerPool::instance().run(workers - 1, &detail::call_body<Body>, &body);
        detail::in_pool_job() = false;
        if (ran) return;
    }
    std::vector<std::thread> th;
    th.reserve(workers - 1);
    for (int t = 0; t + 1 < workers; ++t) th.emplace_back(body);
    body();
    for (auto& t : th) t.join();
}

}  // namespace holoscan_core
