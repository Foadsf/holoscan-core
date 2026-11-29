// holoscan-core (internal): a minimal parallel-for over independent indices. Each index writes only its own
// outputs, so results do not depend on the thread count. HOLOSCAN_CORE_THREADS (env) caps the workers.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <thread>
#include <vector>

namespace holoscan_core {

inline int worker_count() {
    static const int n = [] {
        int hw = static_cast<int>(std::thread::hardware_concurrency());
        if (hw <= 0) hw = 1;
        if (const char* e = std::getenv("HOLOSCAN_CORE_THREADS")) {
            const int v = std::atoi(e);
            if (v > 0) hw = std::min(hw, v);
        }
        return hw;
    }();
    return n;
}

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
