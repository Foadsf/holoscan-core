// Tests for the parallel numerics: the blocked, multi-threaded skyline Cholesky must equal the plain row loop bit
// for bit (results may not depend on the thread count), and the fast-core choice must match known CPU layouts.
// Negative control --reorder: a reference that sums in a different order must NOT match exactly, which shows the
// equality check can see summation-order changes.
// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

#include "../src/parallel.hpp"
#include "check.hpp"
#include "holoscan_core/linalg.hpp"

using namespace holoscan_core;

namespace {

// the plain row loop the blocked factor must reproduce
bool reference_factor(std::vector<std::vector<double>>* rows, const std::vector<int>& first, bool reorder) {
    const int n = static_cast<int>(first.size());
    for (int i = 0; i < n; ++i) {
        std::vector<double>& Li = (*rows)[i];
        for (int j = first[i]; j <= i; ++j) {
            const std::vector<double>& Lj = (*rows)[j];
            const int k0 = std::max(first[i], first[j]);
            double s = Li[j - first[i]];
            if (!reorder) {
                for (int k = k0; k < j; ++k) s -= Li[k - first[i]] * Lj[k - first[j]];
            } else {
                for (int k = j - 1; k >= k0; --k) s -= Li[k - first[i]] * Lj[k - first[j]];
            }
            if (j < i) Li[j - first[i]] = s / Lj[j - first[j]];
            else if (s > 0) Li[i - first[i]] = std::sqrt(s);
            else return false;
        }
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const bool reorder = check::has_flag(argc, argv, "--reorder");
    // a random SPD matrix with a ragged envelope and a dense border (like the VI-BA system), n spanning many blocks
    const int n = 301;
    std::vector<int> first(n);
    uint64_t st = 12345;
    auto rnd = [&] {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        return static_cast<double>(st % 1000003) / 1000003.0;
    };
    for (int i = 0; i < n; ++i) first[i] = i >= n - 20 ? 0 : std::max(0, i - 1 - static_cast<int>(rnd() * 90));
    Skyline S;
    S.init(first);
    std::vector<std::vector<double>> ref(n);
    for (int i = 0; i < n; ++i) {
        ref[i].assign(i - first[i] + 1, 0.0);
        for (int j = first[i]; j < i; ++j) {
            const double v = rnd() - 0.5;
            S.add(i, j, v);
            ref[i][j - first[i]] = v;
        }
        S.add(i, i, 2.0 * n);  // diagonally dominant
        ref[i][i - first[i]] = 2.0 * n;
    }
    CHECK(S.factor());
    CHECK(reference_factor(&ref, first, reorder));
    size_t differ = 0;
    for (int i = 0; i < n; ++i)
        for (int j = first[i]; j <= i; ++j)
            if (S.get(i, j) != ref[i][j - first[i]]) ++differ;
    std::printf("blocked factor vs row loop: %zu of %zu entries differ (workers %d)\n", differ, S.storage(), worker_count());
    CHECK(differ == 0);

    // fast-core choice
    const std::vector<long> note8 = {1690000, 1690000, 1690000, 1690000, 2314000, 2314000, 2314000, 2314000};
    CHECK((pick_fast_cores(note8, false) == std::vector<int>{4, 5, 6, 7}));
    const std::vector<long> tri = {1800000, 1800000, 1800000, 1800000, 2420000, 2420000, 2420000, 2840000};
    CHECK((pick_fast_cores(tri, false) == std::vector<int>{4, 5, 6, 7}));
    CHECK(pick_fast_cores(std::vector<long>(8, 2000000), false).empty());  // homogeneous
    const std::vector<long> two_big = {1800000, 1800000, 1800000, 1800000, 1800000, 1800000, 2800000, 2800000};
    CHECK(pick_fast_cores(two_big, false).empty());  // only 2 would remain
    const std::vector<long> cap_close = {900, 900, 900, 900, 1024, 1024, 1024, 1024};
    CHECK(pick_fast_cores(cap_close, true).empty());  // capacities within 80 %: alike
    const std::vector<long> cap_far = {380, 380, 380, 380, 1024, 1024, 1024, 1024};
    CHECK((pick_fast_cores(cap_far, true) == std::vector<int>{4, 5, 6, 7}));
    CHECK(pick_fast_cores({1690000, 0, 2314000, 2314000, 2314000, 2314000}, false).empty());  // unknown core
    // The worker pool: every index runs exactly once, also in thousands of short sections in a row, when sections
    // are nested (the inner one starts its own threads) and when two threads ask at once (one gets the pool).
    {
        std::vector<int> hits(1000, 0);
        for (int rep = 0; rep < 2000; ++rep)
            parallel_for(static_cast<int>(hits.size()), [&](int i) { ++hits[i]; }, 16);
        bool once = true;
        for (int h : hits) once = once && h == 2000;
        CHECK(once);
        std::vector<int> nested(64 * 64, 0);
        parallel_for(64, [&](int i) { parallel_for(64, [&](int j) { ++nested[64 * i + j]; }); });
        once = true;
        for (int h : nested) once = once && h == 1;
        CHECK(once);
        std::vector<int> a(5000, 0), b(5000, 0);
        auto many = [](std::vector<int>* v) {
            for (int rep = 0; rep < 300; ++rep)
                parallel_for(static_cast<int>(v->size()), [&](int i) { ++(*v)[i]; }, 8);
        };
        std::thread other(many, &b);
        many(&a);
        other.join();
        once = true;
        for (size_t i = 0; i < a.size(); ++i) once = once && a[i] == 300 && b[i] == 300;
        CHECK(once);
    }
    return check::finish("test_parallel");
}
