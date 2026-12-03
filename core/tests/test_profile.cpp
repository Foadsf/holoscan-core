// CAP-22 processing profile (processing_profile / apply_processing_profile): tier from the total RAM, plane-sweep
// budget 1/8 of it (96 depths at 1280x720 on the SM-N950F's 5377 MB, as before), lowered to half the free memory
// only when less than twice the budget is free, and an explicit budget left alone.
// Negative control --ram-share: the oracle with the old rule (0.4 x free memory) must NOT match, which shows the
// test sees whether the budget follows the total or the free memory.
// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <cstdio>
#include <string>

#include "check.hpp"
#include "holoscan_core/json.hpp"
#include "holoscan_core/recon.hpp"

using namespace holoscan_core;

int main(int argc, char** argv) {
    const bool old_rule = check::has_flag(argc, argv, "--ram-share");
    auto oracle = [&](double total, double avail) { return old_rule ? 0.4 * avail : total / 8.0; };

    // SM-N950F: 5377 MB total; the budget must not depend on how much happens to be free (1700 vs 2400 MB)
    const ProcessingProfile a = processing_profile(5377, 1700), b = processing_profile(5377, 2400);
    CHECK(a.name == "full" && a.budget_mb == 2400 && !a.memory_limited && a.threads >= 1);
    CHECK(std::fabs(a.depth_budget_mb - oracle(5377, 1700)) < 1e-9);
    CHECK(std::fabs(b.depth_budget_mb - oracle(5377, 2400)) < 1e-9);
    // 96 labels at 1280x720 fit (the dense stage's rule: width x height x depths x 7 bytes)
    CHECK(static_cast<int>(a.depth_budget_mb * 1048576.0 / (1280.0 * 720 * 7)) >= 96);

    CHECK(processing_profile(3700, 3000).name == "balanced" && processing_profile(3700, 3000).budget_mb == 1200);
    CHECK(processing_profile(1900, 1500).name == "light" && processing_profile(1900, 1500).budget_mb == 512);

    // short of memory: half of what is free, and flagged
    const ProcessingProfile c = processing_profile(5377, 1000);
    CHECK(c.memory_limited && std::fabs(c.depth_budget_mb - 500) < 1e-9);

    // unknown RAM: nothing applied
    ReconOptions o;
    const ProcessingProfile n = apply_processing_profile(&o, 0, 0);
    CHECK(n.name == "none" && o.mem_budget_bytes == 0);
    CHECK(Json::parse(o.processing_json)["name"].str() == "none");

    // applied: the budget in bytes and the summary; an explicit budget wins
    ReconOptions p;
    apply_processing_profile(&p, 5377, 1700);
    CHECK(std::fabs(p.mem_budget_bytes - 5377 / 8.0 * 1048576.0) < 1.0);
    const Json j = Json::parse(p.processing_json);
    CHECK(j["name"].str() == "full" && std::fabs(j["depth_budget_mb"].num() - 672.125) < 1e-6);
    ReconOptions q;
    q.mem_budget_bytes = 123.0;
    apply_processing_profile(&q, 5377, 1700);
    CHECK(q.mem_budget_bytes == 123.0);

    std::printf("  SM-N950F: %s, sweep budget %.1f MB (1700 MB free) / %.1f MB (2400 MB free)\n", a.name.c_str(),
                a.depth_budget_mb, b.depth_budget_mb);
    return check::finish("test_profile");
}
