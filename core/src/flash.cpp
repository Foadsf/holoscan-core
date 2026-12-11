// SPDX-License-Identifier: Apache-2.0
// Flash interleave (app: FlashPlan; docs/studies/flash.md): the lit frames of an interleaved scan leave the stream the
// pose and dense stages see, so tracking, the VI-BA and the plane sweep run on frames of constant lighting.
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "checked.hpp"
#include "holoscan_core/recon.hpp"

namespace holoscan_core {

bool prepare_flash(CaptureFile* cap, std::string* json, const ReconLog& log) {
    json->clear();
    cap->lit_frames.clear();
    size_t n_lit = 0;
    for (const auto& f : cap->frames) n_lit += (f.header.flags & kFlagTorch) != 0;
    cap->spill_frames.clear();
    // The capture says whether it is interleaved (session.json controls.flash, written by the app and the twin). The
    // frame flags alone cannot: a torch toggled from the HUD mid-scan, or a HAL that lights the first frames of a
    // continuous-torch scan late, also mixes lit and unlit frames, and those scans must keep every frame.
    const Json& fl = cap->session["controls"]["flash"];
    if (!fl.is_object() || fl["mode"].str() != "interleave") return false;
    // CO-12: static_cast<int> of an unbounded/non-finite JSON double is UB.
    const int period_recorded = finite_clamped_int(fl["period"].num(0), 0, 1000000, 0);
    if (n_lit == 0 || n_lit == cap->frames.size()) return false;
    // The HAL switches the LED part-way through a lit frame's readout and off at the same point of the next frame
    // (SM-N950F: about 6 ms after the frame starts, docs/studies/flash.md), so the frame after a lit one has lit top
    // rows: it goes to cap->spill_frames, not to the clean stream.
    std::vector<CaptureFrame> unlit;
    unlit.reserve(cap->frames.size() - n_lit);
    cap->lit_frames.reserve(n_lit);
    size_t fired_unlit = 0;
    std::vector<int> gaps;  // frames between consecutive lit frames (the burst period)
    long last = -1, k = 0;
    bool after_lit = false;
    for (auto& f : cap->frames) {
        const bool lit = (f.header.flags & kFlagTorch) != 0;
        if (lit) {
            if (last >= 0) gaps.push_back(static_cast<int>(k - last));
            last = k;
            cap->lit_frames.push_back(f);
        } else if (after_lit) {
            cap->spill_frames.push_back(f);
        } else {
            fired_unlit += (f.header.flags & kFlagFlashFired) != 0;
            unlit.push_back(f);
        }
        after_lit = lit;
        ++k;
    }
    cap->frames.swap(unlit);
    std::sort(gaps.begin(), gaps.end());
    const int period = gaps.empty() ? 0 : gaps[gaps.size() / 2];
    // consistency report only: lit frames whose gap differs from the recorded period (dropped frames, a stray flag)
    const int irregular = static_cast<int>(
        std::count_if(gaps.begin(), gaps.end(), [&](int g) { return g != period_recorded; }));
    *json = "{\"lit_frames\": " + std::to_string(n_lit) + ", \"spill_frames\": " +
            std::to_string(cap->spill_frames.size()) + ", \"unlit_frames\": " + std::to_string(cap->frames.size()) +
            ", \"period_recorded\": " + std::to_string(period_recorded) + ", \"period_median\": " +
            std::to_string(period) + ", \"irregular_gaps\": " + std::to_string(irregular) +
            ", \"period_matches\": " + std::string(period == period_recorded ? "true" : "false") +
            ", \"fired_on_unlit\": " + std::to_string(fired_unlit) +
            ", \"pose_and_dense\": \"clean unlit frames only\"}";
    if (log) {
        log("flash: interleaved capture, " + std::to_string(n_lit) + " lit frames set aside (1 in " +
            std::to_string(period) + ") and the " + std::to_string(cap->spill_frames.size()) +
            " frames after them set aside; poses and depth from the " + std::to_string(cap->frames.size()) +
            " clean unlit frames");
    }
    return true;
}

}  // namespace holoscan_core
