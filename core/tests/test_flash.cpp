// SPDX-License-Identifier: Apache-2.0
// prepare_flash: an interleaved capture (lit = header bit 0) loses its lit frames to cap.lit_frames and the frame after
// each to cap.spill_frames, in order; a
// capture whose session.json does not say interleave (a torch toggled mid-scan, a continuous torch lit late) keeps
// every frame. Negative control (--fired-bit): mark the lit frames with bit 4
// (FLASH_STATE fired) instead of bit 0; the split must then not happen and the test fails.
#include <cstdio>
#include <cstring>
#include <string>

#include "holoscan_core/recon.hpp"

using namespace holoscan_core;

static int fails = 0;
#define CHECK(c)                                                         \
    do {                                                                 \
        if (!(c)) {                                                      \
            std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); \
            ++fails;                                                     \
        }                                                                \
    } while (0)

static Json session_flash(const char* mode, int period) {
    return Json::parse(std::string("{\"controls\": {\"flash\": {\"mode\": \"") + mode + "\", \"period\": " +
                       std::to_string(period) + "}}}");
}

static CaptureFile make(int n, int period, uint32_t lit_bit) {
    CaptureFile c;
    c.session = session_flash("interleave", period);
    for (int i = 0; i < n; ++i) {
        CaptureFrame f;
        f.camera_id = "0";
        f.header.t_sensor_ns = 1000000000LL + i * 33333333LL;
        f.header.frame_number = i;
        f.header.flags = kFlagAeLocked | ((period > 0 && i % period == 0) ? lit_bit : 0u);
        c.frames.push_back(f);
    }
    return c;
}

int main(int argc, char** argv) {
    const bool neg = argc > 2 && std::strcmp(argv[2], "--fired-bit") == 0;
    const uint32_t bit = neg ? kFlagFlashFired : kFlagTorch;
    {  // 1 lit in 3
        CaptureFile c = make(30, 3, bit);
        std::string js;
        CHECK(prepare_flash(&c, &js));
        CHECK(c.lit_frames.size() == 10);
        CHECK(c.spill_frames.size() == 10);  // the frame after each lit one: its top rows are lit
        CHECK(c.frames.size() == 10);
        for (size_t i = 0; i < c.frames.size(); ++i) CHECK(c.frames[i].header.frame_number == static_cast<int64_t>(3 * i + 2));
        CHECK(js.find("\"period_median\": 3") != std::string::npos);
        CHECK(js.find("\"irregular_gaps\": 0") != std::string::npos);
        for (const auto& f : c.frames) CHECK((f.header.flags & kFlagTorch) == 0);
        for (size_t i = 1; i < c.frames.size(); ++i) CHECK(c.frames[i].header.t_sensor_ns > c.frames[i - 1].header.t_sensor_ns);
        for (size_t i = 0; i < c.lit_frames.size(); ++i) CHECK(c.lit_frames[i].header.frame_number == static_cast<int64_t>(3 * i));
    }
    {  // the recorded period disagrees with the flags: still split, but reported
        CaptureFile c = make(30, 3, bit);
        c.session = session_flash("interleave", 4);
        std::string js;
        CHECK(prepare_flash(&c, &js));
        CHECK(js.find("\"period_matches\": false") != std::string::npos);
        CHECK(js.find("\"irregular_gaps\": 9") != std::string::npos);
    }
    {  // the same 1-in-3 flags without an interleave session (no controls.flash): every frame stays
        CaptureFile c = make(30, 3, kFlagTorch);
        c.session = Json::parse("{}");
        std::string js;
        CHECK(!prepare_flash(&c, &js));
        CHECK(js.empty() && c.frames.size() == 30 && c.lit_frames.empty() && c.spill_frames.empty());
    }
    {  // torch toggled from the HUD mid-scan (mode "torch"): an unlit block then a lit block, every frame stays
        CaptureFile c = make(30, 0, kFlagTorch);
        c.session = session_flash("torch", 0);
        for (int i = 10; i < 30; ++i) c.frames[i].header.flags |= kFlagTorch;
        std::string js;
        CHECK(!prepare_flash(&c, &js));
        CHECK(c.frames.size() == 30 && c.lit_frames.empty() && c.spill_frames.empty());
    }
    {  // continuous torch whose first frames the HAL lit late: every frame stays
        CaptureFile c = make(30, 1, kFlagTorch);
        c.session = session_flash("torch", 0);
        for (int i = 0; i < 3; ++i) c.frames[i].header.flags &= ~kFlagTorch;
        std::string js;
        CHECK(!prepare_flash(&c, &js));
        CHECK(c.frames.size() == 30 && c.lit_frames.empty());
    }
    {  // continuous torch: every frame lit, nothing moves
        CaptureFile c = make(12, 1, kFlagTorch);
        std::string js = "x";
        CHECK(!prepare_flash(&c, &js));
        CHECK(js.empty());
        CHECK(c.frames.size() == 12 && c.lit_frames.empty());
    }
    {  // flash off
        CaptureFile c = make(12, 0, kFlagTorch);
        std::string js;
        CHECK(!prepare_flash(&c, &js));
        CHECK(c.frames.size() == 12 && c.lit_frames.empty());
    }
    std::printf("test_flash: %d failures\n", fails);
    return fails ? 1 : 0;
}
