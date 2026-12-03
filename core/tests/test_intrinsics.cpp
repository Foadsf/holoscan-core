// Intrinsics resolution: a stream whose aspect differs from the rig profile's frame is centre-cropped (Camera2
// SCALER_CROP_REGION rule). Measured on the physical SM-N950F: 1280x720 corners map onto the same pose's 1440x1080
// stream by this rule with 0.24 px RMS. Mirrors python/tests/test_intrinsics_crop.py.
// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <string>

#include "check.hpp"
#include "holoscan_core/recon.hpp"

using namespace holoscan_core;

static bool near(double a, double b, double tol = 1e-9) { return std::fabs(a - b) < tol; }

int main(int argc, char** argv) {
    const bool stretch = check::has_flag(argc, argv, "--stretch");  // negative control: old width-only scaling
    const Json prof = Json::parse(
        "{\"name\":\"p\",\"cameras\":{\"0\":{\"width\":1440,\"height\":1080,\"fx\":1136.5,\"fy\":1136.5,"
        "\"cx\":719.5,\"cy\":539.5}}}");
    const Json none = Json::parse("{}");

    double ox, oy, s;
    center_crop(1440, 1080, 1280, 720, &ox, &oy, &s);
    CHECK(near(ox, 0) && near(oy, 135) && near(s, 1280.0 / 1440));
    center_crop(1440, 1080, 1080, 1080, &ox, &oy, &s);
    CHECK(near(ox, 180) && near(oy, 0) && near(s, 1));

    const int sizes[][2] = {{1280, 720}, {1920, 1080}, {640, 360}, {1080, 1080}, {720, 1280}, {640, 480}};
    for (const auto& wh : sizes) {
        FrameHeaderV1 h{};
        h.width = wh[0];
        h.height = wh[1];
        Intrinsics full, k;
        std::string err;
        FrameHeaderV1 h0{};
        h0.width = 1440;
        h0.height = 1080;
        CHECK(resolve_intrinsics(h0, none, "0", prof, &full, &err));
        CHECK(resolve_intrinsics(h, none, "0", prof, &k, &err));
        center_crop(1440, 1080, wh[0], wh[1], &ox, &oy, &s);
        if (stretch) {  // what 0.3.0 would have needed: same scale on both axes from the width alone
            oy = ox = 0;
            s = wh[0] / 1440.0;
        }
        // a 3D point projects to the same place as projecting with the profile, cropping, and rescaling
        bool same = true;
        for (int i = 0; i < 50; ++i) {
            const double X = -0.9 + 0.037 * i, Y = 0.6 - 0.023 * i, Z = 2.0 + 0.04 * i;
            const double uf = full.fx * X / Z + full.cx, vf = full.fy * Y / Z + full.cy;
            const double u = k.fx * X / Z + k.cx, v = k.fy * Y / Z + k.cy;
            same &= near(u, (uf - ox + 0.5) * s - 0.5, 1e-6) && near(v, (vf - oy + 0.5) * s - 0.5, 1e-6);
        }
        CHECK(same);
        CHECK(near(k.cx, (wh[0] - 1) / 2.0) && near(k.cy, (wh[1] - 1) / 2.0));
    }

    // spec-sheet fallback: 16:9 spans the 4:3 sensor's width, 1:1 its height
    const Json dev = Json::parse("{\"cameras\":{\"0\":{\"focal_lengths_mm\":[4.0],\"physical_size_mm\":[5.6,4.2]}}}");
    FrameHeaderV1 h{};
    Intrinsics k;
    std::string err;
    h.width = 1280;
    h.height = 720;
    CHECK(resolve_intrinsics(h, dev, "0", none, &k, &err) && near(k.fx, 4.0 / 5.6 * 1280, 1e-9));
    h.width = h.height = 1080;
    CHECK(resolve_intrinsics(h, dev, "0", none, &k, &err) && near(k.fx, 4.0 / 4.2 * 1080, 1e-9));
    // focus breathing (thin lens): no change at the calibration focus; nearer focus, longer image distance, larger fx.
    // Hand value: f 4.3 mm, 2.5 D -> 3.6344 D: (1 - 0.0043 * 2.5) / (1 - 0.0043 * 3.6344) = 1.0049554
    CHECK(near(focus_breathing_scale(4.3, 2.5, 2.5, 0.824), 1.0));
    CHECK(near(focus_breathing_scale(4.3, 2.5, 3.6344, 0.0), 1.0049554, 1e-6));
    CHECK(focus_breathing_scale(4.3, 2.5, 1.5, 0.824) < 1.0);
    return check::finish("test_intrinsics");
}
