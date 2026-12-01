// reconstruct_dense on a synthetic capture with known poses (7 views translating in front of a plane at 0.5 m).
// A plane with a textured patch must give a mesh. A textureless one (every depth masked, so nothing is fused; the CI emulator's
// virtual scene ends the same way) must fail with "dense: empty mesh" and write no exports, instead of returning an
// empty mesh as success.
// --textured-as-empty hands the textured capture to the empty-mesh expectation: the run must fail (negative control).
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "check.hpp"
#include "holoscan_core/recon.hpp"
#include "synth.hpp"

using namespace holoscan_core;

namespace {

constexpr int kN = 7, kW = 160, kH = 120;
constexpr double kF = 150.0, kCx = 79.5, kCy = 59.5, kDepth = 0.5, kStep = 0.025;  // 5 % baseline per frame

struct Scene {
    std::vector<std::vector<uint8_t>> images;
    CaptureFile cap;
    PoseEstimate pr;
};

void make_scene(bool textured, Scene* s) {
    std::vector<int64_t> tg;
    for (int k = 0; k <= 80; ++k) tg.push_back(static_cast<int64_t>(k) * 5000000);  // 0 .. 400 ms, no rotation
    s->pr.gyro = GyroIntegrator(tg, std::vector<V3>(tg.size(), v3(0, 0, 0)));
    s->pr.K.fx = s->pr.K.fy = kF;
    s->pr.K.cx = kCx;
    s->pr.K.cy = kCy;
    s->pr.timing.height = kH;
    s->images.resize(kN);
    for (int i = 0; i < kN; ++i) {
        const double cx_w = (i - kN / 2) * kStep;
        std::vector<uint8_t>& img = s->images[i];
        img.assign(static_cast<size_t>(kW) * kH, 128);
        if (textured)
            for (int y = 0; y < kH; ++y)
                for (int x = 0; x < kW; ++x) {
                    const double X = cx_w + kDepth * (x - kCx) / kF, Y = kDepth * (y - kCy) / kF;
                    // a textured 24 x 20 cm patch on a uniform background: the texture mask takes its noise level
                    // from the flattest blocks, so an image textured everywhere would be masked completely
                    if (std::fabs(X) > 0.12 || std::fabs(Y) > 0.10) continue;
                    const double v = synth::texture(0.5 * X, 0.5 * Y);  // 4 mm grid: above one pixel (3.3 mm)
                    img[static_cast<size_t>(y) * kW + x] = static_cast<uint8_t>(std::min(255.0, std::max(0.0, v)));
                }
        CaptureFrame f;
        f.camera_id = "0";
        f.header.width = kW;
        f.header.height = kH;
        f.header.row_stride = kW;
        f.header.payload_bytes = kW * kH;
        f.header.t_sensor_ns = 20000000 + static_cast<int64_t>(i) * 33000000;
        f.header.frame_number = i;
        f.pixels = img.data();
        s->cap.frames.push_back(f);
        s->pr.timing.t_sensor_ns.push_back(f.header.t_sensor_ns);
        s->pr.timing.exposure_s.push_back(0.0);
        s->pr.timing.skew_s.push_back(0.0);  // global shutter: every row has the frame's pose
        s->pr.anchor_ns.push_back(f.header.t_sensor_ns);
        s->pr.R_wc.push_back(eye3());
        s->pr.p_wc.push_back(v3(cx_w, 0, 0));
    }
    for (int j = -2; j <= 2; ++j)  // sparse points on the plane: the depth range of every view
        for (int i = -2; i <= 2; ++i) s->pr.points_w.push_back(v3(0.03 * i, 0.03 * j, kDepth));
}

struct Result {
    bool ok = false;
    std::string dense_json, error;
    Mesh mesh;
    bool mesh_ply = false;
};

Result run(bool textured, const std::filesystem::path& dir) {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    Scene s;
    make_scene(textured, &s);
    ReconOptions opt;
    opt.num_depths = 64;
    Result r;
    r.ok = reconstruct_dense(s.cap, s.pr, dir.string(), opt, &r.dense_json, &r.mesh, &r.error);
    r.mesh_ply = std::filesystem::exists(dir / "mesh.ply");
    return r;
}

}  // namespace

int main(int argc, char** argv) {
    const std::filesystem::path base = argc > 1 && argv[1][0] != '-' ? argv[1] : ".";
    const bool control = check::has_flag(argc, argv, "--textured-as-empty");

    const Result tex = run(true, base / "dense_empty_textured");
    const double faces = tex.ok ? Json::parse(tex.dense_json)["mesh_faces"].num() : 0.0;
    std::printf("  textured: ok %d, faces %.0f, error '%s'\n", tex.ok, faces, tex.error.c_str());
    CHECK(tex.ok);
    CHECK(tex.error.empty());
    CHECK(faces > 500);
    CHECK(tex.mesh.faces.size() / 3 == static_cast<size_t>(faces));
    CHECK(tex.mesh_ply);

    const Result flat = run(control, base / "dense_empty_flat");
    std::printf("  %s: ok %d, faces %zu, error '%s'\n", control ? "textured (control)" : "textureless", flat.ok,
                flat.mesh.faces.size() / 3, flat.error.c_str());
    CHECK(!flat.ok);
    CHECK(flat.error.rfind("dense: empty mesh", 0) == 0);
    CHECK(flat.dense_json.empty());
    CHECK(flat.mesh.faces.empty());
    CHECK(!flat.mesh_ply);
    return check::finish("test_dense_empty");
}
