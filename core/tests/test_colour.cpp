// Mesh colour from YCbCr keyframes. Scene: a red/blue checkerboard plane with a green sphere in front of it, seen by
// rolling-shutter views; each view is rendered, encoded the way the phone stores it (JFIF Y at full resolution, CbCr
// box-averaged over 4 x 4 pixels), meshed with the TSDF from its exact depth, then coloured by colour_mesh.
// Oracles: YCbCr round trips; vertex colours within a few levels of the analytic surface colour (median) with few
// gross errors; luma-only frames give grey vertices at the right level; a vertex hidden behind the sphere in some
// views must not pick up its green (the --no-visibility negative control must fail). --write-hash / --check-hash
// compare the colours of two runs (ctest runs one with HOLOSCAN_CORE_THREADS=1): thread-count invariance.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "check.hpp"
#include "holoscan_core/colour.hpp"
#include "holoscan_core/recon.hpp"
#include "synth.hpp"

using namespace holoscan_core;

namespace {

const double kPlaneZ = 0.7, kSph[3] = {0.0, 0.0, 0.5}, kSphR = 0.08, kSquare = 0.06;

void surface_rgb(const double X[3], bool sphere, double rgb[3]) {  // sRGB codes
    if (sphere) {
        rgb[0] = 40, rgb[1] = 200, rgb[2] = 60;
        return;
    }
    const long a = static_cast<long>(std::floor(X[0] / kSquare)), b = static_cast<long>(std::floor(X[1] / kSquare));
    if ((a + b) & 1) rgb[0] = 210, rgb[1] = 40, rgb[2] = 40;
    else rgb[0] = 40, rgb[1] = 60, rgb[2] = 210;
}

// JFIF forward transform (ITU-T T.871), written independently of colour.cpp's inverse.
void rgb_to_jfif(const double c[3], double* y, double* cb, double* cr) {
    *y = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
    *cb = 128.0 - 0.168736 * c[0] - 0.331264 * c[1] + 0.5 * c[2];
    *cr = 128.0 + 0.5 * c[0] - 0.418688 * c[1] - 0.081312 * c[2];
}

uint8_t u8(double v) { return static_cast<uint8_t>(std::min(255.0, std::max(0.0, std::round(v)))); }

struct Frame {
    synth::View v;
    std::vector<uint8_t> y, cbcr;
};

// Ray from row pose: nearest hit of sphere or plane; returns t along R (xc, yc, 1) (z-depth) or -1.
double hit(const double C[3], const double d[3], bool* sphere) {
    double best = -1;
    const double oc[3] = {C[0] - kSph[0], C[1] - kSph[1], C[2] - kSph[2]};
    const double A = d[0] * d[0] + d[1] * d[1] + d[2] * d[2], B = 2 * (d[0] * oc[0] + d[1] * oc[1] + d[2] * oc[2]);
    const double Cc = oc[0] * oc[0] + oc[1] * oc[1] + oc[2] * oc[2] - kSphR * kSphR, disc = B * B - 4 * A * Cc;
    if (disc >= 0) {
        const double t = (-B - std::sqrt(disc)) / (2 * A);
        if (t > 0) best = t, *sphere = true;
    }
    if (std::fabs(d[2]) > 1e-9) {
        const double t = (kPlaneZ - C[2]) / d[2];
        if (t > 0 && (best < 0 || t < best)) best = t, *sphere = false;
    }
    return best;
}

Frame render(const double p[3], double rs_mm_per_row) {
    Frame fr;
    synth::View& v = fr.v;
    // 640 x 480: a chroma sample covers ~4.7 mm of the plane, about one voxel (on the phone it is finer than a voxel)
    v = synth::View{640, 480, 600.0, 319.5, 239.5, {}, {}, {}, {}};
    v.R.resize(9 * v.h);
    v.C.resize(3 * v.h);
    const double target[3] = {0.0, 0.0, 0.62};
    for (int r = 0; r < v.h; ++r) {
        synth::look_at(p, target, &v.R[9 * r]);
        v.C[3 * r] = p[0] + 1e-3 * rs_mm_per_row * r;  // camera drifts sideways during readout
        v.C[3 * r + 1] = p[1];
        v.C[3 * r + 2] = p[2];
    }
    v.depth.assign(static_cast<size_t>(v.w) * v.h, 0.f);
    fr.y.assign(static_cast<size_t>(v.w) * v.h, 0);
    std::vector<double> cb(fr.y.size()), cr(fr.y.size());
    for (int y = 0; y < v.h; ++y)
        for (int x = 0; x < v.w; ++x) {
            const double* R = &v.R[9 * y];
            const double* C = &v.C[3 * y];
            const double xc = (x - v.cx) / v.f, yc = (y - v.cy) / v.f;
            double d[3];
            for (int i = 0; i < 3; ++i) d[i] = R[3 * i] * xc + R[3 * i + 1] * yc + R[3 * i + 2];
            bool sph = false;
            const double t = hit(C, d, &sph);
            const size_t k = static_cast<size_t>(y) * v.w + x;
            double rgb[3] = {0, 0, 0};
            if (t > 0) {
                const double X[3] = {C[0] + t * d[0], C[1] + t * d[1], C[2] + t * d[2]};
                surface_rgb(X, sph, rgb);
                v.depth[k] = static_cast<float>(t);
            }
            double yy;
            rgb_to_jfif(rgb, &yy, &cb[k], &cr[k]);
            fr.y[k] = u8(yy);
        }
    const int s = 4, cw = (v.w + s - 1) / s, ch = (v.h + s - 1) / s;  // the app's 4x4 box average
    fr.cbcr.assign(2 * static_cast<size_t>(cw) * ch, 128);
    for (int j = 0; j < ch; ++j)
        for (int i = 0; i < cw; ++i) {
            double sb = 0, sr = 0;
            int n = 0;
            for (int y = j * s; y < std::min(v.h, j * s + s); ++y)
                for (int x = i * s; x < std::min(v.w, i * s + s); ++x, ++n) {
                    sb += cb[static_cast<size_t>(y) * v.w + x];
                    sr += cr[static_cast<size_t>(y) * v.w + x];
                }
            fr.cbcr[2 * (static_cast<size_t>(j) * cw + i)] = u8(sb / n);
            fr.cbcr[2 * (static_cast<size_t>(j) * cw + i) + 1] = u8(sr / n);
        }
    return fr;
}

ColourSource source(const Frame& f, bool chroma) {
    ColourSource s;
    s.view = f.v.rpv();
    s.luma = f.y.data();
    s.luma_stride = f.v.w;
    if (chroma) {
        s.chroma.cbcr = f.cbcr.data();
        s.chroma.w = (f.v.w + 3) / 4;
        s.chroma.h = (f.v.h + 3) / 4;
        s.chroma.sub = 4;
        s.chroma.encoding = kEncJfif;
    }
    return s;
}

double pct(std::vector<double> v, double q) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, static_cast<size_t>(q * (v.size() - 1)))];
}

}  // namespace

int main(int argc, char** argv) {
    // 1. conversions: JFIF round trip on a colour grid; BT.709 limited black/white/red; sRGB transfer inverse
    double worst = 0;
    for (int r = 0; r < 256; r += 15)
        for (int g = 0; g < 256; g += 15)
            for (int b = 0; b < 256; b += 15) {
                const double c[3] = {double(r), double(g), double(b)};
                double y, cb, cr, o[3];
                rgb_to_jfif(c, &y, &cb, &cr);
                ycbcr_to_rgb(y, cb, cr, kEncJfif, o);
                for (int k = 0; k < 3; ++k) worst = std::max(worst, std::fabs(255.0 * o[k] - c[k]));
            }
    std::printf("  JFIF round trip worst %.4f levels\n", worst);
    CHECK(worst < 0.01);
    double o[3];
    ycbcr_to_rgb(16, 128, 128, kEncBt709Limited, o);
    CHECK(o[0] < 1e-9 && o[1] < 1e-9 && o[2] < 1e-9);
    ycbcr_to_rgb(235, 128, 128, kEncBt709Limited, o);
    CHECK(std::fabs(o[0] - 1) < 1e-9 && std::fabs(o[1] - 1) < 1e-9 && std::fabs(o[2] - 1) < 1e-9);
    ycbcr_to_rgb(63.0, 102.0, 240.0, kEncBt709Limited, o);  // BT.709 limited 100 % red: (63, 102, 240)
    CHECK(o[0] > 0.99 && o[1] < 0.02 && o[2] < 0.02);
    for (int k = 0; k < 256; ++k) CHECK(std::lround(255.0 * linear_to_srgb(srgb_to_linear(k / 255.0))) == k);

    // 2. scene
    const bool no_vis = check::has_flag(argc, argv, "--no-visibility");
    const double voxel = 0.004;
    TsdfVolume vol(voxel, 3 * voxel);
    std::vector<Frame> frames;
    for (int k = 0; k < 8; ++k) {
        const double a = 2 * 3.14159265358979323846 * k / 8;
        const double p[3] = {0.22 * std::cos(a), 0.16 * std::sin(a), 0.02 * (k % 3)};
        frames.push_back(render(p, 0.02 * (k % 2 ? 1 : -1)));
        vol.integrate(frames.back().v.rpv(), frames.back().v.depth.data(), 1, 2.0f);
    }
    Mesh mesh = vol.extract(2.0f);
    const size_t nv = mesh.vertices.size() / 3;
    std::printf("  mesh %zu vertices, %zu faces\n", nv, mesh.faces.size() / 3);
    CHECK(nv > 20000);
    ColourOptions opt;
    opt.voxel = voxel;
    opt.visibility = !no_vis;
    std::vector<ColourSource> src;
    for (const Frame& f : frames) src.push_back(source(f, true));
    ColourStats st;
    colour_mesh(&mesh, src, opt, &st);
    CHECK(mesh.colors.size() == 3 * nv);
    // Stored chroma is one sample per 4 x 4 pixels, so colour edges are blended over about one sample on each side:
    // checker vertices within two chroma footprints of a square edge are scored apart from the square interiors.
    const double band = 2.0 * 4.0 * kPlaneZ / frames[0].v.f;
    std::vector<double> err_all, err_in;
    size_t gross_in = 0, green_on_plane = 0, plane_n = 0;
    for (size_t i = 0; i < nv; ++i) {
        const double X[3] = {mesh.vertices[3 * i], mesh.vertices[3 * i + 1], mesh.vertices[3 * i + 2]};
        const double dc = std::sqrt((X[0] - kSph[0]) * (X[0] - kSph[0]) + (X[1] - kSph[1]) * (X[1] - kSph[1]) +
                                    (X[2] - kSph[2]) * (X[2] - kSph[2]));
        const bool sph = dc < kSphR + 2 * voxel;
        double gt[3];
        surface_rgb(X, sph, gt);
        double e = 0;
        for (int k = 0; k < 3; ++k) e = std::max(e, std::fabs(mesh.colors[3 * i + k] - gt[k]));
        err_all.push_back(e);
        const double ex = std::fabs(X[0] - kSquare * std::round(X[0] / kSquare));
        const double ey = std::fabs(X[1] - kSquare * std::round(X[1] / kSquare));
        if (sph || std::min(ex, ey) >= band) {
            err_in.push_back(e);
            gross_in += e > 60;
        }
        if (!sph && std::fabs(X[2] - kPlaneZ) < 2 * voxel) {
            ++plane_n;
            const uint8_t* c = &mesh.colors[3 * i];
            green_on_plane += c[1] > c[0] && c[1] > c[2];  // no plane square is green-dominant
        }
    }
    const double med_in = pct(err_in, 0.5), p90_in = pct(err_in, 0.9);
    const double gross_frac = err_in.empty() ? 1.0 : double(gross_in) / err_in.size();
    const double green_frac = plane_n ? double(green_on_plane) / plane_n : 1.0;
    std::printf("  colour: %zu seen, %zu filled, %zu uncoloured in %.0f ms (z-buffers %.0f ms)\n", st.coloured,
                st.filled, st.uncoloured, st.ms, st.raster_ms);
    std::printf("  |err| all vertices: median %.1f p90 %.1f; away from colour edges (%zu): median %.1f p90 %.1f, "
                "gross (>60) %.2f %%; green-dominant plane vertices %.3f %% of %zu\n",
                pct(err_all, 0.5), pct(err_all, 0.9), err_in.size(), med_in, p90_in, 100 * gross_frac,
                100 * green_frac, plane_n);
    CHECK(st.coloured > 0.9 * nv);
    CHECK(err_in.size() > nv / 4);
    CHECK(med_in < 8.0);
    CHECK(gross_frac < 0.02);
    CHECK(green_frac < 0.002);  // occluded views must not paint the sphere onto the plane

    // 3. thread-count invariance: the colours hash the same in every run (ctest pairs a 1-thread run)
    uint64_t h = 1469598103934665603ull;
    for (uint8_t b : mesh.colors) h = (h ^ b) * 1099511628211ull;
    const std::string hash_path = std::string(argc > 1 && argv[1][0] != '-' ? argv[1] : ".") + "/colour_hash.txt";
    if (check::has_flag(argc, argv, "--write-hash")) {
        FILE* f = std::fopen(hash_path.c_str(), "w");
        CHECK(f != nullptr);
        if (f) {
            std::fprintf(f, "%016llx\n", static_cast<unsigned long long>(h));
            std::fclose(f);
        }
    }
    if (check::has_flag(argc, argv, "--check-hash")) {
        FILE* f = std::fopen(hash_path.c_str(), "r");
        unsigned long long ref = 0;
        CHECK(f != nullptr && std::fscanf(f, "%llx", &ref) == 1);
        if (f) std::fclose(f);
        std::printf("  colour hash %016llx, 1-thread run %016llx\n", static_cast<unsigned long long>(h), ref);
        CHECK(ref == h);
    }

    // 3b. exports: PLY with red/green/blue, GLB with a linear COLOR_0 that decodes back to the sRGB vertex colours;
    // a mesh without colours writes the old layouts
    {
        const std::string dir = argc > 1 && argv[1][0] != '-' ? argv[1] : ".";
        const std::string tag = no_vis ? "neg" : check::has_flag(argc, argv, "--write-hash") ? "1t" : "main";
        const std::string ply = dir + "/test_colour_" + tag + ".ply", glb = dir + "/test_colour_" + tag + ".glb";
        const size_t nf = mesh.faces.size() / 3;
        CHECK(write_ply_mesh(ply.c_str(), mesh) && write_glb(glb, mesh));
        auto slurp = [](const std::string& p) {
            std::vector<uint8_t> b;
            if (FILE* f = std::fopen(p.c_str(), "rb")) {
                std::fseek(f, 0, SEEK_END);
                b.resize(static_cast<size_t>(std::ftell(f)));
                std::fseek(f, 0, SEEK_SET);
                if (std::fread(b.data(), 1, b.size(), f) != b.size()) b.clear();
                std::fclose(f);
            }
            return b;
        };
        const std::vector<uint8_t> pb = slurp(ply), gb = slurp(glb);
        const std::string ptxt(pb.begin(), pb.begin() + std::min<size_t>(pb.size(), 400));
        const size_t hdr = ptxt.find("end_header\n");
        CHECK(hdr != std::string::npos && ptxt.find("property uchar red\nproperty uchar green\nproperty uchar blue\n") <
                                                  hdr);
        CHECK(pb.size() == hdr + 11 + 15 * nv + 13 * nf);
        CHECK(std::memcmp(&pb[hdr + 11 + 12], mesh.colors.data(), 3) == 0);  // vertex 0: xyz then its colour
        uint32_t total = 0, jlen = 0;
        CHECK(gb.size() > 20);
        std::memcpy(&total, &gb[8], 4);
        std::memcpy(&jlen, &gb[12], 4);
        CHECK(total == gb.size());
        const std::string js(gb.begin() + 20, gb.begin() + 20 + jlen);
        CHECK(js.find("\"COLOR_0\":3") != std::string::npos && js.find("\"normalized\":true") != std::string::npos &&
              js.find("\"metallicFactor\":0") != std::string::npos);
        const size_t bin = 20 + jlen + 8, col0 = bin + 24 * nv;
        CHECK(gb.size() == bin + 24 * nv + 8 * nv + 12 * nf);
        int bad = 0;
        for (size_t i = 0; i < nv; i += 97)
            for (int k = 0; k < 4; ++k) {
                uint16_t v;
                std::memcpy(&v, &gb[col0 + 8 * i + 2 * static_cast<size_t>(k)], 2);
                if (k == 3) bad += v != 65535;
                else bad += std::lround(255.0 * linear_to_srgb(v / 65535.0)) != mesh.colors[3 * i + k];
            }
        CHECK(bad == 0);
        Mesh plain = mesh;
        plain.colors.clear();
        CHECK(write_ply_mesh(ply.c_str(), plain) && write_glb(glb, plain));
        const std::vector<uint8_t> pb0 = slurp(ply), gb0 = slurp(glb);
        const std::string p0(pb0.begin(), pb0.begin() + std::min<size_t>(pb0.size(), 400));
        CHECK(p0.find("red") == std::string::npos && pb0.size() == p0.find("end_header\n") + 11 + 12 * nv + 13 * nf);
        CHECK(std::string(gb0.begin(), gb0.end()).find("COLOR_0") == std::string::npos);
        CHECK(write_ply_mesh(ply.c_str(), mesh) && write_glb(glb, mesh));  // leave the coloured files for inspection
    }

    // 4. luma only (an old capture): grey vertices at the scene's luma level
    Mesh grey = mesh;
    std::vector<ColourSource> ysrc;
    for (const Frame& f : frames) ysrc.push_back(source(f, false));
    colour_mesh(&grey, ysrc, opt, &st);
    int not_grey = 0;
    std::vector<double> yerr;
    for (size_t i = 0; i < nv; ++i) {
        const uint8_t* c = &grey.colors[3 * i];
        not_grey += std::abs(c[0] - c[1]) > 1 || std::abs(c[1] - c[2]) > 1;
        const double X[3] = {grey.vertices[3 * i], grey.vertices[3 * i + 1], grey.vertices[3 * i + 2]};
        const double dc = std::sqrt((X[0] - kSph[0]) * (X[0] - kSph[0]) + (X[1] - kSph[1]) * (X[1] - kSph[1]) +
                                    (X[2] - kSph[2]) * (X[2] - kSph[2]));
        double gt[3], yy, cb, cr;
        surface_rgb(X, dc < kSphR + 2 * voxel, gt);
        rgb_to_jfif(gt, &yy, &cb, &cr);
        yerr.push_back(std::fabs(c[0] - yy));
    }
    std::printf("  luma only: %d non-grey vertices, |grey - Y| median %.1f levels\n", not_grey, pct(yerr, 0.5));
    CHECK(not_grey == 0);
    CHECK(pct(yerr, 0.5) < 8.0);
    return check::finish("test_colour");
}
