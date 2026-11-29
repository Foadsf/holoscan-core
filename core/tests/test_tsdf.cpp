// TSDF fusion of analytic sphere depth maps from 8 views, marching-tetrahedra extraction.
// Oracle: mean |radius error| < 0.25 voxel, max < 1 voxel, closed-ish mesh with many faces.
// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <vector>

#include "check.hpp"
#include "synth.hpp"

using namespace holoscan_core;

int main(int argc, char** argv) {
    const double c[3] = {0.0, 0.0, 0.5}, radius = 0.1, voxel = 0.004;
    TsdfVolume vol(voxel, 3 * voxel);
    for (int k = 0; k < 8; ++k) {
        const double a = 2 * 3.14159265358979323846 * k / 8, el = (k % 2) ? 0.35 : -0.25;
        const double p[3] = {c[0] + 0.4 * std::cos(a) * std::cos(el), c[1] + 0.4 * std::sin(el),
                             c[2] + 0.4 * std::sin(a) * std::cos(el)};
        synth::View v{120, 90, 110.0, 59.5, 44.5, {}, {}, {}, {}};
        v.R.resize(9 * v.h);
        v.C.resize(3 * v.h);
        v.depth.assign(static_cast<size_t>(v.w) * v.h, 0.f);
        for (int r = 0; r < v.h; ++r) {
            synth::look_at(p, c, &v.R[9 * r]);
            for (int i = 0; i < 3; ++i) v.C[3 * r + i] = p[i];
        }
        for (int y = 0; y < v.h; ++y)
            for (int x = 0; x < v.w; ++x) {
                const double xc = (x - v.cx) / v.f, yc = (y - v.cy) / v.f;
                double d[3];
                for (int i = 0; i < 3; ++i) d[i] = v.R[3 * i] * xc + v.R[3 * i + 1] * yc + v.R[3 * i + 2];
                const double oc[3] = {p[0] - c[0], p[1] - c[1], p[2] - c[2]};
                const double A = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                const double B = 2 * (d[0] * oc[0] + d[1] * oc[1] + d[2] * oc[2]);
                const double Cc = oc[0] * oc[0] + oc[1] * oc[1] + oc[2] * oc[2] - radius * radius;
                const double disc = B * B - 4 * A * Cc;
                if (disc < 0) continue;
                const double t = (-B - std::sqrt(disc)) / (2 * A);
                v.depth[static_cast<size_t>(y) * v.w + x] = static_cast<float>(t);  // z-depth (unit-z ray)
            }
        vol.integrate(v.rpv(), v.depth.data(), 1, 2.0f);
    }
    const Mesh m = vol.extract(1.0f);
    const double r_check = check::has_flag(argc, argv, "--wrong-radius") ? radius + 3 * voxel : radius;
    double sum = 0, worst = 0;
    const size_t nv = m.vertices.size() / 3;
    for (size_t i = 0; i < nv; ++i) {
        const double dx = m.vertices[3 * i] - c[0], dy = m.vertices[3 * i + 1] - c[1], dz = m.vertices[3 * i + 2] - c[2];
        const double e = std::fabs(std::sqrt(dx * dx + dy * dy + dz * dz) - r_check);
        sum += e;
        worst = std::max(worst, e);
    }
    const double mean = nv ? sum / nv : 1.0;
    std::printf("  blocks %zu, vertices %zu, faces %zu, mean err %.5f m, max %.5f m\n", vol.block_count(), nv,
                m.faces.size() / 3, mean, worst);
    CHECK(m.faces.size() / 3 > 2000);
    CHECK(mean < 0.25 * voxel);
    CHECK(worst < voxel);
    float s;
    const double inside[3] = {c[0] + radius - 0.002, c[1], c[2]};
    CHECK(vol.sample(inside, &s) && s < 0);
    return check::finish("test_tsdf");
}
