// holoscan-core: trajectory and mesh exports (pipeline.write_tum, dense.write_glb, dense.write_stl).
// SPDX-License-Identifier: Apache-2.0
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <cstring>
#include <string>
#include <thread>
#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#elif defined(_WIN32)
#include <process.h>
#endif

#include "holoscan_core/colour.hpp"
#include "holoscan_core/json.hpp"
#include "holoscan_core/recon.hpp"

namespace holoscan_core {

void quat_from_matrix(const M3& R, double q[4]) {
    // scipy.spatial.transform.Rotation.from_matrix(...).as_quat() (x, y, z, w)
    const double d[4] = {R[0], R[4], R[8], R[0] + R[4] + R[8]};
    int c = 0;
    for (int i = 1; i < 4; ++i)
        if (d[i] > d[c]) c = i;
    if (c != 3) {
        const int i = c, j = (i + 1) % 3, k = (j + 1) % 3;
        q[i] = 1 - d[3] + 2 * R[4 * i];
        q[j] = R[3 * j + i] + R[3 * i + j];
        q[k] = R[3 * k + i] + R[3 * i + k];
        q[3] = R[3 * k + j] - R[3 * j + k];
    } else {
        q[0] = R[7] - R[5];
        q[1] = R[2] - R[6];
        q[2] = R[3] - R[1];
        q[3] = 1 + d[3];
    }
    const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (!(n > 0)) {  // CO-8: a zero rotation matrix gives a zero quaternion -> NaN
        q[0] = q[1] = q[2] = 0;
        q[3] = 1;
        return;
    }
    for (int i = 0; i < 4; ++i) q[i] /= n;
}

bool write_tum(const std::string& path, const std::vector<int64_t>& t_ns, const std::vector<M3>& R,
               const std::vector<V3>& p) {
    if (R.size() != t_ns.size() || p.size() != t_ns.size()) return false;  // CO-8: mismatched sizes OOB
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) return false;
    for (size_t i = 0; i < t_ns.size(); ++i) {
        double q[4];
        quat_from_matrix(R[i], q);
        std::fprintf(f, "%.9f %.6f %.6f %.6f %.8f %.8f %.8f %.8f\n", t_ns[i] * 1e-9, p[i][0], p[i][1], p[i][2], q[0],
                     q[1], q[2], q[3]);
    }
    return std::fclose(f) == 0;
}

bool write_glb(const std::string& path, const Mesh& m) {
    if (!mesh_valid(m)) return false;  // CO-8: face indices are read unchecked below
    const size_t nv = m.vertices.size() / 3, nf = m.faces.size() / 3;
    if (nv == 0 || nf == 0) return false;
    std::vector<double> N(3 * nv, 0.0);
    for (size_t t = 0; t < nf; ++t) {
        const int32_t* F = &m.faces[3 * t];
        const float* a = &m.vertices[3 * static_cast<size_t>(F[0])];
        const float* b = &m.vertices[3 * static_cast<size_t>(F[1])];
        const float* c = &m.vertices[3 * static_cast<size_t>(F[2])];
        const V3 e1 = v3(double(b[0]) - a[0], double(b[1]) - a[1], double(b[2]) - a[2]);
        const V3 e2 = v3(double(c[0]) - a[0], double(c[1]) - a[1], double(c[2]) - a[2]);
        const V3 fn = cross(e1, e2);  // area-weighted
        for (int k = 0; k < 3; ++k)
            for (int d = 0; d < 3; ++d) N[3 * static_cast<size_t>(F[k]) + d] += fn[d];
    }
    std::vector<float> Nf(3 * nv);
    for (size_t i = 0; i < nv; ++i) {
        const double n = std::max(std::sqrt(N[3 * i] * N[3 * i] + N[3 * i + 1] * N[3 * i + 1] + N[3 * i + 2] * N[3 * i + 2]), 1e-30);
        for (int d = 0; d < 3; ++d) Nf[3 * i + d] = static_cast<float>(N[3 * i + d] / n);
    }
    float mn[3], mx[3];
    for (int d = 0; d < 3; ++d) mn[d] = mx[d] = m.vertices[d];
    for (size_t i = 1; i < nv; ++i)
        for (int d = 0; d < 3; ++d) {
            mn[d] = std::min(mn[d], m.vertices[3 * i + d]);
            mx[d] = std::max(mx[d], m.vertices[3 * i + d]);
        }
    // COLOR_0 is linear RGB (glTF 2.0 3.7.2.1): the sRGB vertex colours are linearised into unsigned short normalized
    // VEC4 (8 bytes, keeps the darks that 8-bit linear would band). Default material: dielectric, so viewers do not
    // render the scan as bare metal (glTF's default metallicFactor is 1).
    const bool col = m.colors.size() == 3 * nv;
    const uint64_t nv64 = nv, nf64 = nf;
    const uint64_t lp = 12 * nv64, ln = 12 * nv64, lc = col ? 8 * nv64 : 0, li = 12 * nf64;
    const uint64_t lbin64 = lp + ln + lc + li;
    // CO-8: the GLB total is a uint32_t; a mesh past 4 GiB would truncate silently (checked in 64-bit for 32-bit ABIs).
    if (lbin64 > UINT32_MAX || 12 + 8 + 8 + lbin64 > UINT32_MAX) return false;
    const size_t lbin = static_cast<size_t>(lbin64);
    char buf[1536];
    std::snprintf(buf, sizeof buf,
                  "{\"asset\":{\"version\":\"2.0\",\"generator\":\"holoscan_core\"},\"scene\":0,\"scenes\":[{\"nodes\":[0]}],"
                  "\"nodes\":[{\"mesh\":0}],\"materials\":[{\"pbrMetallicRoughness\":{\"baseColorFactor\":[1,1,1,1],"
                  "\"metallicFactor\":0,\"roughnessFactor\":1},\"doubleSided\":true}],"
                  "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0,\"NORMAL\":1%s},"
                  "\"indices\":2,\"material\":0,\"mode\":4}]}],\"buffers\":[{\"byteLength\":%zu}],\"bufferViews\":["
                  "{\"buffer\":0,\"byteOffset\":0,\"byteLength\":%zu,\"target\":34962},"
                  "{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu,\"target\":34962},"
                  "{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu,\"target\":34963}%s],\"accessors\":["
                  "{\"bufferView\":0,\"componentType\":5126,\"count\":%zu,\"type\":\"VEC3\",\"min\":[%s,%s,%s],\"max\":[%s,%s,%s]},"
                  "{\"bufferView\":1,\"componentType\":5126,\"count\":%zu,\"type\":\"VEC3\"},"
                  "{\"bufferView\":2,\"componentType\":5125,\"count\":%zu,\"type\":\"SCALAR\"}%s]}",
                  col ? ",\"COLOR_0\":3" : "", lbin, static_cast<size_t>(lp), static_cast<size_t>(lp),
                  static_cast<size_t>(ln), static_cast<size_t>(lp + ln + lc), static_cast<size_t>(li),
                  col ? (",{\"buffer\":0,\"byteOffset\":" + std::to_string(lp + ln) + ",\"byteLength\":" +
                         std::to_string(lc) + ",\"target\":34962}").c_str()
                      : "",
                  nv, json_num(mn[0]).c_str(), json_num(mn[1]).c_str(), json_num(mn[2]).c_str(), json_num(mx[0]).c_str(),
                  json_num(mx[1]).c_str(), json_num(mx[2]).c_str(), nv, 3 * nf,
                  col ? (",{\"bufferView\":3,\"componentType\":5123,\"normalized\":true,\"count\":" + std::to_string(nv) +
                         ",\"type\":\"VEC4\"}").c_str()
                      : "");
    std::vector<uint16_t> C;
    if (col) {
        uint16_t lut[256];
        for (int k = 0; k < 256; ++k) lut[k] = static_cast<uint16_t>(std::lround(65535.0 * srgb_to_linear(k / 255.0)));
        C.resize(4 * nv);
        for (size_t i = 0; i < nv; ++i) {
            for (int k = 0; k < 3; ++k) C[4 * i + k] = lut[m.colors[3 * i + k]];
            C[4 * i + 3] = 65535;
        }
    }
    std::string js(buf);
    while (js.size() % 4) js.push_back(' ');
    const uint64_t total64 = 12 + 8 + static_cast<uint64_t>(js.size()) + 8 + lbin64;
    if (total64 > UINT32_MAX) return false;
    const uint32_t total = static_cast<uint32_t>(total64);
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    auto u32 = [&](uint32_t v) { return std::fwrite(&v, 4, 1, f) == 1; };  // little-endian hosts (x86, ARM)
    bool ok = u32(0x46546C67) && u32(2) && u32(total) && u32(static_cast<uint32_t>(js.size())) && u32(0x4E4F534A) &&
              std::fwrite(js.data(), 1, js.size(), f) == js.size() && u32(static_cast<uint32_t>(lbin)) &&
              u32(0x004E4942);
    ok = ok && std::fwrite(m.vertices.data(), 4, 3 * nv, f) == 3 * nv && std::fwrite(Nf.data(), 4, 3 * nv, f) == 3 * nv &&
         (C.empty() || std::fwrite(C.data(), 2, C.size(), f) == C.size()) &&  // CO-9: fwrite(null, 2, 0) is UB
         std::fwrite(m.faces.data(), 4, 3 * nf, f) == 3 * nf;
    return std::fclose(f) == 0 && ok;
}

bool write_stl(const std::string& path, const Mesh& m) {
    if (!mesh_valid(m)) return false;  // CO-8
    const size_t nf = m.faces.size() / 3, nv = m.vertices.size() / 3;
    if (nf > 0xFFFFFFFFull) return false;
    std::vector<float> P(3 * nv);  // millimetres: what slicers assume for a unitless STL
    for (size_t i = 0; i < P.size(); ++i) P[i] = static_cast<float>(1000.0 * static_cast<double>(m.vertices[i]));
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    char head[80];
    std::memset(head, ' ', sizeof head);
    std::memcpy(head, kStlHeader, std::strlen(kStlHeader));  // never "solid...": readers take that for ASCII STL
    const uint32_t n32 = static_cast<uint32_t>(nf);
    bool ok = std::fwrite(head, 1, 80, f) == 80 && std::fwrite(&n32, 4, 1, f) == 1;  // little-endian hosts
    std::vector<unsigned char> buf;
    buf.reserve(50 * 8192);
    for (size_t t = 0; t < nf && ok; ++t) {
        const int32_t* F = &m.faces[3 * t];
        const float* a = &P[3 * static_cast<size_t>(F[0])];
        const float* b = &P[3 * static_cast<size_t>(F[1])];
        const float* c = &P[3 * static_cast<size_t>(F[2])];
        const V3 n = cross(v3(double(b[0]) - a[0], double(b[1]) - a[1], double(b[2]) - a[2]),
                           v3(double(c[0]) - a[0], double(c[1]) - a[1], double(c[2]) - a[2]));
        const double len = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        float rec[12] = {0, 0, 0};  // zero-area facet: zero normal (readers recompute from the winding)
        if (len > 0 && std::isfinite(len))
            for (int d = 0; d < 3; ++d) rec[d] = static_cast<float>(n[d] / len);
        for (int d = 0; d < 3; ++d) {
            rec[3 + d] = a[d];
            rec[6 + d] = b[d];
            rec[9 + d] = c[d];
        }
        const size_t at = buf.size();
        buf.resize(at + 50, 0);  // 12 floats + uint16 attribute byte count (0)
        std::memcpy(&buf[at], rec, 48);
        if (buf.size() >= 50 * 8192) {
            ok = std::fwrite(buf.data(), 1, buf.size(), f) == buf.size();
            buf.clear();
        }
    }
    if (ok && !buf.empty()) ok = std::fwrite(buf.data(), 1, buf.size(), f) == buf.size();
    return std::fclose(f) == 0 && ok;
}

long write_step_points(const std::string& path, const float* xyz_m, size_t n, size_t max_points) {
    if (n == 0 || max_points == 0) return 0;
    const size_t stride = (n + max_points - 1) / max_points;
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return -1;
    std::fputs("ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('holoscan-core point cloud'),'2;1');\n"
               "FILE_NAME('points.step','',(''),(''),'holoscan-core','holoscan-core','');\n"
               "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\nENDSEC;\nDATA;\n"
               "#1=APPLICATION_CONTEXT('automotive design');\n"
               "#2=APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#1);\n"
               "#3=PRODUCT_CONTEXT('',#1,'mechanical');\n#4=PRODUCT('scan','scan','',(#3));\n"
               "#5=PRODUCT_DEFINITION_FORMATION('','',#4);\n#6=PRODUCT_DEFINITION_CONTEXT('part definition',#1,'design');\n"
               "#7=PRODUCT_DEFINITION('design','',#5,#6);\n#8=PRODUCT_DEFINITION_SHAPE('','',#7);\n"
               "#9=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));\n"
               "#10=(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.));\n"
               "#11=(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT());\n"
               "#12=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-03),#9,'distance_accuracy_value','');\n"
               "#13=(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#12))"
               "GLOBAL_UNIT_ASSIGNED_CONTEXT((#9,#10,#11))REPRESENTATION_CONTEXT('scan','3D'));\n"
               "#14=CARTESIAN_POINT('',(0.,0.,0.));\n#15=AXIS2_PLACEMENT_3D('',#14,$,$);\n"
               "#16=SHAPE_REPRESENTATION('scan',(#15,#17),#13);\n#18=SHAPE_DEFINITION_REPRESENTATION(#8,#16);\n",
               f);
    const long first = 100;
    long count = 0;
    for (size_t i = 0; i < n; i += stride, ++count)
        std::fprintf(f, "#%ld=CARTESIAN_POINT('',(%.4f,%.4f,%.4f));\n", first + count, 1e3 * xyz_m[3 * i],
                     1e3 * xyz_m[3 * i + 1], 1e3 * xyz_m[3 * i + 2]);
    std::fputs("#17=GEOMETRIC_CURVE_SET('points',(", f);
    for (long k = 0; k < count; ++k) std::fprintf(f, k ? (k % 12 ? ",#%ld" : ",\n#%ld") : "#%ld", first + k);
    std::fputs("));\nENDSEC;\nEND-ISO-10303-21;\n", f);
    const bool ok = !std::ferror(f);
    return std::fclose(f) == 0 && ok ? count : -1;
}

size_t step_point_count(size_t n, size_t max_points) {
    if (n == 0 || max_points == 0) return 0;
    const size_t stride = (n + max_points - 1) / max_points;
    return (n + stride - 1) / stride;
}

bool write_deferred_export(const std::string& dir, const std::string& kind, std::string* error) {
    auto fail = [&](const std::string& m) {
        if (error) *error = m;
        return false;
    };
    const std::filesystem::path d(dir);
    const bool stl = kind == "stl";
    if (!stl && kind != "step") return fail("unknown deferred export '" + kind + "' (stl or step)");
    const std::filesystem::path src = d / (stl ? "mesh.ply" : "points.ply"), dst = d / (stl ? "mesh.stl" : "points.step");
    Mesh m;
    std::string err;
    if (!read_ply_mesh(src.string().c_str(), &m, &err)) return fail(src.string() + ": " + err);
    // a temporary name, then a rename: a reader (the share sheet, adb pull) never sees half a file.
    // AN-4(b): the fixed ".part" name collided when two exports ran at once (the
    // second overwrote/truncated the first's half-written file before its rename);
    // the name is now unique per process and per call.
    static std::atomic<unsigned long> counter{0};
    const unsigned long pid =
#if defined(__unix__) || defined(__APPLE__)
        static_cast<unsigned long>(::getpid());
#elif defined(_WIN32)
        static_cast<unsigned long>(::_getpid());
#else
        0;
#endif
    const std::filesystem::path tmp =
        d / (dst.filename().string() + ".part." + std::to_string(pid) + "." + std::to_string(++counter));
    const bool ok = stl ? write_stl(tmp.string(), m)
                        : write_step_points(tmp.string(), m.vertices.data(), m.vertices.size() / 3) >= 0;
    std::error_code ec;
    if (!ok) {
        std::filesystem::remove(tmp, ec);
        return fail("cannot write " + tmp.string());
    }
    for (int attempt = 0; attempt < 20; ++attempt) {
        ec.clear();
        std::filesystem::rename(tmp, dst, ec);
        if (!ec) return true;
#if defined(_WIN32)
        // Windows MoveFileExW can transiently fail with sharing/access error when concurrent threads replace dst.
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
#else
        break;
#endif
    }
    std::error_code rm_ec;
    std::filesystem::remove(tmp, rm_ec);
    return fail("cannot rename to " + dst.string() + ": " + ec.message());
}
}  // namespace holoscan_core
