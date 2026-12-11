// SPDX-License-Identifier: Apache-2.0
// CO-4: every hsc_* entry point validates its pointers and catches all
// exceptions: no exception may cross the C ABI (repo AGENTS.md) and a null
// argument must be a clean error return, not a segfault.
#include "holoscan_core/c_api.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include "holoscan_core/capture.hpp"
#include "holoscan_core/dense.hpp"

namespace {

holoscan_core::RowPoseView to_view(const hsc_view& v) {
    holoscan_core::RowPoseView r;
    r.width = v.width;
    r.height = v.height;
    r.fx = v.fx;
    r.fy = v.fy;
    r.cx = v.cx;
    r.cy = v.cy;
    r.image = v.image;
    r.stride = v.stride;
    r.R = v.R;
    r.C = v.C;
    return r;
}

struct TsdfHandle {
    holoscan_core::TsdfVolume volume;
    holoscan_core::Mesh mesh;
    TsdfHandle(double vs, double tr) : volume(vs, tr) {}
};

}  // namespace

extern "C" {

// 2: hsc_depth_coarse_to_fine, hsc_filter_visibility, hsc_tsdf_integrate_levels
int hsc_abi_version(void) { return 2; }

void hsc_census5x5(const uint8_t* img, int w, int h, int stride, uint32_t* out) {
    try {
        holoscan_core::census5x5(img, w, h, stride, out);
    } catch (...) {
    }
}

int hsc_plane_sweep(const hsc_view* ref, const hsc_view* sources, int num_sources, const hsc_sweep_params* params,
                    float* depth_out) {
    if (!ref || !sources || !params || !depth_out || num_sources <= 0) return -1;
    try {
        std::vector<holoscan_core::RowPoseView> src;
        for (int i = 0; i < num_sources; ++i) src.push_back(to_view(sources[i]));
        holoscan_core::SweepParams p;
        p.num_depths = params->num_depths;
        p.depth_min = params->depth_min;
        p.depth_max = params->depth_max;
        p.p1 = params->p1;
        p.p2 = params->p2;
        p.uniqueness = params->uniqueness;
        p.min_valid_sources = params->min_valid_sources;
        return holoscan_core::plane_sweep_sgm(to_view(*ref), src.data(), num_sources, p, depth_out);
    } catch (...) {
        return -1;
    }
}

int hsc_filter_consistency(const hsc_view* ref, float* ref_depth, const hsc_view* others,
                           const float* const* other_depths, int num_others, float rel_tol, int min_agree) {
    if (!ref || !ref_depth || num_others < 0 || (num_others > 0 && (!others || !other_depths))) return -1;
    try {
        std::vector<holoscan_core::RowPoseView> o;
        for (int i = 0; i < num_others; ++i) o.push_back(to_view(others[i]));
        return holoscan_core::filter_depth_consistency(to_view(*ref), ref_depth, o.data(), other_depths, num_others,
                                                       rel_tol, min_agree);
    } catch (...) {
        return -1;
    }
}

int hsc_depth_coarse_to_fine(const hsc_view* ref, const hsc_view* sources, int num_sources,
                             const hsc_sweep_params* params, int levels, float level_tol, float* depth_out,
                             uint8_t* level_out, long long* px_level) {
    if (!ref || !sources || !params || !depth_out || num_sources < 0) return -1;
    try {
        std::vector<holoscan_core::RowPoseView> src;
        for (int i = 0; i < num_sources; ++i) src.push_back(to_view(sources[i]));
        holoscan_core::SweepParams p;
        p.num_depths = params->num_depths;
        p.depth_min = params->depth_min;
        p.depth_max = params->depth_max;
        p.p1 = params->p1;
        p.p2 = params->p2;
        p.uniqueness = params->uniqueness;
        p.min_valid_sources = params->min_valid_sources;
        holoscan_core::CoarseToFineParams cp;
        cp.levels = levels;
        cp.level_tol = level_tol;
        holoscan_core::CoarseToFineStats st;
        const int n = holoscan_core::depth_coarse_to_fine(to_view(*ref), src.data(), num_sources, p, cp, nullptr,
                                                          depth_out, level_out, &st);
        if (px_level)
            for (int l = 0; l < 4; ++l) px_level[l] = st.px_level[l];
        return n;
    } catch (...) {
        return -1;
    }
}

int hsc_filter_visibility(const hsc_view* ref, float* ref_depth, const uint8_t* ref_level, const hsc_view* others,
                          const float* const* other_depths, const uint8_t* const* other_levels, int num_others,
                          float rel_tol, float free_space_tol, int min_agree, double inv_tol,
                          long long* removed_free_space) {
    if (!ref || !ref_depth || num_others < 0 || (num_others > 0 && (!others || !other_depths))) return -1;
    try {
        std::vector<holoscan_core::RowPoseView> o;
        for (int i = 0; i < num_others; ++i) o.push_back(to_view(others[i]));
        holoscan_core::VisibilityParams vp;
        vp.rel_tol = rel_tol;
        vp.free_space_tol = free_space_tol;
        vp.min_agree = min_agree;
        vp.inv_tol = inv_tol;
        return holoscan_core::filter_depth_visibility(to_view(*ref), ref_depth, ref_level, o.data(), other_depths,
                                                      other_levels, num_others, vp, removed_free_space);
    } catch (...) {
        return -1;
    }
}

int hsc_filter_speckles(float* depth, int w, int h, float rel_tol, int min_px, double inv_tol) {
    if (!depth || w <= 0 || h <= 0) return 0;
    try {
        return holoscan_core::filter_depth_speckles(depth, w, h, rel_tol, min_px, inv_tol);
    } catch (...) {
        return 0;
    }
}

long long hsc_tsdf_carve(void* tsdf, const hsc_view* view, const float* depth, int pixel_step, float max_depth,
                         float weight) {
    if (!tsdf || !view || !depth) return -1;
    try {
        return static_cast<TsdfHandle*>(tsdf)->volume.carve(to_view(*view), depth, pixel_step, max_depth, weight);
    } catch (...) {
        return -1;
    }
}

void* hsc_tsdf_create(double voxel_size, double truncation) {
    // CO-13: an invalid volume is refused here instead of integrating nothing or dividing by zero.
    if (!std::isfinite(voxel_size) || !(voxel_size > 0) || !std::isfinite(truncation) || !(truncation > 0))
        return nullptr;
    try {
        return new TsdfHandle(voxel_size, truncation);
    } catch (...) {
        return nullptr;
    }
}
void hsc_tsdf_destroy(void* tsdf) {
    if (!tsdf) return;
    try {
        delete static_cast<TsdfHandle*>(tsdf);
    } catch (...) {
    }
}

void hsc_tsdf_integrate(void* tsdf, const hsc_view* view, const float* depth, int pixel_step, float max_depth) {
    if (!tsdf || !view || !depth) return;
    try {
        static_cast<TsdfHandle*>(tsdf)->volume.integrate(to_view(*view), depth, pixel_step, max_depth);
    } catch (...) {
    }
}

void hsc_tsdf_integrate_levels(void* tsdf, const hsc_view* view, const float* depth, int pixel_step, float max_depth,
                               const uint8_t* level) {
    if (!tsdf || !view || !depth) return;
    try {
        static_cast<TsdfHandle*>(tsdf)->volume.integrate(to_view(*view), depth, pixel_step, max_depth, level);
    } catch (...) {
    }
}

long long hsc_tsdf_extract(void* tsdf, float min_weight, long long* num_vertices) {
    if (!tsdf || !num_vertices) return -1;
    try {
        auto* h = static_cast<TsdfHandle*>(tsdf);
        h->mesh = h->volume.extract(min_weight);
        *num_vertices = static_cast<long long>(h->mesh.vertices.size() / 3);
        return static_cast<long long>(h->mesh.faces.size() / 3);
    } catch (...) {
        return -1;
    }
}

void hsc_tsdf_copy_mesh(void* tsdf, float* vertices, int32_t* faces) {
    if (!tsdf || !vertices || !faces) return;
    try {
        const auto* h = static_cast<TsdfHandle*>(tsdf);
        std::copy(h->mesh.vertices.begin(), h->mesh.vertices.end(), vertices);
        std::copy(h->mesh.faces.begin(), h->mesh.faces.end(), faces);
    } catch (...) {
    }
}

long long hsc_tsdf_block_count(void* tsdf) {
    if (!tsdf) return -1;
    try {
        return static_cast<long long>(static_cast<TsdfHandle*>(tsdf)->volume.block_count());
    } catch (...) {
        return -1;
    }
}

void* hsc_capture_open(const char* path, const char* library, const char* device_json, const char* session_json,
                       uint64_t create_time_ns, const char* run_id) {
    if (!path || !library || !device_json || !session_json || !run_id) return nullptr;
    try {
        std::unique_ptr<holoscan_core::CaptureWriter> w(new holoscan_core::CaptureWriter());
        if (!w->open(path, library, device_json, session_json, create_time_ns, {{"run_id", run_id}})) return nullptr;
        return w.release();
    } catch (...) {
        return nullptr;
    }
}

int hsc_capture_write_frame(void* cap, const char* camera_id, const uint8_t* header128, const uint8_t* pixels,
                            uint64_t publish_time_ns) {
    if (!cap || !camera_id || !header128 || !pixels) return 0;
    try {
        holoscan_core::FrameHeaderV1 h;
        if (!holoscan_core::decode_frame_header(header128, holoscan_core::kFrameHeaderBytes, &h)) return 0;
        return static_cast<holoscan_core::CaptureWriter*>(cap)->write_frame(camera_id, h, pixels, publish_time_ns)
                   ? 1
                   : 0;
    } catch (...) {
        return 0;
    }
}

int hsc_capture_write_sensor(void* cap, const uint8_t* event40, uint64_t publish_time_ns) {
    if (!cap || !event40) return 0;
    try {
        holoscan_core::SensorEventV1 e;
        if (!holoscan_core::decode_sensor_event(event40, holoscan_core::kSensorEventBytes, &e)) return 0;
        return static_cast<holoscan_core::CaptureWriter*>(cap)->write_sensor(e, publish_time_ns) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

int hsc_capture_close(void* cap, const char* stats_json, uint64_t time_ns) {
    if (!cap) return 0;
    std::unique_ptr<holoscan_core::CaptureWriter> w(static_cast<holoscan_core::CaptureWriter*>(cap));
    try {
        return w->close(stats_json ? stats_json : "", time_ns) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

}  // extern "C"
