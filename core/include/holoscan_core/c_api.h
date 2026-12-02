/* holoscan-core: C ABI of the core, loaded by the Python tools through ctypes.
 * SPDX-License-Identifier: Apache-2.0 */
#ifndef HOLOSCAN_CORE_C_API_H
#define HOLOSCAN_CORE_C_API_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#if defined(HOLOSCAN_CORE_BUILDING_CAPI)
#define HSC_API __declspec(dllexport)
#else
#define HSC_API __declspec(dllimport)
#endif
#else
#define HSC_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int width, height;
    double fx, fy, cx, cy;
    const uint8_t* image; /* may be NULL for views used only for projection */
    int stride;
    const double* R; /* height x 9, row-major camera-to-world rotation per image row */
    const double* C; /* height x 3, camera centre per image row (world) */
} hsc_view;

typedef struct {
    int num_depths;
    double depth_min, depth_max;
    int p1, p2;
    float uniqueness;
    int min_valid_sources;
} hsc_sweep_params;

HSC_API int hsc_abi_version(void);
HSC_API void hsc_census5x5(const uint8_t* img, int w, int h, int stride, uint32_t* out);
HSC_API int hsc_plane_sweep(const hsc_view* ref, const hsc_view* sources, int num_sources,
                            const hsc_sweep_params* params, float* depth_out);
HSC_API int hsc_filter_consistency(const hsc_view* ref, float* ref_depth, const hsc_view* others,
                                   const float* const* other_depths, int num_others, float rel_tol, int min_agree);
/* depth_coarse_to_fine with the CPU sweep: level_out (w*h, may be NULL) gets each depth's level (255 = none);
 * px_level (4 entries, may be NULL) the depths taken from each level. Returns the valid count. */
HSC_API int hsc_depth_coarse_to_fine(const hsc_view* ref, const hsc_view* sources, int num_sources,
                                     const hsc_sweep_params* params, int levels, float level_tol, float* depth_out,
                                     uint8_t* level_out, long long* px_level);
/* filter_depth_visibility; levels may be NULL (all full resolution). Returns the kept count; *removed_free_space
 * (may be NULL) is incremented by the depths outvoted by free space. */
HSC_API int hsc_filter_visibility(const hsc_view* ref, /* inv_tol: agreement floor in 1/m, 0 = rel_tol only */ float* ref_depth, const uint8_t* ref_level,
                                  const hsc_view* others, const float* const* other_depths,
                                  const uint8_t* const* other_levels, int num_others, float rel_tol,
                                  float free_space_tol, int min_agree, double inv_tol, long long* removed_free_space);
/* filter_depth_speckles; returns the number of depths removed. */
HSC_API int hsc_filter_speckles(float* depth, int w, int h, float rel_tol, int min_px, double inv_tol);
/* TsdfVolume::carve; returns the number of voxel updates. */
HSC_API long long hsc_tsdf_carve(void* tsdf, const hsc_view* view, const float* depth, int pixel_step,
                                 float max_depth, float weight);

HSC_API void* hsc_tsdf_create(double voxel_size, double truncation);
HSC_API void hsc_tsdf_destroy(void* tsdf);
HSC_API void hsc_tsdf_integrate(void* tsdf, const hsc_view* view, const float* depth, int pixel_step,
                                float max_depth);
/* The same with hsc_depth_coarse_to_fine's levels (w*h, may be NULL): a level-l depth weighs 4^-l. */
HSC_API void hsc_tsdf_integrate_levels(void* tsdf, const hsc_view* view, const float* depth, int pixel_step,
                                       float max_depth, const uint8_t* level);
/* Extracts the mesh into the handle; returns the triangle count and sets *num_vertices. */
HSC_API long long hsc_tsdf_extract(void* tsdf, float min_weight, long long* num_vertices);
HSC_API void hsc_tsdf_copy_mesh(void* tsdf, float* vertices, int32_t* faces);
HSC_API long long hsc_tsdf_block_count(void* tsdf);

/* Capture writer (same code as the phone) for desktop tools and byte-parity tests. */
HSC_API void* hsc_capture_open(const char* path, const char* library, const char* device_json,
                               const char* session_json, uint64_t create_time_ns, const char* run_id);
HSC_API int hsc_capture_write_frame(void* cap, const char* camera_id, const uint8_t* header128,
                                    const uint8_t* pixels, uint64_t publish_time_ns);
HSC_API int hsc_capture_write_sensor(void* cap, const uint8_t* event40, uint64_t publish_time_ns);
HSC_API int hsc_capture_close(void* cap, const char* stats_json, uint64_t time_ns);

#ifdef __cplusplus
}
#endif
#endif
