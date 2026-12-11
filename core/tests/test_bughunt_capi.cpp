// CO-4 regression: every hsc_* entry point with null arguments must return
// cleanly (and hsc_tsdf_create must refuse voxel_size <= 0 / truncation < 0).
// Links the shared C API library only, so the real hsc_* symbols are exercised.
// SPDX-License-Identifier: Apache-2.0
#include "check.hpp"
#include "holoscan_core/c_api.h"

int main() {
    CHECK(hsc_plane_sweep(nullptr, nullptr, 0, nullptr, nullptr) == -1);
    CHECK(hsc_filter_consistency(nullptr, nullptr, nullptr, nullptr, 0, 0, 0) == -1);
    CHECK(hsc_depth_coarse_to_fine(nullptr, nullptr, 0, nullptr, 0, 0, nullptr, nullptr, nullptr) == -1);
    CHECK(hsc_filter_visibility(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0, 0, 0,
                                nullptr) == -1);
    CHECK(hsc_filter_speckles(nullptr, 10, 10, 0.01f, 4, 0.0) == 0);
    CHECK(hsc_tsdf_carve(nullptr, nullptr, nullptr, 1, 1, 1) == -1);
    CHECK(hsc_tsdf_create(0, 0.1) == nullptr);   // CO-13: voxel_size <= 0 / truncation <= 0 refused
    CHECK(hsc_tsdf_create(-1, 0.1) == nullptr);
    CHECK(hsc_tsdf_create(0.01, -1) == nullptr);
    CHECK(hsc_tsdf_create(0.01, 0.0) == nullptr);
    CHECK(hsc_tsdf_extract(nullptr, 0, nullptr) == -1);
    long long nv = -1;
    CHECK(hsc_tsdf_extract(nullptr, 0, &nv) == -1);
    CHECK(hsc_tsdf_block_count(nullptr) == -1);
    hsc_tsdf_integrate(nullptr, nullptr, nullptr, 1, 2.0f);
    hsc_tsdf_integrate_levels(nullptr, nullptr, nullptr, 1, 2.0f, nullptr);
    hsc_tsdf_destroy(nullptr);  // must not crash
    hsc_tsdf_copy_mesh(nullptr, nullptr, nullptr);
    hsc_census5x5(nullptr, 10, 10, 10, nullptr);  // must not crash
    CHECK(hsc_capture_write_frame(nullptr, "0", nullptr, nullptr, 0) == 0);
    CHECK(hsc_capture_write_sensor(nullptr, nullptr, 0) == 0);
    CHECK(hsc_capture_close(nullptr, nullptr, 0) == 0);
    CHECK(hsc_capture_open(nullptr, "lib", "{}", "{}", 0, "r") == nullptr);
    void* tsdf = hsc_tsdf_create(0.01, 0.04);
    CHECK(tsdf != nullptr);
    hsc_tsdf_destroy(tsdf);
    return check::finish("test_bughunt_capi");
}
