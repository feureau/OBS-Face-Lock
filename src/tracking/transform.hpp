#pragma once

#include "filter/settings.hpp"
#include "tracking/types.hpp"

#include <cstdint>

namespace face_lock {

float compute_base_scale(uint32_t source_w, uint32_t source_h, uint32_t out_w, uint32_t out_h);

Transform compute_transform(uint32_t source_w,
                            uint32_t source_h,
                            uint32_t out_w,
                            uint32_t out_h,
                            const FilterSettings& settings,
                            Vec2 anchor_px,
                            bool has_valid_face,
                            float scale_correction,
                            bool scale_saturated,
                            float theta_rad,
                            bool roll_saturated);

// Baseline transform (manual zoom centered on canvas, no face lock)
Transform compute_baseline_transform(uint32_t source_w,
                                     uint32_t source_h,
                                     uint32_t out_w,
                                     uint32_t out_h,
                                     const FilterSettings& settings);

} // namespace face_lock
