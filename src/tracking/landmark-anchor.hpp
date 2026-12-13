#pragma once

#include "tracking/types.hpp"

#include <cstdint>
#include <utility>

namespace face_lock {

// Computes aspect-preserving inference dimensions for a target long edge (0 = native).
// Never upscales if the source is already smaller than target_long_edge.
// Rounds to even dimensions >= 64.
std::pair<uint32_t, uint32_t> compute_inference_dimensions(uint32_t src_w,
                                                           uint32_t src_h,
                                                           int target_long_edge);

// Extracts rigid facial anchor, apparent face height, and in-plane roll (radians,
// positive clockwise in top-left-origin screen coordinates) from a FaceSample.
// Supports 68-point and 126-point topologies from NVIDIA AR SDK FeatureVertexName.cpp.
Geometry extract_face_geometry(const FaceSample& sample,
                               TrackingAnchor anchor_mode,
                               float min_avg_confidence = 0.15f);

} // namespace face_lock
