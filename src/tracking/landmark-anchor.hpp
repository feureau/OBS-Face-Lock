#pragma once

#include "tracking/types.hpp"

#include <array>
#include <cstdint>
#include <utility>

namespace face_lock {

struct PoseAngles {
  float yaw_rad = 0.0f;
  float pitch_rad = 0.0f;
  float roll_rad = 0.0f; // screen-space clockwise roll
  std::array<float, 9> rot_col_major{};
  bool valid = false;
};

// Normalizes and validates an NvAR_Quaternion (OpenGL column-major convention)
// and extracts yaw, pitch, and screen-space clockwise roll.
PoseAngles extract_pose_angles(const Quaternion& q);

// Computes aspect-preserving inference dimensions for a target long edge (0 = native).
std::pair<uint32_t, uint32_t> compute_inference_dimensions(uint32_t src_w,
                                                           uint32_t src_h,
                                                           int target_long_edge);

// Extracts pose-aware rigid facial anchor, pose-independent apparent face height,
// and in-plane roll with independent confidence & validity flags.
// Supports 68-point and 126-point topologies from NVIDIA AR SDK FeatureVertexName.cpp.
Geometry extract_face_geometry(
    const FaceSample& sample,
    TrackingAnchor anchor_mode,
    float min_avg_confidence = 0.15f,
    StabilizationGeometry geometry_mode = StabilizationGeometry::Rigid10,
    bool compute_landmark_weights = true);

} // namespace face_lock
