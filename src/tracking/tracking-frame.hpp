#pragma once

#include "tracking/landmark-mapping.hpp"
#include "tracking/types.hpp"

#include <cstdint>
#include <vector>

namespace face_lock {

struct TrackingRequirements {
  bool need_landmarks = false;
  bool need_pose = false;
  bool need_mesh = false;        // Reserved for FX9
  bool need_expressions = false; // Reserved for FX7/FX10
};

struct TrackingCapabilities {
  bool landmarks_68 = true;
  bool landmarks_126 = true;
  bool head_pose = true;
  bool face_mesh = false;
  bool expressions = false;
};

struct TrackedFace {
  uint64_t tracking_id = 0;
  const FaceSample* sample = nullptr;
  Geometry geometry{};
  SemanticLandmarks semantic{};
  float tracking_confidence = 0.0f;
  bool landmarks_valid = false;
  bool pose_valid = false;
};

struct FrameTiming {
  int64_t timestamp_ns = 0;
  float dt_sec = 0.0f;
  uint64_t epoch = 0;
  uint64_t render_tick = 0;
};

struct FaceTrackingFrame {
  uint64_t frame_id = 0;
  int64_t timestamp_ns = 0;
  uint32_t source_width = 0;
  uint32_t source_height = 0;
  uint32_t inference_width = 0;
  uint32_t inference_height = 0;
  std::vector<TrackedFace> faces;
  TrackingCapabilities capabilities{};
  double inference_ms = 0.0;
  double geometry_ms = 0.0;

  const TrackedFace* primary_face() const {
    return faces.empty() ? nullptr : &faces[0];
  }
};

} // namespace face_lock
