#pragma once

#include "tracking/types.hpp"

#include <cstdint>

namespace face_lock {

struct EdgeSolveInput {
  uint32_t source_width = 0;
  uint32_t source_height = 0;
  uint32_t output_width = 0;
  uint32_t output_height = 0;

  Vec2 anchor_px{};
  Vec2 target_px{};
  float base_scale = 1.0f;
  float zoom = 1.0f;
  float scale_correction = 1.0f;
  float theta_rad = 0.0f;
  bool mirror_horizontal = false;
  EdgeHandling edge_handling = EdgeHandling::Transparent;
};

struct EdgeSolveResult {
  Mat2 linear{};
  Vec2 translation{};
  bool clamp_infeasible = false;
  float used_scale_correction = 1.0f;
  float used_theta_rad = 0.0f;
};

EdgeSolveResult solve_edge_handling(const EdgeSolveInput& in);

} // namespace face_lock
