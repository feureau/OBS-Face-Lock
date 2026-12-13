#include "tracking/transform.hpp"

#include "tracking/edge-solver.hpp"

#include <algorithm>
#include <cmath>

namespace face_lock {
namespace {

Mat2 invert_mat2_safe(const Mat2& m) {
  const float det = m.m00 * m.m11 - m.m01 * m.m10;
  if (!std::isfinite(det) || std::abs(det) < 1e-12f) {
    return {1.0f, 0.0f, 0.0f, 1.0f};
  }
  const float inv_det = 1.0f / det;
  return {
      m.m11 * inv_det,
      -m.m01 * inv_det,
      -m.m10 * inv_det,
      m.m00 * inv_det,
  };
}

} // namespace

float compute_base_scale(uint32_t source_w, uint32_t source_h, uint32_t out_w, uint32_t out_h) {
  if (source_w == 0 || source_h == 0 || out_w == 0 || out_h == 0) {
    return 1.0f;
  }
  if (source_w == out_w && source_h == out_h) {
    return 1.0f;
  }
  const float sx = static_cast<float>(out_w) / static_cast<float>(source_w);
  const float sy = static_cast<float>(out_h) / static_cast<float>(source_h);
  return std::min(sx, sy);
}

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
                            bool roll_saturated) {
  Transform out{};
  if (source_w == 0 || source_h == 0 || out_w == 0 || out_h == 0) {
    return out;
  }

  const float W = static_cast<float>(source_w);
  const float H = static_cast<float>(source_h);
  const float Ow = static_cast<float>(out_w);
  const float Oh = static_cast<float>(out_h);
  const Vec2 Icenter{0.5f * W, 0.5f * H};
  const Vec2 Ocenter{0.5f * Ow, 0.5f * Oh};

  const float b = compute_base_scale(source_w, source_h, out_w, out_h);
  const float z = std::isfinite(settings.zoom) && settings.zoom > 0.0f ? settings.zoom : 1.0f;

  const bool any_lock = settings.lock_position || settings.lock_scale || settings.lock_rotation;
  const bool use_face = has_valid_face && any_lock && std::isfinite(anchor_px.x) && std::isfinite(anchor_px.y);

  Vec2 effective_anchor = Icenter;
  Vec2 target = Ocenter;
  float c = 1.0f;
  float theta = 0.0f;

  if (use_face) {
    effective_anchor = anchor_px;
    c = (settings.lock_scale && std::isfinite(scale_correction) && scale_correction > 0.0f)
            ? scale_correction
            : 1.0f;
    theta = (settings.lock_rotation && std::isfinite(theta_rad)) ? theta_rad : 0.0f;

    if (settings.lock_position) {
      target = {settings.target_x * Ow, settings.target_y * Oh};
    } else {
      // Scale/roll only: pivot around the baseline manually zoomed anchor location
      // (mirrored horizontally around output center if mirror_horizontal is enabled).
      const float dx = b * z * (effective_anchor.x - Icenter.x);
      target = {
          Ocenter.x + (settings.mirror_horizontal ? -dx : dx),
          Ocenter.y + b * z * (effective_anchor.y - Icenter.y),
      };
    }
  }

  EdgeSolveInput edge_in{};
  edge_in.source_width = source_w;
  edge_in.source_height = source_h;
  edge_in.output_width = out_w;
  edge_in.output_height = out_h;
  edge_in.anchor_px = effective_anchor;
  edge_in.target_px = target;
  edge_in.base_scale = b;
  edge_in.zoom = z;
  edge_in.scale_correction = c;
  edge_in.theta_rad = theta;
  edge_in.mirror_horizontal = settings.mirror_horizontal;
  edge_in.edge_handling = settings.edge_handling;

  const EdgeSolveResult solved = solve_edge_handling(edge_in);
  out.linear = solved.linear;
  out.translation = solved.translation;
  out.inv_linear = invert_mat2_safe(out.linear);
  out.inv_offset = {
      -(out.inv_linear.m00 * out.translation.x + out.inv_linear.m01 * out.translation.y),
      -(out.inv_linear.m10 * out.translation.x + out.inv_linear.m11 * out.translation.y),
  };
  out.valid = std::isfinite(out.linear.m00) && std::isfinite(out.translation.x) &&
              std::isfinite(out.translation.y);
  out.clamp_infeasible = solved.clamp_infeasible;
  out.scale_saturated = scale_saturated;
  out.roll_saturated = roll_saturated;
  return out;
}

Transform compute_baseline_transform(uint32_t source_w,
                                     uint32_t source_h,
                                     uint32_t out_w,
                                     uint32_t out_h,
                                     const FilterSettings& settings) {
  return compute_transform(source_w, source_h, out_w, out_h, settings, {0.0f, 0.0f},
                           false, 1.0f, false, 0.0f, false);
}

} // namespace face_lock
