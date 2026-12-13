#include "effects/effect-stack.hpp"

#include "filter/settings.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace face_lock {
namespace {

Vec2 apply_eye_inverse(Vec2 p, const EyeWarpParams& e) {
  if (!e.active) return p;
  const float dx = p.x - e.center_px.x;
  const float dy = p.y - e.center_px.y;
  const float lx = dx * e.u_axis.x + dy * e.u_axis.y;
  const float ly = dx * e.v_axis.x + dy * e.v_axis.y;
  const float nx = lx / std::max(e.radius_x, 1.0f);
  const float ny = ly / std::max(e.radius_y, 1.0f);
  const float r2 = nx * nx + ny * ny;
  if (r2 >= 1.0f) return p;
  const float t = 1.0f - r2;
  const float w = t * t;

  float sx_local = lx * std::exp(-e.log_gain_x * w);
  float sy_local = ly * std::exp(-e.log_gain_y * w);
  if (std::abs(e.tilt_rad) > 0.001f) {
    const float ang = -e.tilt_rad * w;
    const float c = std::cos(ang);
    const float s = std::sin(ang);
    const float rx = sx_local * c - sy_local * s;
    const float ry = sx_local * s + sy_local * c;
    sx_local = rx;
    sy_local = ry;
  }
  return {e.center_px.x + sx_local * e.u_axis.x + sy_local * e.v_axis.x + e.inv_shift_px.x * w,
          e.center_px.y + sx_local * e.u_axis.y + sy_local * e.v_axis.y + e.inv_shift_px.y * w};
}

Vec2 apply_nose_inverse(Vec2 p, const NoseWarpParams& n) {
  if (!n.active) return p;
  const float dx = p.x - n.center_px.x;
  const float dy = p.y - n.center_px.y;
  const float lx = dx * n.u_axis.x + dy * n.u_axis.y;
  const float ly = dx * n.v_axis.x + dy * n.v_axis.y;
  const float nx = lx / std::max(n.radius_x, 1.0f);
  const float ny = ly / std::max(n.radius_y, 1.0f);
  const float r2 = nx * nx + ny * ny;
  if (r2 >= 1.0f) return p;
  const float t = 1.0f - r2;
  const float w = t * t;
  const float sx_local = lx * std::exp(-n.log_gain_x * w);
  const float sy_local = ly * std::exp(-n.log_gain_y * w);
  return {n.center_px.x + sx_local * n.u_axis.x + sy_local * n.v_axis.x,
          n.center_px.y + sx_local * n.u_axis.y + sy_local * n.v_axis.y};
}

Vec2 apply_mouth_inverse(Vec2 p, const MouthWarpParams& m) {
  if (!m.active) return p;
  const float dx = p.x - m.center_px.x;
  const float dy = p.y - m.center_px.y;
  const float lx = dx * m.u_axis.x + dy * m.u_axis.y;
  const float ly = dx * m.v_axis.x + dy * m.v_axis.y;
  const float nx = lx / std::max(m.radius_x, 1.0f);
  const float ny = ly / std::max(m.radius_y, 1.0f);
  const float r2 = nx * nx + ny * ny;
  if (r2 >= 1.0f) return p;
  const float t = 1.0f - r2;
  const float w = t * t;
  const float sx_local = lx * std::exp(-m.log_gain_x * w);
  const float sy_local = ly * std::exp(-m.log_gain_y * w);
  return {m.center_px.x + sx_local * m.u_axis.x + sy_local * m.v_axis.x,
          m.center_px.y + sx_local * m.u_axis.y + sy_local * m.v_axis.y};
}

Vec2 apply_chin_inverse(Vec2 p, const ChinWarpParams& c) {
  if (!c.active) return p;
  const float dx = p.x - c.center_px.x;
  const float dy = p.y - c.center_px.y;
  const float lx = dx * c.u_axis.x + dy * c.u_axis.y;
  const float ly = dx * c.v_axis.x + dy * c.v_axis.y;
  const float nx = lx / std::max(c.radius_x, 1.0f);
  const float ny = ly / std::max(c.radius_y, 1.0f);
  const float r2 = nx * nx + ny * ny;
  if (r2 >= 1.0f) return p;
  const float t = 1.0f - r2;
  const float w = t * t;
  const float sx_local = lx * std::exp(-c.log_gain_x * w);
  return {c.center_px.x + sx_local * c.u_axis.x + ly * c.v_axis.x + c.inv_shift_px.x * w,
          c.center_px.y + sx_local * c.u_axis.y + ly * c.v_axis.y + c.inv_shift_px.y * w};
}

Vec2 apply_contour_inverse(Vec2 p, const ContourWarpZone& z) {
  if (!z.active) return p;
  const float dx = p.x - z.center_px.x;
  const float dy = p.y - z.center_px.y;
  const float lx = dx * z.u_axis.x + dy * z.u_axis.y;
  const float ly = dx * z.v_axis.x + dy * z.v_axis.y;
  const float nx = lx / std::max(z.radius_x, 1.0f);
  const float ny = ly / std::max(z.radius_y, 1.0f);
  const float r2 = nx * nx + ny * ny;
  if (r2 >= 1.0f) return p;
  const float t = 1.0f - r2;
  const float w = t * t;
  return {p.x + z.inv_disp_px.x * w, p.y + z.inv_disp_px.y * w};
}

} // namespace

TrackingRequirements EffectStack::combined_requirements(const FilterSettings& settings,
                                                        bool stabilization_needs_tracking) const {
  TrackingRequirements req{};
  req.need_landmarks = stabilization_needs_tracking;
  req.need_pose = stabilization_needs_tracking;

  auto merge = [&](const TrackingRequirements& r) {
    req.need_landmarks = req.need_landmarks || r.need_landmarks;
    req.need_pose = req.need_pose || r.need_pose;
    req.need_mesh = req.need_mesh || r.need_mesh;
    req.need_expressions = req.need_expressions || r.need_expressions;
  };
  merge(eye_effect_.requirements(settings));
  merge(nose_effect_.requirements(settings));
  merge(face_width_effect_.requirements(settings));
  merge(mouth_effect_.requirements(settings));
  merge(beauty_effect_.requirements(settings));
  return req;
}

void EffectStack::update(const FaceTrackingFrame& tracking,
                         const FrameTiming& timing,
                         const FilterSettings& settings) {
  const auto t0 = std::chrono::steady_clock::now();
  reshape_params_ = {};
  diag_ = {};

  if (settings.fx_reshape_enabled && settings.fx_reshape_strength > 0.001f) {
    eye_effect_.update(tracking, timing, settings);
    nose_effect_.update(tracking, timing, settings);
    face_width_effect_.update(tracking, timing, settings);
    mouth_effect_.update(tracking, timing, settings);

    eye_effect_.contribute_reshape(reshape_params_);
    nose_effect_.contribute_reshape(reshape_params_);
    face_width_effect_.contribute_reshape(reshape_params_);
    mouth_effect_.contribute_reshape(reshape_params_);
  }

  beauty_effect_.update(tracking, timing, settings);

  diag_.reshape_active = reshape_params_.active;
  diag_.eyes_active = reshape_params_.eyes_active;
  diag_.nose_active = reshape_params_.nose_active;
  diag_.face_width_active = reshape_params_.face_width_active;
  diag_.mouth_active = reshape_params_.mouth_active;
  diag_.chin_active = reshape_params_.chin_active;
  diag_.beauty_active = beauty_effect_.params().active;
  diag_.beauty_smoothing_active = beauty_effect_.params().smoothing_active;
  diag_.update_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void EffectStack::reset() {
  eye_effect_.reset();
  nose_effect_.reset();
  face_width_effect_.reset();
  mouth_effect_.reset();
  beauty_effect_.reset();
  reshape_params_ = {};
  diag_ = {};
}

Vec2 apply_inverse_reshape_px(Vec2 src_px, const ReshapeShaderParams& params) {
  if (!params.active) return src_px;
  Vec2 p = src_px;
  if (params.face_width_active) {
    for (const auto& z : params.contour_zones) {
      p = apply_contour_inverse(p, z);
    }
  }
  if (params.chin_active) {
    p = apply_chin_inverse(p, params.chin);
  }
  if (params.mouth_active) {
    p = apply_mouth_inverse(p, params.mouth);
  }
  if (params.nose_active) {
    p = apply_nose_inverse(p, params.nose);
  }
  if (params.eyes_active) {
    p = apply_eye_inverse(p, params.right_eye);
    p = apply_eye_inverse(p, params.left_eye);
  }
  return p;
}

} // namespace face_lock
