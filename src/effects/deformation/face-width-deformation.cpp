#include "effects/deformation/face-width-deformation.hpp"

#include "filter/settings.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace face_lock {
namespace {

constexpr float kMaxDisplacementFrac = 0.15f; // Strict foldover-free cap
constexpr float kMaxChinLogGainX = 0.34f;
constexpr float kMaxChinShiftFrac = 0.14f;
constexpr float kPi = std::numbers::pi_v<float>;

float lpf_alpha(float cutoff_hz, float dt_sec) {
  if (cutoff_hz <= 0.0f || dt_sec <= 0.0f) return 1.0f;
  const float tau = 1.0f / (2.0f * kPi * cutoff_hz);
  return std::clamp(dt_sec / (dt_sec + tau), 0.0f, 1.0f);
}

bool is_contour_enabled(const FilterSettings& s) {
  if (!s.fx_reshape_enabled || s.fx_reshape_strength <= 0.001f) return false;
  return std::abs(s.fx_face_width) > 0.001f ||
         std::abs(s.fx_cheek_width) > 0.001f ||
         std::abs(s.fx_lower_face_width) > 0.001f ||
         std::abs(s.fx_jaw_width) > 0.001f ||
         std::abs(s.fx_jaw_shape) > 0.001f ||
         std::abs(s.fx_cheekbone_width) > 0.001f ||
         std::abs(s.fx_chin_length) > 0.001f ||
         std::abs(s.fx_chin_width) > 0.001f;
}

} // namespace

EffectDescriptor FaceWidthDeformationEffect::describe() const {
  return {"fx3.face_width_deformation", "Face, Jaw, Cheekbone & Chin Reshaping"};
}

TrackingRequirements FaceWidthDeformationEffect::requirements(const FilterSettings& settings) const {
  TrackingRequirements req{};
  if (is_contour_enabled(settings)) {
    req.need_landmarks = true;
    req.need_pose = true;
  }
  return req;
}

void FaceWidthDeformationEffect::reset() {
  initialized_ = false;
  smooth_face_w_ = 0.0f;
  smooth_strength_.fill(0.0f);
  zones_.fill(ContourWarpZone{});
  smooth_chin_gx_ = 0.0f;
  smooth_chin_sy_ = 0.0f;
  chin_ = {};
}

void FaceWidthDeformationEffect::update(const FaceTrackingFrame& tracking,
                                        const FrameTiming& timing,
                                        const FilterSettings& settings) {
  if (!is_contour_enabled(settings)) {
    for (auto& z : zones_) z.active = false;
    chin_.active = false;
    return;
  }

  const TrackedFace* face = tracking.primary_face();
  if (!face || !face->landmarks_valid || !face->semantic.contour.valid || !face->semantic.nose.valid) {
    const float fade_a = lpf_alpha(6.0f, timing.dt_sec);
    for (size_t i = 0; i < 4; ++i) {
      smooth_strength_[i] *= (1.0f - fade_a);
      zones_[i].inv_disp_px.x *= (1.0f - fade_a);
      zones_[i].inv_disp_px.y *= (1.0f - fade_a);
      zones_[i].active = (std::hypot(zones_[i].inv_disp_px.x, zones_[i].inv_disp_px.y) > 0.1f);
    }
    smooth_chin_gx_ *= (1.0f - fade_a);
    smooth_chin_sy_ *= (1.0f - fade_a);
    chin_.log_gain_x = smooth_chin_gx_;
    chin_.inv_shift_px = {chin_.v_axis.x * smooth_chin_sy_, chin_.v_axis.y * smooth_chin_sy_};
    chin_.active = (std::abs(smooth_chin_gx_) > 0.002f || std::abs(smooth_chin_sy_) > 0.1f);
    return;
  }

  const SemanticContour& contour = face->semantic.contour;
  const SemanticNose& nose = face->semantic.nose;

  float vx = nose.subnasale.x - nose.bridge_top.x;
  float vy = nose.subnasale.y - nose.bridge_top.y;
  const float vlen = std::hypot(vx, vy);
  if (vlen <= 2.0f) {
    for (auto& z : zones_) z.active = false;
    chin_.active = false;
    return;
  }
  vx /= vlen;
  vy /= vlen;
  const Vec2 v_axis{vx, vy};
  Vec2 u_axis{vy, -vx};
  const float lr_dot = (contour.points[16].x - contour.points[0].x) * u_axis.x +
                       (contour.points[16].y - contour.points[0].y) * u_axis.y;
  if (lr_dot < 0.0f) {
    u_axis.x = -u_axis.x;
    u_axis.y = -u_axis.y;
  }

  const float raw_face_w = std::hypot(contour.points[14].x - contour.points[2].x,
                                      contour.points[14].y - contour.points[2].y);
  if (raw_face_w <= 8.0f) {
    for (auto& z : zones_) z.active = false;
    chin_.active = false;
    return;
  }

  const float yaw_deg = face->geometry.yaw_rad * (180.0f / kPi);
  const float abs_yaw_deg = std::abs(yaw_deg);

  float speech_atten = 1.0f;
  if (face->semantic.mouth.valid) {
    const float mar = face->semantic.mouth.openness_ratio;
    speech_atten = 1.0f - 0.35f * std::clamp((mar - 0.14f) / 0.22f, 0.0f, 1.0f);
  }

  // Cheekbone width affects upper/mid cheeks; jaw_width & jaw_shape modulate lower contour
  const float cheek_req = std::clamp(
      settings.fx_face_width + settings.fx_cheek_width + 0.65f * settings.fx_cheekbone_width,
      -1.25f, 1.25f);
  const float jaw_req = std::clamp(
      settings.fx_face_width + settings.fx_lower_face_width +
          0.75f * settings.fx_jaw_width + 0.45f * settings.fx_jaw_shape,
      -1.25f, 1.25f);

  const std::array<Vec2, 4> centers = {
      contour.right_cheek_center,
      contour.left_cheek_center,
      contour.right_jaw_center,
      contour.left_jaw_center,
  };
  const std::array<float, 4> reqs = {
      cheek_req,
      cheek_req,
      jaw_req * speech_atten,
      jaw_req * speech_atten,
  };
  const std::array<float, 4> outward_sign = {-1.0f, 1.0f, -1.0f, 1.0f};
  const std::array<bool, 4> is_left_side = {false, true, false, true};

  if (!initialized_) {
    smooth_face_w_ = raw_face_w;
  } else {
    smooth_face_w_ += lpf_alpha(3.0f, timing.dt_sec) * (raw_face_w - smooth_face_w_);
  }

  const float conf_scale = std::clamp((contour.confidence - 0.10f) / 0.45f, 0.0f, 1.0f);
  const float a_str = lpf_alpha(10.0f, timing.dt_sec);

  for (size_t i = 0; i < 4; ++i) {
    const float rx = std::max((i < 2 ? 0.25f : 0.23f) * smooth_face_w_, 10.0f);
    const float ry = std::max((i < 2 ? 0.34f : 0.32f) * smooth_face_w_, 12.0f);

    float pose_vis = 1.0f;
    const bool occluded_side = (is_left_side[i] && yaw_deg > 20.0f) ||
                               (!is_left_side[i] && yaw_deg < -20.0f);
    if (occluded_side) {
      const float t = std::clamp((abs_yaw_deg - 20.0f) / 35.0f, 0.0f, 1.0f);
      pose_vis = 1.0f - 0.90f * t;
    } else if (abs_yaw_deg > 45.0f) {
      const float t = std::clamp((abs_yaw_deg - 45.0f) / 30.0f, 0.0f, 1.0f);
      pose_vis = 1.0f - 0.45f * t;
    }

    const float target_s = std::clamp(reqs[i] * settings.fx_reshape_strength * pose_vis * conf_scale,
                                      -1.0f, 1.0f);
    if (!initialized_) {
      smooth_strength_[i] = target_s;
    } else {
      smooth_strength_[i] += a_str * (target_s - smooth_strength_[i]);
    }

    const float inv_mag = -outward_sign[i] * smooth_strength_[i] * (kMaxDisplacementFrac * rx);
    zones_[i].center_px = centers[i];
    zones_[i].u_axis = u_axis;
    zones_[i].v_axis = v_axis;
    zones_[i].radius_x = rx;
    zones_[i].radius_y = ry;
    zones_[i].inv_disp_px = {u_axis.x * inv_mag, u_axis.y * inv_mag};
    zones_[i].confidence = contour.confidence;
    zones_[i].active = (std::abs(inv_mag) > 0.1f);
  }

  // Chin Length & Width (FX4.1)
  const float chin_rx = std::max(0.28f * smooth_face_w_, 10.0f);
  const float chin_ry = std::max(0.22f * smooth_face_w_, 8.0f);
  const float chin_yaw_vis = 1.0f - 0.55f * std::clamp((abs_yaw_deg - 35.0f) / 35.0f, 0.0f, 1.0f);
  const float chin_eff = settings.fx_reshape_strength * chin_yaw_vis * conf_scale * speech_atten;
  const float target_chin_gx = std::clamp(settings.fx_chin_width, -1.0f, 1.0f) * chin_eff * kMaxChinLogGainX;
  // +fx_chin_length lengthens chin downward (+v_axis), so inverse samples upward (-v_axis)
  const float target_chin_sy = -std::clamp(settings.fx_chin_length, -1.0f, 1.0f) *
                               chin_eff * (kMaxChinShiftFrac * chin_ry);
  if (!initialized_) {
    smooth_chin_gx_ = target_chin_gx;
    smooth_chin_sy_ = target_chin_sy;
  } else {
    smooth_chin_gx_ += a_str * (target_chin_gx - smooth_chin_gx_);
    smooth_chin_sy_ += a_str * (target_chin_sy - smooth_chin_sy_);
  }

  chin_.center_px = {contour.chin.x - v_axis.x * (0.06f * smooth_face_w_),
                     contour.chin.y - v_axis.y * (0.06f * smooth_face_w_)};
  chin_.u_axis = u_axis;
  chin_.v_axis = v_axis;
  chin_.radius_x = chin_rx;
  chin_.radius_y = chin_ry;
  chin_.log_gain_x = smooth_chin_gx_;
  chin_.inv_shift_px = {v_axis.x * smooth_chin_sy_, v_axis.y * smooth_chin_sy_};
  chin_.confidence = contour.confidence;
  chin_.active = (std::abs(smooth_chin_gx_) > 0.002f || std::abs(smooth_chin_sy_) > 0.1f);

  initialized_ = true;
}

void FaceWidthDeformationEffect::contribute_reshape(ReshapeShaderParams& out_params) const {
  out_params.contour_zones = zones_;
  for (const auto& z : zones_) {
    if (z.active) {
      out_params.face_width_active = true;
      out_params.active = true;
      break;
    }
  }
  out_params.chin = chin_;
  if (chin_.active) {
    out_params.chin_active = true;
    out_params.active = true;
  }
}

} // namespace face_lock
