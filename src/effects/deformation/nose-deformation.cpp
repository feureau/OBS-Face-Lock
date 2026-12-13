#include "effects/deformation/nose-deformation.hpp"

#include "filter/settings.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace face_lock {
namespace {

constexpr float kMaxNoseLogGain = 0.36f; // Foldover-free anisotropic nasal scaling
constexpr float kPi = std::numbers::pi_v<float>;

float lpf_alpha(float cutoff_hz, float dt_sec) {
  if (cutoff_hz <= 0.0f || dt_sec <= 0.0f) return 1.0f;
  const float tau = 1.0f / (2.0f * kPi * cutoff_hz);
  return std::clamp(dt_sec / (dt_sec + tau), 0.0f, 1.0f);
}

bool is_nose_enabled(const FilterSettings& s) {
  if (!s.fx_reshape_enabled || s.fx_reshape_strength <= 0.001f) return false;
  return std::abs(s.fx_nose_size) > 0.001f ||
         std::abs(s.fx_nose_width) > 0.001f ||
         std::abs(s.fx_nose_length) > 0.001f;
}

} // namespace

EffectDescriptor NoseDeformationEffect::describe() const {
  return {"fx2.nose_deformation", "Nose Reshaping"};
}

TrackingRequirements NoseDeformationEffect::requirements(const FilterSettings& settings) const {
  TrackingRequirements req{};
  if (is_nose_enabled(settings)) {
    req.need_landmarks = true;
    req.need_pose = true;
  }
  return req;
}

void NoseDeformationEffect::reset() {
  initialized_ = false;
  smooth_rx_ = 0.0f;
  smooth_ry_ = 0.0f;
  smooth_gain_x_ = 0.0f;
  smooth_gain_y_ = 0.0f;
  params_ = {};
}

void NoseDeformationEffect::update(const FaceTrackingFrame& tracking,
                                   const FrameTiming& timing,
                                   const FilterSettings& settings) {
  if (!is_nose_enabled(settings)) {
    params_.active = false;
    return;
  }

  const TrackedFace* face = tracking.primary_face();
  if (!face || !face->landmarks_valid || !face->semantic.nose.valid) {
    const float fade_a = lpf_alpha(6.0f, timing.dt_sec);
    smooth_gain_x_ *= (1.0f - fade_a);
    smooth_gain_y_ *= (1.0f - fade_a);
    params_.log_gain_x = smooth_gain_x_;
    params_.log_gain_y = smooth_gain_y_;
    params_.active = (std::abs(params_.log_gain_x) > 0.002f || std::abs(params_.log_gain_y) > 0.002f);
    return;
  }

  const SemanticNose& nose = face->semantic.nose;
  float vx = nose.subnasale.x - nose.bridge_top.x;
  float vy = nose.subnasale.y - nose.bridge_top.y;
  const float vlen = std::hypot(vx, vy);
  if (vlen <= 2.0f) {
    params_.active = false;
    return;
  }
  vx /= vlen;
  vy /= vlen;
  const Vec2 v_axis{vx, vy};
  const Vec2 u_axis{vy, -vx}; // Perpendicular lateral axis

  const float target_rx = std::max(1.25f * nose.width_px, 8.0f);
  const float target_ry = std::max(0.85f * nose.length_px, 8.0f);

  const float abs_yaw_deg = std::abs(face->geometry.yaw_rad) * (180.0f / kPi);
  const float yaw_atten_x = 1.0f - 0.65f * std::clamp((abs_yaw_deg - 30.0f) / 40.0f, 0.0f, 1.0f);
  const float yaw_atten_y = 1.0f - 0.45f * std::clamp((abs_yaw_deg - 40.0f) / 35.0f, 0.0f, 1.0f);
  const float conf_scale = std::clamp((nose.confidence - 0.10f) / 0.45f, 0.0f, 1.0f);

  const float gx_raw = std::clamp(settings.fx_nose_size + settings.fx_nose_width, -1.25f, 1.25f);
  const float gy_raw = std::clamp(settings.fx_nose_size + settings.fx_nose_length, -1.25f, 1.25f);
  const float target_gx = std::clamp(gx_raw * settings.fx_reshape_strength * kMaxNoseLogGain *
                                         yaw_atten_x * conf_scale,
                                     -0.42f, 0.42f);
  const float target_gy = std::clamp(gy_raw * settings.fx_reshape_strength * kMaxNoseLogGain *
                                         yaw_atten_y * conf_scale,
                                     -0.42f, 0.42f);

  if (!initialized_) {
    smooth_rx_ = target_rx;
    smooth_ry_ = target_ry;
    smooth_gain_x_ = target_gx;
    smooth_gain_y_ = target_gy;
    initialized_ = true;
  } else {
    const float a_rad = lpf_alpha(3.0f, timing.dt_sec);
    const float a_gain = lpf_alpha(10.0f, timing.dt_sec);
    smooth_rx_ += a_rad * (target_rx - smooth_rx_);
    smooth_ry_ += a_rad * (target_ry - smooth_ry_);
    smooth_gain_x_ += a_gain * (target_gx - smooth_gain_x_);
    smooth_gain_y_ += a_gain * (target_gy - smooth_gain_y_);
  }

  params_.center_px = nose.center;
  params_.u_axis = u_axis;
  params_.v_axis = v_axis;
  params_.radius_x = smooth_rx_;
  params_.radius_y = smooth_ry_;
  params_.log_gain_x = smooth_gain_x_;
  params_.log_gain_y = smooth_gain_y_;
  params_.confidence = nose.confidence;
  params_.active = (std::abs(params_.log_gain_x) > 0.002f || std::abs(params_.log_gain_y) > 0.002f);
}

void NoseDeformationEffect::contribute_reshape(ReshapeShaderParams& out_params) const {
  out_params.nose = params_;
  if (params_.active) {
    out_params.nose_active = true;
    out_params.active = true;
  }
}

} // namespace face_lock
