#include "effects/deformation/mouth-deformation.hpp"

#include "filter/settings.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace face_lock {
namespace {

constexpr float kMaxMouthLogGain = 0.32f;
constexpr float kPi = std::numbers::pi_v<float>;

float lpf_alpha(float cutoff_hz, float dt_sec) {
  if (cutoff_hz <= 0.0f || dt_sec <= 0.0f) return 1.0f;
  const float tau = 1.0f / (2.0f * kPi * cutoff_hz);
  return std::clamp(dt_sec / (dt_sec + tau), 0.0f, 1.0f);
}

bool is_mouth_enabled(const FilterSettings& s) {
  if (!s.fx_reshape_enabled || s.fx_reshape_strength <= 0.001f) return false;
  return std::abs(s.fx_lip_size) > 0.001f ||
         std::abs(s.fx_lip_thickness) > 0.001f ||
         std::abs(s.fx_mouth_width) > 0.001f;
}

} // namespace

EffectDescriptor MouthDeformationEffect::describe() const {
  return {"fx4.mouth_deformation", "Lips & Mouth Reshaping"};
}

TrackingRequirements MouthDeformationEffect::requirements(const FilterSettings& settings) const {
  TrackingRequirements req{};
  if (is_mouth_enabled(settings)) {
    req.need_landmarks = true;
    req.need_pose = true;
  }
  return req;
}

void MouthDeformationEffect::reset() {
  initialized_ = false;
  smooth_rx_ = 0.0f;
  smooth_ry_ = 0.0f;
  smooth_gx_ = 0.0f;
  smooth_gy_ = 0.0f;
  params_ = {};
}

void MouthDeformationEffect::update(const FaceTrackingFrame& tracking,
                                    const FrameTiming& timing,
                                    const FilterSettings& settings) {
  if (!is_mouth_enabled(settings)) {
    params_.active = false;
    return;
  }

  const TrackedFace* face = tracking.primary_face();
  if (!face || !face->landmarks_valid || !face->semantic.mouth.valid) {
    const float fade_a = lpf_alpha(6.0f, timing.dt_sec);
    smooth_gx_ *= (1.0f - fade_a);
    smooth_gy_ *= (1.0f - fade_a);
    params_.log_gain_x = smooth_gx_;
    params_.log_gain_y = smooth_gy_;
    params_.active = (std::abs(smooth_gx_) > 0.002f || std::abs(smooth_gy_) > 0.002f);
    return;
  }

  const SemanticMouth& mouth = face->semantic.mouth;
  float ux = mouth.left_corner.x - mouth.right_corner.x;
  float uy = mouth.left_corner.y - mouth.right_corner.y;
  const float ulen = std::hypot(ux, uy);
  if (ulen <= 2.0f) {
    params_.active = false;
    return;
  }
  ux /= ulen;
  uy /= ulen;
  if (ux < 0.0f) {
    ux = -ux;
    uy = -uy;
  }
  const Vec2 u_axis{ux, uy};
  const Vec2 v_axis{-uy, ux};

  const float target_rx = std::max(0.85f * mouth.width_px, 10.0f);
  const float target_ry = std::max(std::max(1.35f * mouth.height_px, 0.36f * mouth.width_px), 8.0f);

  const float abs_yaw_deg = std::abs(face->geometry.yaw_rad) * (180.0f / kPi);
  const float pose_vis = 1.0f - 0.65f * std::clamp((abs_yaw_deg - 35.0f) / 35.0f, 0.0f, 1.0f);
  const float conf_scale = std::clamp((mouth.confidence - 0.10f) / 0.45f, 0.0f, 1.0f);
  // Gently attenuate vertical lip thickness when mouth opens wide so teeth stay natural
  const float open_atten = 1.0f - 0.50f * std::clamp((mouth.openness_ratio - 0.18f) / 0.25f, 0.0f, 1.0f);

  const float eff = settings.fx_reshape_strength * pose_vis * conf_scale;
  const float gx_raw = std::clamp(0.75f * settings.fx_lip_size + settings.fx_mouth_width, -1.25f, 1.25f);
  const float gy_raw = std::clamp(settings.fx_lip_size + settings.fx_lip_thickness, -1.25f, 1.25f);

  const float target_gx = std::clamp(gx_raw * eff * kMaxMouthLogGain, -0.36f, 0.36f);
  const float target_gy = std::clamp(gy_raw * eff * open_atten * kMaxMouthLogGain, -0.36f, 0.36f);

  if (!initialized_) {
    smooth_rx_ = target_rx;
    smooth_ry_ = target_ry;
    smooth_gx_ = target_gx;
    smooth_gy_ = target_gy;
    initialized_ = true;
  } else {
    const float a_rad = lpf_alpha(4.0f, timing.dt_sec);
    const float a_gain = lpf_alpha(12.0f, timing.dt_sec);
    smooth_rx_ += a_rad * (target_rx - smooth_rx_);
    smooth_ry_ += a_rad * (target_ry - smooth_ry_);
    smooth_gx_ += a_gain * (target_gx - smooth_gx_);
    smooth_gy_ += a_gain * (target_gy - smooth_gy_);
  }

  params_.center_px = mouth.center;
  params_.u_axis = u_axis;
  params_.v_axis = v_axis;
  params_.radius_x = smooth_rx_;
  params_.radius_y = smooth_ry_;
  params_.log_gain_x = smooth_gx_;
  params_.log_gain_y = smooth_gy_;
  params_.confidence = mouth.confidence;
  params_.active = (std::abs(smooth_gx_) > 0.002f || std::abs(smooth_gy_) > 0.002f);
}

void MouthDeformationEffect::contribute_reshape(ReshapeShaderParams& out_params) const {
  out_params.mouth = params_;
  if (params_.active) {
    out_params.mouth_active = true;
    out_params.active = true;
  }
}

} // namespace face_lock
