#include "effects/deformation/eye-deformation.hpp"

#include "filter/settings.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace face_lock {
namespace {

constexpr float kMaxEyeLogGain = 0.42f;
constexpr float kMaxEyeShiftFrac = 0.14f; // Max eye spacing/vertical shift as fraction of eye radius
constexpr float kMaxEyeTiltRad = 8.0f * (std::numbers::pi_v<float> / 180.0f);
constexpr float kPi = std::numbers::pi_v<float>;

float lpf_alpha(float cutoff_hz, float dt_sec) {
  if (cutoff_hz <= 0.0f || dt_sec <= 0.0f) return 1.0f;
  const float tau = 1.0f / (2.0f * kPi * cutoff_hz);
  return std::clamp(dt_sec / (dt_sec + tau), 0.0f, 1.0f);
}

bool is_eye_enabled(const FilterSettings& s) {
  if (!s.fx_reshape_enabled || s.fx_reshape_strength <= 0.001f) return false;
  const bool size_on = s.fx_eye_independent
                           ? (std::abs(s.fx_eye_left_size) > 0.001f || std::abs(s.fx_eye_right_size) > 0.001f)
                           : (std::abs(s.fx_eye_size) > 0.001f);
  return size_on ||
         std::abs(s.fx_eye_spacing) > 0.001f ||
         std::abs(s.fx_eye_vertical) > 0.001f ||
         std::abs(s.fx_eye_width) > 0.001f ||
         std::abs(s.fx_eye_height) > 0.001f ||
         std::abs(s.fx_eye_tilt) > 0.001f;
}

} // namespace

EffectDescriptor EyeDeformationEffect::describe() const {
  return {"fx1.eye_deformation", "Eye Enlargement, Positioning & Shape"};
}

TrackingRequirements EyeDeformationEffect::requirements(const FilterSettings& settings) const {
  TrackingRequirements req{};
  if (is_eye_enabled(settings)) {
    req.need_landmarks = true;
    req.need_pose = true;
  }
  return req;
}

void EyeDeformationEffect::reset() {
  right_eye_ = {};
  left_eye_ = {};
}

void EyeDeformationEffect::update(const FaceTrackingFrame& tracking,
                                  const FrameTiming& timing,
                                  const FilterSettings& settings) {
  if (!is_eye_enabled(settings)) {
    right_eye_.params.active = false;
    left_eye_.params.active = false;
    return;
  }

  const TrackedFace* face = tracking.primary_face();
  if (!face || !face->landmarks_valid) {
    const float fade_a = lpf_alpha(6.0f, timing.dt_sec);
    auto fade_eye = [&](EyeState& st) {
      st.smooth_gx *= (1.0f - fade_a);
      st.smooth_gy *= (1.0f - fade_a);
      st.smooth_sx *= (1.0f - fade_a);
      st.smooth_sy *= (1.0f - fade_a);
      st.smooth_tilt *= (1.0f - fade_a);
      st.params.log_gain_x = st.smooth_gx;
      st.params.log_gain_y = st.smooth_gy;
      st.params.inv_shift_px = {st.smooth_sx, st.smooth_sy};
      st.params.tilt_rad = st.smooth_tilt;
      st.params.active = (std::abs(st.smooth_gx) > 0.002f || std::abs(st.smooth_gy) > 0.002f ||
                          std::hypot(st.smooth_sx, st.smooth_sy) > 0.1f ||
                          std::abs(st.smooth_tilt) > 0.002f);
    };
    fade_eye(right_eye_);
    fade_eye(left_eye_);
    return;
  }

  const float yaw_deg = face->geometry.yaw_rad * (180.0f / kPi);
  const float raw_r_pct = settings.fx_eye_independent ? settings.fx_eye_right_size : settings.fx_eye_size;
  const float raw_l_pct = settings.fx_eye_independent ? settings.fx_eye_left_size : settings.fx_eye_size;

  auto update_one = [&](const SemanticEye& eye, float size_pct, bool is_left_anatomical, EyeState& st) {
    if (!eye.valid) {
      st.params.active = false;
      return;
    }

    float ux = eye.inner_corner.x - eye.outer_corner.x;
    float uy = eye.inner_corner.y - eye.outer_corner.y;
    const float ulen = std::hypot(ux, uy);
    if (ulen <= 1.0f) {
      st.params.active = false;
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

    const float target_rx = std::max(1.20f * eye.width_px, 6.0f);
    const float target_ry = std::max(0.95f * eye.width_px, 5.0f);

    float pose_vis = 1.0f;
    const bool occluded_side = (is_left_anatomical && yaw_deg > 25.0f) ||
                               (!is_left_anatomical && yaw_deg < -25.0f);
    if (occluded_side) {
      const float t = std::clamp((std::abs(yaw_deg) - 25.0f) / 40.0f, 0.0f, 1.0f);
      pose_vis = 1.0f - 0.85f * t;
    } else if (std::abs(yaw_deg) > 45.0f) {
      const float t = std::clamp((std::abs(yaw_deg) - 45.0f) / 30.0f, 0.0f, 1.0f);
      pose_vis = 1.0f - 0.50f * t;
    }

    const float conf_scale = std::clamp((eye.confidence - 0.10f) / 0.45f, 0.0f, 1.0f);
    const float eff = settings.fx_reshape_strength * pose_vis * conf_scale;

    const float gx_raw = std::clamp(size_pct + 0.70f * settings.fx_eye_width, -1.15f, 1.15f);
    const float gy_raw = std::clamp(size_pct + 0.70f * settings.fx_eye_height, -1.15f, 1.15f);
    const float target_gx = std::clamp(gx_raw * eff * kMaxEyeLogGain, -0.45f, 0.45f);
    const float target_gy = std::clamp(gy_raw * eff * kMaxEyeLogGain, -0.45f, 0.45f);

    // Eye Spacing: right eye is viewer-left (-u_axis), left eye is viewer-right (+u_axis).
    // Moving apparent eyes farther apart (+fx_eye_spacing) moves right eye -u and left eye +u,
    // so inverse texture coordinate shifts in the opposite direction (+u for right, -u for left).
    const float spacing_sign = is_left_anatomical ? -1.0f : 1.0f;
    const float shift_u = spacing_sign * std::clamp(settings.fx_eye_spacing, -1.0f, 1.0f) *
                          eff * (kMaxEyeShiftFrac * target_rx);
    // Eye Vertical Position: +fx_eye_vertical lifts eyes upward (-v_axis), so inverse shifts +v.
    const float shift_v = std::clamp(settings.fx_eye_vertical, -1.0f, 1.0f) *
                          eff * (kMaxEyeShiftFrac * target_ry);
    const float target_sx = u_axis.x * shift_u + v_axis.x * shift_v;
    const float target_sy = u_axis.y * shift_u + v_axis.y * shift_v;

    // Symmetric bilateral eye tilt (right tilts opposite to left for cat-eye / doe-eye)
    const float tilt_sign = is_left_anatomical ? 1.0f : -1.0f;
    const float target_tilt = tilt_sign * std::clamp(settings.fx_eye_tilt, -1.0f, 1.0f) *
                              eff * kMaxEyeTiltRad;

    if (!st.initialized) {
      st.smooth_rx = target_rx;
      st.smooth_ry = target_ry;
      st.smooth_gx = target_gx;
      st.smooth_gy = target_gy;
      st.smooth_sx = target_sx;
      st.smooth_sy = target_sy;
      st.smooth_tilt = target_tilt;
      st.initialized = true;
    } else {
      const float a_rad = lpf_alpha(2.5f, timing.dt_sec);
      const float a_gain = lpf_alpha(10.0f, timing.dt_sec);
      st.smooth_rx += a_rad * (target_rx - st.smooth_rx);
      st.smooth_ry += a_rad * (target_ry - st.smooth_ry);
      st.smooth_gx += a_gain * (target_gx - st.smooth_gx);
      st.smooth_gy += a_gain * (target_gy - st.smooth_gy);
      st.smooth_sx += a_gain * (target_sx - st.smooth_sx);
      st.smooth_sy += a_gain * (target_sy - st.smooth_sy);
      st.smooth_tilt += a_gain * (target_tilt - st.smooth_tilt);
    }

    st.params.center_px = eye.center;
    st.params.u_axis = u_axis;
    st.params.v_axis = v_axis;
    st.params.radius_x = st.smooth_rx;
    st.params.radius_y = st.smooth_ry;
    st.params.log_gain_x = st.smooth_gx;
    st.params.log_gain_y = st.smooth_gy;
    st.params.inv_shift_px = {st.smooth_sx, st.smooth_sy};
    st.params.tilt_rad = st.smooth_tilt;
    st.params.confidence = eye.confidence;
    st.params.active = (std::abs(st.smooth_gx) > 0.002f || std::abs(st.smooth_gy) > 0.002f ||
                        std::hypot(st.smooth_sx, st.smooth_sy) > 0.1f ||
                        std::abs(st.smooth_tilt) > 0.002f);
  };

  update_one(face->semantic.right_eye, raw_r_pct, false, right_eye_);
  update_one(face->semantic.left_eye, raw_l_pct, true, left_eye_);
}

void EyeDeformationEffect::contribute_reshape(ReshapeShaderParams& out_params) const {
  out_params.right_eye = right_eye_.params;
  out_params.left_eye = left_eye_.params;
  if (right_eye_.params.active || left_eye_.params.active) {
    out_params.eyes_active = true;
    out_params.active = true;
  }
}

} // namespace face_lock
