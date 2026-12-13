#include "effects/deformation/eye-deformation.hpp"

#include "filter/settings.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace face_lock {
namespace {

constexpr float kMaxEyeLogGain = 0.42f; // ~1.52x max enlargement, ~0.66x min reduction (foldover-free)
constexpr float kPi = std::numbers::pi_v<float>;

float lpf_alpha(float cutoff_hz, float dt_sec) {
  if (cutoff_hz <= 0.0f || dt_sec <= 0.0f) return 1.0f;
  const float tau = 1.0f / (2.0f * kPi * cutoff_hz);
  return std::clamp(dt_sec / (dt_sec + tau), 0.0f, 1.0f);
}

bool is_eye_enabled(const FilterSettings& s) {
  if (!s.fx_reshape_enabled || s.fx_reshape_strength <= 0.001f) return false;
  if (s.fx_eye_independent) {
    return std::abs(s.fx_eye_left_size) > 0.001f || std::abs(s.fx_eye_right_size) > 0.001f;
  }
  return std::abs(s.fx_eye_size) > 0.001f;
}

} // namespace

EffectDescriptor EyeDeformationEffect::describe() const {
  return {"fx1.eye_deformation", "Eye Enlargement & Reduction"};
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
    // Smoothly fade out on tracking loss without leaving stale warps
    const float fade_a = lpf_alpha(6.0f, timing.dt_sec);
    right_eye_.smooth_conf_gain *= (1.0f - fade_a);
    left_eye_.smooth_conf_gain *= (1.0f - fade_a);
    right_eye_.params.log_gain *= (1.0f - fade_a);
    left_eye_.params.log_gain *= (1.0f - fade_a);
    right_eye_.params.active = std::abs(right_eye_.params.log_gain) > 0.002f;
    left_eye_.params.active = std::abs(left_eye_.params.log_gain) > 0.002f;
    return;
  }

  const float yaw_deg = face->geometry.yaw_rad * (180.0f / kPi);
  const float raw_r_pct = settings.fx_eye_independent ? settings.fx_eye_right_size : settings.fx_eye_size;
  const float raw_l_pct = settings.fx_eye_independent ? settings.fx_eye_left_size : settings.fx_eye_size;

  auto update_one = [&](const SemanticEye& eye, float slider_pct, bool is_left_anatomical, EyeState& st) {
    if (!eye.valid || std::abs(slider_pct) <= 0.001f) {
      st.params.active = false;
      st.params.log_gain = 0.0f;
      return;
    }

    // Oriented unit axes from inner-to-outer / outer-to-inner corners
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

    // Pose visibility attenuation for far-side occluded eye when |yaw| > 25 deg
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
    const float target_gain = std::clamp(slider_pct, -1.0f, 1.0f) * settings.fx_reshape_strength *
                              kMaxEyeLogGain * pose_vis * conf_scale;

    if (!st.initialized) {
      st.smooth_rx = target_rx;
      st.smooth_ry = target_ry;
      st.smooth_conf_gain = target_gain;
      st.initialized = true;
    } else {
      // Smooth radii gently (2.5 Hz) to avoid blink/jitter pulsation; keep gain responsive (10 Hz)
      const float a_rad = lpf_alpha(2.5f, timing.dt_sec);
      const float a_gain = lpf_alpha(10.0f, timing.dt_sec);
      st.smooth_rx += a_rad * (target_rx - st.smooth_rx);
      st.smooth_ry += a_rad * (target_ry - st.smooth_ry);
      st.smooth_conf_gain += a_gain * (target_gain - st.smooth_conf_gain);
    }

    st.params.center_px = eye.center;
    st.params.u_axis = u_axis;
    st.params.v_axis = v_axis;
    st.params.radius_x = st.smooth_rx;
    st.params.radius_y = st.smooth_ry;
    st.params.log_gain = st.smooth_conf_gain;
    st.params.confidence = eye.confidence;
    st.params.active = std::abs(st.params.log_gain) > 0.002f;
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
