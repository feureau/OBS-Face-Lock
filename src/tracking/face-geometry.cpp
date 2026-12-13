#include "tracking/face-geometry.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace face_lock {

float wrap_angle_pi(float rad) {
  if (!std::isfinite(rad)) {
    return 0.0f;
  }
  constexpr float kPi = std::numbers::pi_v<float>;
  constexpr float kTwoPi = 2.0f * kPi;
  float wrapped = std::fmod(rad + kPi, kTwoPi);
  if (wrapped < 0.0f) {
    wrapped += kTwoPi;
  }
  return wrapped - kPi;
}

void ScaleLockController::reset() {
  reference_size_px_.reset();
  was_enabled_ = false;
}

void ScaleLockController::recalibrate() {
  reference_size_px_.reset();
}

void ScaleLockController::on_target_switched() {
  reference_size_px_.reset();
}

ScaleLockController::Result ScaleLockController::update(const Geometry& geom,
                                                        const FilterSettings& settings,
                                                        float base_scale,
                                                        uint32_t output_height) {
  if (!settings.lock_scale) {
    was_enabled_ = false;
    return {1.0f, false};
  }

  if (!was_enabled_) {
    reference_size_px_.reset();
    was_enabled_ = true;
  }

  if (!geom.valid || !std::isfinite(geom.size_px) || geom.size_px <= 1e-3f ||
      !std::isfinite(base_scale) || base_scale <= 1e-6f || output_height == 0) {
    return {1.0f, false};
  }

  float raw_c = 1.0f;
  if (settings.scale_reference == ScaleReference::CaptureCurrent) {
    if (!reference_size_px_.has_value()) {
      reference_size_px_ = geom.size_px;
    }
    raw_c = (*reference_size_px_) / geom.size_px;
  } else {
    const float desired_out_px =
        settings.target_face_height * static_cast<float>(output_height);
    raw_c = desired_out_px / (base_scale * geom.size_px);
  }

  if (!std::isfinite(raw_c) || raw_c <= 0.0f) {
    return {1.0f, false};
  }

  const float clamped =
      std::clamp(raw_c, settings.scale_min_correction, settings.scale_max_correction);
  const bool saturated = (clamped != raw_c);
  return {clamped, saturated};
}

void RollLockController::reset() {
  reference_roll_rad_.reset();
  was_enabled_ = false;
}

void RollLockController::recalibrate() {
  reference_roll_rad_.reset();
}

void RollLockController::on_target_switched() {
  reference_roll_rad_.reset();
}

RollLockController::Result RollLockController::update(const Geometry& geom,
                                                      const FilterSettings& settings) {
  if (!settings.lock_rotation) {
    was_enabled_ = false;
    return {0.0f, false};
  }

  if (!was_enabled_) {
    reference_roll_rad_.reset();
    was_enabled_ = true;
  }

  if (!geom.valid || !std::isfinite(geom.roll_rad)) {
    return {0.0f, false};
  }

  float ref_roll = 0.0f;
  if (settings.rotation_reference == RotationReference::CaptureCurrent) {
    if (!reference_roll_rad_.has_value()) {
      reference_roll_rad_ = wrap_angle_pi(geom.roll_rad);
    }
    ref_roll = *reference_roll_rad_;
  }

  const float diff = wrap_angle_pi(ref_roll - geom.roll_rad);
  const float raw_theta = diff * settings.rotation_strength;
  const float max_rad =
      settings.rotation_max_degrees * (std::numbers::pi_v<float> / 180.0f);
  const float clamped = std::clamp(raw_theta, -max_rad, max_rad);
  const bool saturated = (clamped != raw_theta);
  return {clamped, saturated};
}

} // namespace face_lock
