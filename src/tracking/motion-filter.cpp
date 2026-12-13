#include "tracking/motion-filter.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace face_lock {
namespace {

float smoothing_alpha(float cutoff_hz, float dt_sec) {
  const float r = 2.0f * std::numbers::pi_v<float> * std::max(cutoff_hz, 1e-4f) * dt_sec;
  return 1.0f / (1.0f + 1.0f / std::max(r, 1e-6f));
}

Vec2 apply_deadzone_2d(Vec2 target, Vec2 current, float deadzone_px) {
  if (deadzone_px <= 0.0f) {
    return target;
  }
  const float dx = target.x - current.x;
  const float dy = target.y - current.y;
  const float dist = std::hypot(dx, dy);
  if (dist <= deadzone_px || dist < 1e-6f) {
    return current;
  }
  const float scale = (dist - deadzone_px) / dist;
  return {current.x + dx * scale, current.y + dy * scale};
}

} // namespace

void OneEuroFilter1D::reset() {
  initialized_ = false;
  x_prev_ = 0.0f;
  dx_prev_ = 0.0f;
}

float OneEuroFilter1D::filter(float x,
                              float dt_sec,
                              float min_cutoff_hz,
                              float beta,
                              float d_cutoff_hz) {
  if (!initialized_ || dt_sec <= 0.0f || !std::isfinite(dt_sec)) {
    initialized_ = true;
    x_prev_ = x;
    dx_prev_ = 0.0f;
    return x;
  }

  const float clamped_dt = std::clamp(dt_sec, 1e-4f, 0.25f);
  const float dx = (x - x_prev_) / clamped_dt;
  const float a_d = smoothing_alpha(d_cutoff_hz, clamped_dt);
  const float dx_hat = a_d * dx + (1.0f - a_d) * dx_prev_;

  const float cutoff = std::max(min_cutoff_hz, 0.05f) + std::max(beta, 0.0f) * std::abs(dx_hat);
  const float a = smoothing_alpha(cutoff, clamped_dt);
  const float x_hat = a * x + (1.0f - a) * x_prev_;

  x_prev_ = x_hat;
  dx_prev_ = dx_hat;
  return x_hat;
}

void OneEuroFilter2D::reset() {
  fx_.reset();
  fy_.reset();
}

Vec2 OneEuroFilter2D::filter(Vec2 v,
                             float dt_sec,
                             float min_cutoff_hz,
                             float beta,
                             float d_cutoff_hz) {
  return {
      fx_.filter(v.x, dt_sec, min_cutoff_hz, beta, d_cutoff_hz),
      fy_.filter(v.y, dt_sec, min_cutoff_hz, beta, d_cutoff_hz),
  };
}

void CriticallyDampedSpring2D::reset(Vec2 pos) {
  initialized_ = true;
  pos_ = pos;
  vel_ = {0.0f, 0.0f};
}

Vec2 CriticallyDampedSpring2D::update(Vec2 target, float dt_sec, float response_time_sec) {
  if (!initialized_ || dt_sec <= 0.0f || !std::isfinite(dt_sec)) {
    reset(target);
    return target;
  }

  const float clamped_dt = std::clamp(dt_sec, 1e-4f, 0.25f);
  const float resp = std::max(response_time_sec, 1e-3f);
  // omega = 2 / response_time gives smooth critically damped convergence in ~response_time
  const float omega = 4.0f / resp;
  const float exp_term = std::exp(-omega * clamped_dt);

  auto step_axis = [&](float x, float& y, float& v) {
    const float e = y - x;
    const float j = v + omega * e;
    y = x + (e + j * clamped_dt) * exp_term;
    v = (v - omega * j * clamped_dt) * exp_term;
  };

  step_axis(target.x, pos_.x, vel_.x);
  step_axis(target.y, pos_.y, vel_.y);
  return pos_;
}

void MotionController::reset(uint64_t generation) {
  generation_ = generation;
  state_ = TrackingState::Acquiring;
  last_timestamp_ns_ = 0;
  lost_since_ns_ = 0;
  returning_since_ns_ = 0;
  last_anchor_px_ = {};
  return_start_anchor_px_ = {};
  last_scale_correction_ = 1.0f;
  return_start_scale_ = 1.0f;
  last_theta_rad_ = 0.0f;
  return_start_theta_ = 0.0f;
  has_held_pose_ = false;
  one_euro_norm_.reset();
  spring_px_.reset();
}

MotionOutput MotionController::update(uint64_t generation,
                                      int64_t timestamp_ns,
                                      uint32_t source_w,
                                      uint32_t source_h,
                                      bool has_measurement,
                                      Vec2 measured_anchor_px,
                                      float measured_scale_correction,
                                      float measured_theta_rad,
                                      const FilterSettings& settings) {
  if (generation != generation_) {
    reset(generation);
  }
  if (state_ == TrackingState::Uninitialized) {
    state_ = TrackingState::Acquiring;
  }

  if (settings.tracking_mode != last_mode_) {
    last_mode_ = settings.tracking_mode;
    if (has_held_pose_) {
      one_euro_norm_.reset();
      spring_px_.reset(last_anchor_px_);
    }
  }

  float dt_sec = 0.0f;
  if (last_timestamp_ns_ > 0 && timestamp_ns > last_timestamp_ns_) {
    dt_sec = static_cast<float>(timestamp_ns - last_timestamp_ns_) * 1e-9f;
    if (dt_sec > 0.5f) {
      // Long gap: reset filter derivatives without discarding held pose
      one_euro_norm_.reset();
      if (has_held_pose_) {
        spring_px_.reset(last_anchor_px_);
      }
      dt_sec = 0.0f;
    }
  }
  last_timestamp_ns_ = timestamp_ns;

  const float W = static_cast<float>(std::max<uint32_t>(source_w, 1u));
  const float H = static_cast<float>(std::max<uint32_t>(source_h, 1u));
  const Vec2 baseline_center{0.5f * W, 0.5f * H};

  if (has_measurement && std::isfinite(measured_anchor_px.x) && std::isfinite(measured_anchor_px.y)) {
    const bool first_lock = !has_held_pose_ || state_ == TrackingState::Acquiring ||
                            state_ == TrackingState::Returning;

    Vec2 out_anchor = measured_anchor_px;
    if (settings.tracking_mode == TrackingMode::HardLock) {
      // Hard lock: zero smoothing, zero deadzone.
      out_anchor = measured_anchor_px;
    } else if (settings.tracking_mode == TrackingMode::AdaptiveLock) {
      if (first_lock) {
        one_euro_norm_.reset();
      }
      const float dz_px = settings.deadzone * std::max(W, H);
      const Vec2 dz_target =
          first_lock ? measured_anchor_px
                     : apply_deadzone_2d(measured_anchor_px, last_anchor_px_, dz_px);
      const Vec2 norm_in{dz_target.x / W, dz_target.y / H};
      const Vec2 norm_out = one_euro_norm_.filter(
          norm_in, dt_sec, settings.adaptive_min_cutoff_hz, settings.adaptive_beta, 1.0f);
      out_anchor = {norm_out.x * W, norm_out.y * H};
    } else {
      // SmoothFollow
      if (first_lock) {
        spring_px_.reset(measured_anchor_px);
        out_anchor = measured_anchor_px;
      } else {
        const float dz_px = settings.deadzone * std::max(W, H);
        const Vec2 dz_target = apply_deadzone_2d(measured_anchor_px, last_anchor_px_, dz_px);
        out_anchor = spring_px_.update(
            dz_target, dt_sec, static_cast<float>(settings.smooth_response_ms) * 0.001f);
      }
    }

    last_anchor_px_ = out_anchor;
    last_scale_correction_ = measured_scale_correction;
    last_theta_rad_ = measured_theta_rad;
    has_held_pose_ = true;
    state_ = TrackingState::Tracking;

    return {state_, out_anchor, measured_scale_correction, measured_theta_rad, true};
  }

  // No valid measurement in this frame
  if (!has_held_pose_) {
    state_ = TrackingState::Acquiring;
    return {state_, baseline_center, 1.0f, 0.0f, false};
  }

  if (state_ == TrackingState::Tracking) {
    state_ = TrackingState::Holding;
    lost_since_ns_ = timestamp_ns;
  }

  const int64_t hold_ns = static_cast<int64_t>(settings.lost_face_hold_ms) * 1'000'000LL;
  if (state_ == TrackingState::Holding) {
    if (settings.lost_face_action == LostFaceAction::HoldForever ||
        (timestamp_ns - lost_since_ns_) < hold_ns) {
      return {state_, last_anchor_px_, last_scale_correction_, last_theta_rad_, true};
    }
    state_ = TrackingState::Returning;
    returning_since_ns_ = timestamp_ns;
    return_start_anchor_px_ = last_anchor_px_;
    return_start_scale_ = last_scale_correction_;
    return_start_theta_ = last_theta_rad_;
  }

  if (state_ == TrackingState::Returning) {
    const int64_t ret_ns = static_cast<int64_t>(settings.lost_face_return_ms) * 1'000'000LL;
    if (ret_ns <= 0 || (timestamp_ns - returning_since_ns_) >= ret_ns) {
      state_ = TrackingState::Acquiring;
      has_held_pose_ = false;
      one_euro_norm_.reset();
      spring_px_.reset(baseline_center);
      return {state_, baseline_center, 1.0f, 0.0f, false};
    }

    const float u = static_cast<float>(timestamp_ns - returning_since_ns_) /
                    static_cast<float>(ret_ns);
    // Smoothstep ease-in-out
    const float t = u * u * (3.0f - 2.0f * u);
    const Vec2 interp_anchor{
        return_start_anchor_px_.x + (baseline_center.x - return_start_anchor_px_.x) * t,
        return_start_anchor_px_.y + (baseline_center.y - return_start_anchor_px_.y) * t,
    };
    const float interp_scale = return_start_scale_ + (1.0f - return_start_scale_) * t;
    const float interp_theta = return_start_theta_ * (1.0f - t);
    last_anchor_px_ = interp_anchor;
    last_scale_correction_ = interp_scale;
    last_theta_rad_ = interp_theta;
    return {state_, interp_anchor, interp_scale, interp_theta, true};
  }

  state_ = TrackingState::Acquiring;
  return {state_, baseline_center, 1.0f, 0.0f, false};
}

} // namespace face_lock
