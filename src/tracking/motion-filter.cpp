#include "tracking/motion-filter.hpp"
#include "tracking/face-geometry.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace face_lock {
namespace {

constexpr float kMaxEffectiveCutoffHz = 60.0f;

float lowpass_alpha(float cutoff_hz, float dt_sec) {
  if (cutoff_hz <= 0.0f || dt_sec <= 0.0f || !std::isfinite(cutoff_hz) || !std::isfinite(dt_sec)) {
    return 1.0f;
  }
  const float tau = 1.0f / (2.0f * std::numbers::pi_v<float> * cutoff_hz);
  return std::clamp(dt_sec / (dt_sec + tau), 1e-5f, 1.0f);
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

void LowPassFilter1D::reset() {
  initialized_ = false;
  x_prev_ = 0.0f;
}

float LowPassFilter1D::filter(float x, float dt_sec, float cutoff_hz, float* out_alpha) {
  if (cutoff_hz <= 0.0f || !std::isfinite(cutoff_hz)) {
    initialized_ = true;
    x_prev_ = x;
    if (out_alpha) *out_alpha = 1.0f;
    return x;
  }
  if (!initialized_ || dt_sec <= 0.0f || !std::isfinite(dt_sec)) {
    initialized_ = true;
    x_prev_ = x;
    if (out_alpha) *out_alpha = 1.0f;
    return x;
  }
  const float clamped_dt = std::clamp(dt_sec, 1e-4f, 0.25f);
  const float a = lowpass_alpha(cutoff_hz, clamped_dt);
  const float x_hat = a * x + (1.0f - a) * x_prev_;
  x_prev_ = x_hat;
  if (out_alpha) *out_alpha = a;
  return x_hat;
}

void OneEuroFilter1D::reset() {
  initialized_ = false;
  raw_prev_ = 0.0f;
  x_prev_ = 0.0f;
  dx_prev_ = 0.0f;
}

float OneEuroFilter1D::filter(float x,
                              float dt_sec,
                              float min_cutoff_hz,
                              float beta,
                              float d_cutoff_hz,
                              ChannelFilterDiag* diag) {
  if (min_cutoff_hz <= 0.0f || !std::isfinite(min_cutoff_hz)) {
    initialized_ = true;
    raw_prev_ = x;
    x_prev_ = x;
    dx_prev_ = 0.0f;
    if (diag) {
      *diag = {x, x, 0.0f, 0.0f, 0.0f, 1.0f, true, true, false};
    }
    return x;
  }

  if (!initialized_ || dt_sec <= 0.0f || !std::isfinite(dt_sec)) {
    initialized_ = true;
    raw_prev_ = x;
    x_prev_ = x;
    dx_prev_ = 0.0f;
    if (diag) {
      *diag = {x, x, 0.0f, min_cutoff_hz, min_cutoff_hz, 1.0f, true, false, false};
    }
    return x;
  }

  const float clamped_dt = std::clamp(dt_sec, 1e-4f, 0.25f);
  // Canonical Casiez et al. (2012): raw derivative from consecutive raw samples
  const float dx = (x - raw_prev_) / clamped_dt;
  const float a_d = lowpass_alpha(std::max(d_cutoff_hz, 0.05f), clamped_dt);
  const float dx_hat = a_d * dx + (1.0f - a_d) * dx_prev_;

  const float cutoff = std::min(
      std::max(min_cutoff_hz, 0.05f) + std::max(beta, 0.0f) * std::abs(dx_hat),
      kMaxEffectiveCutoffHz);
  const float a = lowpass_alpha(cutoff, clamped_dt);
  const float x_hat = a * x + (1.0f - a) * x_prev_;

  raw_prev_ = x;
  x_prev_ = x_hat;
  dx_prev_ = dx_hat;

  if (diag) {
    *diag = {x, x_hat, dx_hat, min_cutoff_hz, cutoff, a, true, false, false};
  }
  return x_hat;
}

void OneEuroFilter2D::reset() {
  initialized_ = false;
  raw_prev_ = {};
  x_prev_ = {};
  dx_prev_ = {};
}

Vec2 OneEuroFilter2D::filter(Vec2 v,
                             float dt_sec,
                             float min_cutoff_hz,
                             float beta,
                             float d_cutoff_hz,
                             ChannelFilterDiag* diag) {
  if (min_cutoff_hz <= 0.0f || !std::isfinite(min_cutoff_hz)) {
    initialized_ = true;
    raw_prev_ = v;
    x_prev_ = v;
    dx_prev_ = {};
    if (diag) {
      *diag = {v.x, v.x, 0.0f, 0.0f, 0.0f, 1.0f, true, true, false};
    }
    return v;
  }

  if (!initialized_ || dt_sec <= 0.0f || !std::isfinite(dt_sec)) {
    initialized_ = true;
    raw_prev_ = v;
    x_prev_ = v;
    dx_prev_ = {};
    if (diag) {
      *diag = {v.x, v.x, 0.0f, min_cutoff_hz, min_cutoff_hz, 1.0f, true, false, false};
    }
    return v;
  }

  const float clamped_dt = std::clamp(dt_sec, 1e-4f, 0.25f);
  const float dx = (v.x - raw_prev_.x) / clamped_dt;
  const float dy = (v.y - raw_prev_.y) / clamped_dt;
  const float a_d = lowpass_alpha(std::max(d_cutoff_hz, 0.05f), clamped_dt);
  const float dx_hat = a_d * dx + (1.0f - a_d) * dx_prev_.x;
  const float dy_hat = a_d * dy + (1.0f - a_d) * dx_prev_.y;

  const float speed = std::hypot(dx_hat, dy_hat);
  const float cutoff = std::min(
      std::max(min_cutoff_hz, 0.05f) + std::max(beta, 0.0f) * speed,
      kMaxEffectiveCutoffHz);
  const float a = lowpass_alpha(cutoff, clamped_dt);

  const Vec2 x_hat{
      a * v.x + (1.0f - a) * x_prev_.x,
      a * v.y + (1.0f - a) * x_prev_.y,
  };

  raw_prev_ = v;
  x_prev_ = x_hat;
  dx_prev_ = {dx_hat, dy_hat};

  if (diag) {
    *diag = {v.x, x_hat.x, speed, min_cutoff_hz, cutoff, a, true, false, false};
  }
  return x_hat;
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

void MotionController::reset(uint64_t generation, const char* reason) {
  generation_ = generation;
  state_ = TrackingState::Acquiring;
  last_timestamp_ns_ = 0;
  has_last_timestamp_ = false;
  lost_since_ns_ = 0;
  returning_since_ns_ = 0;
  last_anchor_px_ = {};
  return_start_anchor_px_ = {};
  last_scale_correction_ = 1.0f;
  return_start_scale_ = 1.0f;
  last_theta_rad_ = 0.0f;
  return_start_theta_ = 0.0f;
  has_held_pose_ = false;
  pos_one_euro_.reset();
  pos_lp_x_.reset();
  pos_lp_y_.reset();
  spring_px_.reset();
  scale_log_one_euro_.reset();
  scale_log_lp_.reset();
  roll_one_euro_.reset();
  roll_lp_.reset();
  unwrapped_roll_raw_ = 0.0f;
  has_unwrapped_roll_ = false;
  pos_boost_level_ = 0.0f;
  ++reset_count_;
  last_reset_reason_ = reason ? reason : "reset";
}

MotionOutput MotionController::update(uint64_t generation,
                                      int64_t timestamp_ns,
                                      uint32_t source_w,
                                      uint32_t source_h,
                                      bool has_position,
                                      Vec2 measured_anchor_px,
                                      bool has_scale,
                                      float measured_scale_correction,
                                      bool has_rotation,
                                      float measured_theta_rad,
                                      const FilterSettings& settings,
                                      float position_confidence) {
  if (generation != generation_) {
    reset(generation, "generation_changed");
  }
  if (state_ == TrackingState::Uninitialized) {
    state_ = TrackingState::Acquiring;
  }

  float dt_sec = 0.0f;
  if (has_last_timestamp_ && timestamp_ns > last_timestamp_ns_) {
    dt_sec = static_cast<float>(timestamp_ns - last_timestamp_ns_) * 1e-9f;
    if (dt_sec > 0.5f) {
      // Long pause: reset derivatives without discarding held pose
      pos_one_euro_.reset();
      pos_lp_x_.reset();
      pos_lp_y_.reset();
      scale_log_one_euro_.reset();
      scale_log_lp_.reset();
      roll_one_euro_.reset();
      roll_lp_.reset();
      if (has_held_pose_) {
        spring_px_.reset(last_anchor_px_);
      }
      dt_sec = 0.0f;
      ++reset_count_;
      last_reset_reason_ = "timestamp_gap";
    }
  }
  last_timestamp_ns_ = timestamp_ns;
  has_last_timestamp_ = true;

  const float W = static_cast<float>(std::max<uint32_t>(source_w, 1u));
  const float H = static_cast<float>(std::max<uint32_t>(source_h, 1u));
  const float diag_len = std::hypot(W, H);
  const Vec2 baseline_center{0.5f * W, 0.5f * H};

  if (has_position && std::isfinite(measured_anchor_px.x) && std::isfinite(measured_anchor_px.y)) {
    const bool first_lock = !has_held_pose_ || state_ == TrackingState::Acquiring ||
                            state_ == TrackingState::Returning;
    if (first_lock) {
      ++init_count_;
      pos_one_euro_.reset();
      pos_lp_x_.reset();
      pos_lp_y_.reset();
      spring_px_.reset(measured_anchor_px);
      scale_log_one_euro_.reset();
      scale_log_lp_.reset();
      roll_one_euro_.reset();
      roll_lp_.reset();
      has_unwrapped_roll_ = false;
      pos_boost_level_ = 0.0f;
    }

    // Resolve effective smoothing algorithm:
    // FixedDiagnostic01Hz always overrides to 0.1 Hz fixed LowPass.
    // SmoothFollow uses CriticallyDampedSpring2D for position when smoothing_algorithm == None,
    // or the explicitly chosen algorithm if set.
    // HardLock / AdaptiveLock respect smoothing_algorithm whenever non-None (never silently bypass).
    SmoothingAlgorithm algo = settings.smoothing_algorithm;
    if (algo == SmoothingAlgorithm::None && settings.tracking_mode == TrackingMode::AdaptiveLock) {
      algo = SmoothingAlgorithm::OneEuro;
    }

    // --- 1. Position channel ---
    Vec2 out_anchor = measured_anchor_px;
    ChannelFilterDiag pos_diag{};
    pos_diag.raw = measured_anchor_px.x;

    if (algo == SmoothingAlgorithm::FixedDiagnostic01Hz) {
      float ax = 1.0f, ay = 1.0f;
      out_anchor.x = pos_lp_x_.filter(measured_anchor_px.x, dt_sec, 0.1f, &ax);
      out_anchor.y = pos_lp_y_.filter(measured_anchor_px.y, dt_sec, 0.1f, &ay);
      pos_diag = {measured_anchor_px.x, out_anchor.x, 0.0f, 0.1f, 0.1f, ax, true, false, false};
    } else if (settings.tracking_mode == TrackingMode::SmoothFollow &&
               algo == SmoothingAlgorithm::None) {
      const float dz_px = settings.deadzone * std::max(W, H);
      const Vec2 dz_target =
          first_lock ? measured_anchor_px
                     : apply_deadzone_2d(measured_anchor_px, last_anchor_px_, dz_px);
      out_anchor = spring_px_.update(
          dz_target, dt_sec, static_cast<float>(settings.smooth_response_ms) * 0.001f);
      pos_diag = {measured_anchor_px.x, out_anchor.x, 0.0f, 0.0f, 0.0f, 1.0f, true, false, false};
    } else if (algo == SmoothingAlgorithm::LowPass ||
               (algo == SmoothingAlgorithm::OneEuro && !settings.adaptive_smoothing)) {
      const float fc = position_smoothing_to_min_cutoff_hz(settings.position_smoothing);
      if (fc <= 0.0f) {
        pos_lp_x_.filter(measured_anchor_px.x, dt_sec, 0.0f);
        pos_lp_y_.filter(measured_anchor_px.y, dt_sec, 0.0f);
        pos_diag = {measured_anchor_px.x, measured_anchor_px.x, 0.0f, 0.0f, 0.0f, 1.0f, true, true, false};
      } else {
        float ax = 1.0f, ay = 1.0f;
        out_anchor.x = pos_lp_x_.filter(measured_anchor_px.x, dt_sec, fc, &ax);
        out_anchor.y = pos_lp_y_.filter(measured_anchor_px.y, dt_sec, fc, &ay);
        pos_diag = {measured_anchor_px.x, out_anchor.x, 0.0f, fc, fc, ax, true, false, false};
      }
    } else if (algo == SmoothingAlgorithm::OneEuro) {
      float min_fc = position_smoothing_to_min_cutoff_hz(settings.position_smoothing);
      float beta = responsiveness_to_position_beta(settings.motion_responsiveness);
      if (settings.position_smoothing <= 0.0f && settings.tracking_mode == TrackingMode::AdaptiveLock) {
        min_fc = settings.adaptive_min_cutoff_hz;
        beta = settings.adaptive_beta;
      }
      if (min_fc <= 0.0f) {
        pos_diag = {measured_anchor_px.x, measured_anchor_px.x, 0.0f, 0.0f, 0.0f, 1.0f, true, true, false};
      } else {
        if (settings.responsive_motion_boost) {
          const float r = std::clamp(settings.motion_responsiveness, 0.0f, 1.0f);
          if (position_confidence >= 0.30f) {
            beta = 45.0f * r * r;
          }
          if (!first_lock && dt_sec > 0.0f) {
            float target_boost = 0.0f;
            if (position_confidence >= 0.30f) {
              const float err_px = std::hypot(measured_anchor_px.x - last_anchor_px_.x,
                                              measured_anchor_px.y - last_anchor_px_.y);
              const float speed_norm = err_px / (diag_len * std::max(dt_sec, 1e-4f));
              const float err_term = std::clamp((err_px - 4.0f) / 20.0f, 0.0f, 1.0f);
              const float speed_term = std::clamp((speed_norm - 0.045f) / 0.20f, 0.0f, 1.0f);
              target_boost = std::max(err_term, speed_term);
            }
            const float tau_b = (target_boost > pos_boost_level_) ? 0.020f : 0.180f;
            const float alpha_b = std::clamp(dt_sec / (dt_sec + tau_b), 0.0f, 1.0f);
            pos_boost_level_ += alpha_b * (target_boost - pos_boost_level_);
            min_fc = std::min(min_fc + pos_boost_level_ * 35.0f, kMaxEffectiveCutoffHz);
          }
        }
        const float dz_px = settings.deadzone * std::max(W, H);
        const Vec2 dz_target =
            first_lock ? measured_anchor_px
                       : apply_deadzone_2d(measured_anchor_px, last_anchor_px_, dz_px);
        const Vec2 norm_in{dz_target.x / diag_len, dz_target.y / diag_len};
        const Vec2 norm_out = pos_one_euro_.filter(
            norm_in, dt_sec, min_fc, beta, settings.derivative_cutoff_hz, &pos_diag);
        out_anchor = {norm_out.x * diag_len, norm_out.y * diag_len};
        pos_diag.raw = measured_anchor_px.x;
        pos_diag.filtered = out_anchor.x;
      }
    } else {
      pos_diag = {measured_anchor_px.x, measured_anchor_px.x, 0.0f, 0.0f, 0.0f, 1.0f, true, true, false};
    }

    // --- 2. Logarithmic Scale channel ---
    float out_scale = last_scale_correction_;
    ChannelFilterDiag scale_diag{};
    if (!has_scale || !std::isfinite(measured_scale_correction) || measured_scale_correction <= 0.0f) {
      if (!has_held_pose_) {
        out_scale = 1.0f;
      }
      scale_diag = {out_scale, out_scale, 0.0f, 0.0f, 0.0f, 0.0f, scale_log_one_euro_.is_initialized(), false, true};
    } else {
      const float log_raw = std::log(measured_scale_correction);
      float log_filt = log_raw;
      if (algo == SmoothingAlgorithm::FixedDiagnostic01Hz) {
        float a = 1.0f;
        log_filt = scale_log_lp_.filter(log_raw, dt_sec, 0.1f, &a);
        scale_diag = {measured_scale_correction, std::exp(log_filt), 0.0f, 0.1f, 0.1f, a, true, false, false};
      } else if (algo == SmoothingAlgorithm::LowPass ||
                 (algo == SmoothingAlgorithm::OneEuro && !settings.adaptive_smoothing)) {
        const float fc = scale_smoothing_to_min_cutoff_hz(settings.scale_smoothing);
        if (fc <= 0.0f) {
          scale_log_lp_.filter(log_raw, dt_sec, 0.0f);
          scale_diag = {measured_scale_correction, measured_scale_correction, 0.0f, 0.0f, 0.0f, 1.0f, true, true, false};
        } else {
          float a = 1.0f;
          log_filt = scale_log_lp_.filter(log_raw, dt_sec, fc, &a);
          scale_diag = {measured_scale_correction, std::exp(log_filt), 0.0f, fc, fc, a, true, false, false};
        }
      } else if (algo == SmoothingAlgorithm::OneEuro) {
        const float fc = scale_smoothing_to_min_cutoff_hz(settings.scale_smoothing);
        if (fc <= 0.0f) {
          scale_diag = {measured_scale_correction, measured_scale_correction, 0.0f, 0.0f, 0.0f, 1.0f, true, true, false};
        } else {
          const float beta = responsiveness_to_scale_beta(settings.motion_responsiveness);
          log_filt = scale_log_one_euro_.filter(
              log_raw, dt_sec, fc, beta, settings.derivative_cutoff_hz, &scale_diag);
          scale_diag.raw = measured_scale_correction;
          scale_diag.filtered = std::exp(log_filt);
        }
      } else {
        scale_diag = {measured_scale_correction, measured_scale_correction, 0.0f, 0.0f, 0.0f, 1.0f, true, true, false};
      }
      out_scale = std::exp(log_filt);
    }

    // --- 3. Unwrapped Roll channel ---
    float out_theta = last_theta_rad_;
    ChannelFilterDiag rot_diag{};
    if (!has_rotation || !std::isfinite(measured_theta_rad)) {
      if (!has_held_pose_) {
        out_theta = 0.0f;
      }
      rot_diag = {out_theta, out_theta, 0.0f, 0.0f, 0.0f, 0.0f, roll_one_euro_.is_initialized(), false, true};
    } else {
      if (!has_unwrapped_roll_) {
        unwrapped_roll_raw_ = measured_theta_rad;
        has_unwrapped_roll_ = true;
      } else {
        unwrapped_roll_raw_ += wrap_angle_pi(measured_theta_rad - unwrapped_roll_raw_);
      }
      float filt_theta = unwrapped_roll_raw_;
      if (algo == SmoothingAlgorithm::FixedDiagnostic01Hz) {
        float a = 1.0f;
        filt_theta = roll_lp_.filter(unwrapped_roll_raw_, dt_sec, 0.1f, &a);
        rot_diag = {measured_theta_rad, wrap_angle_pi(filt_theta), 0.0f, 0.1f, 0.1f, a, true, false, false};
      } else if (algo == SmoothingAlgorithm::LowPass ||
                 (algo == SmoothingAlgorithm::OneEuro && !settings.adaptive_smoothing)) {
        const float fc = rotation_smoothing_to_min_cutoff_hz(settings.rotation_smoothing);
        if (fc <= 0.0f) {
          roll_lp_.filter(unwrapped_roll_raw_, dt_sec, 0.0f);
          rot_diag = {measured_theta_rad, measured_theta_rad, 0.0f, 0.0f, 0.0f, 1.0f, true, true, false};
        } else {
          float a = 1.0f;
          filt_theta = roll_lp_.filter(unwrapped_roll_raw_, dt_sec, fc, &a);
          rot_diag = {measured_theta_rad, wrap_angle_pi(filt_theta), 0.0f, fc, fc, a, true, false, false};
        }
      } else if (algo == SmoothingAlgorithm::OneEuro) {
        const float fc = rotation_smoothing_to_min_cutoff_hz(settings.rotation_smoothing);
        if (fc <= 0.0f) {
          rot_diag = {measured_theta_rad, measured_theta_rad, 0.0f, 0.0f, 0.0f, 1.0f, true, true, false};
        } else {
          const float beta = responsiveness_to_rotation_beta(settings.motion_responsiveness);
          filt_theta = roll_one_euro_.filter(
              unwrapped_roll_raw_, dt_sec, fc, beta, settings.derivative_cutoff_hz, &rot_diag);
          rot_diag.raw = measured_theta_rad;
          rot_diag.filtered = wrap_angle_pi(filt_theta);
        }
      } else {
        rot_diag = {measured_theta_rad, measured_theta_rad, 0.0f, 0.0f, 0.0f, 1.0f, true, true, false};
      }
      out_theta = wrap_angle_pi(filt_theta);
    }

    last_anchor_px_ = out_anchor;
    last_scale_correction_ = out_scale;
    last_theta_rad_ = out_theta;
    has_held_pose_ = true;
    state_ = TrackingState::Tracking;

    return {state_, out_anchor, out_scale, out_theta, true,
            dt_sec, init_count_, reset_count_, last_reset_reason_,
            pos_diag, scale_diag, rot_diag};
  }

  // No valid position measurement in this frame -> lost-face state machine
  if (!has_held_pose_) {
    state_ = TrackingState::Acquiring;
    return {state_, baseline_center, 1.0f, 0.0f, false,
            dt_sec, init_count_, reset_count_, last_reset_reason_, {}, {}, {}};
  }

  if (state_ == TrackingState::Tracking) {
    state_ = TrackingState::Holding;
    lost_since_ns_ = timestamp_ns;
  }

  const int64_t hold_ns = static_cast<int64_t>(settings.lost_face_hold_ms) * 1'000'000LL;
  if (state_ == TrackingState::Holding) {
    if (settings.lost_face_action == LostFaceAction::HoldForever ||
        (timestamp_ns - lost_since_ns_) < hold_ns) {
      return {state_, last_anchor_px_, last_scale_correction_, last_theta_rad_, true,
              dt_sec, init_count_, reset_count_, last_reset_reason_, {}, {}, {}};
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
      pos_one_euro_.reset();
      pos_lp_x_.reset();
      pos_lp_y_.reset();
      spring_px_.reset(baseline_center);
      scale_log_one_euro_.reset();
      scale_log_lp_.reset();
      roll_one_euro_.reset();
      roll_lp_.reset();
      has_unwrapped_roll_ = false;
      ++reset_count_;
      last_reset_reason_ = "lost_face_returned";
      return {state_, baseline_center, 1.0f, 0.0f, false,
              dt_sec, init_count_, reset_count_, last_reset_reason_, {}, {}, {}};
    }

    const float u = static_cast<float>(timestamp_ns - returning_since_ns_) /
                    static_cast<float>(ret_ns);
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
    return {state_, interp_anchor, interp_scale, interp_theta, true,
            dt_sec, init_count_, reset_count_, last_reset_reason_, {}, {}, {}};
  }

  state_ = TrackingState::Acquiring;
  return {state_, baseline_center, 1.0f, 0.0f, false,
          dt_sec, init_count_, reset_count_, last_reset_reason_, {}, {}, {}};
}

} // namespace face_lock
