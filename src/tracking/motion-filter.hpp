#pragma once

#include "filter/settings.hpp"
#include "tracking/types.hpp"

#include <cstdint>
#include <string>

namespace face_lock {

struct ChannelFilterDiag {
  float raw = 0.0f;
  float filtered = 0.0f;
  float derivative = 0.0f;
  float min_cutoff_hz = 0.0f;
  float effective_cutoff_hz = 0.0f;
  float alpha = 1.0f;
  bool initialized = false;
  bool bypassed = true;
  bool held = false;
};

class LowPassFilter1D {
public:
  void reset();
  float filter(float x, float dt_sec, float cutoff_hz, float* out_alpha = nullptr);
  bool is_initialized() const { return initialized_; }
  float value() const { return x_prev_; }

private:
  bool initialized_ = false;
  float x_prev_ = 0.0f;
};

class OneEuroFilter1D {
public:
  void reset();
  float filter(float x,
               float dt_sec,
               float min_cutoff_hz,
               float beta,
               float d_cutoff_hz = 1.0f,
               ChannelFilterDiag* diag = nullptr);
  bool is_initialized() const { return initialized_; }
  float value() const { return x_prev_; }

private:
  bool initialized_ = false;
  float raw_prev_ = 0.0f;
  float x_prev_ = 0.0f;
  float dx_prev_ = 0.0f;
};

class OneEuroFilter2D {
public:
  void reset();
  Vec2 filter(Vec2 v,
              float dt_sec,
              float min_cutoff_hz,
              float beta,
              float d_cutoff_hz = 1.0f,
              ChannelFilterDiag* diag = nullptr);
  bool is_initialized() const { return initialized_; }
  Vec2 value() const { return x_prev_; }

private:
  bool initialized_ = false;
  Vec2 raw_prev_{};
  Vec2 x_prev_{};
  Vec2 dx_prev_{};
};

class CriticallyDampedSpring2D {
public:
  void reset(Vec2 pos = {});
  Vec2 update(Vec2 target, float dt_sec, float response_time_sec);
  Vec2 value() const { return pos_; }

private:
  bool initialized_ = false;
  Vec2 pos_{};
  Vec2 vel_{};
};

struct MotionOutput {
  TrackingState state = TrackingState::Uninitialized;
  Vec2 anchor_px{};
  float scale_correction = 1.0f;
  float theta_rad = 0.0f;
  bool has_valid_pose = false;
  float dt_sec = 0.0f;
  uint32_t init_count = 0;
  uint32_t reset_count = 0;
  std::string last_reset_reason;
  ChannelFilterDiag pos_diag{};
  ChannelFilterDiag scale_diag{};
  ChannelFilterDiag rot_diag{};
};

class MotionController {
public:
  void reset(uint64_t generation = 0, const char* reason = "explicit_reset");

  MotionOutput update(uint64_t generation,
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
                      float position_confidence = 1.0f);

  // Convenience overload when all components share validity
  MotionOutput update(uint64_t generation,
                      int64_t timestamp_ns,
                      uint32_t source_w,
                      uint32_t source_h,
                      bool has_measurement,
                      Vec2 measured_anchor_px,
                      float measured_scale_correction,
                      float measured_theta_rad,
                      const FilterSettings& settings) {
    return update(generation, timestamp_ns, source_w, source_h,
                  has_measurement, measured_anchor_px,
                  has_measurement, measured_scale_correction,
                  has_measurement, measured_theta_rad, settings);
  }

  TrackingState state() const { return state_; }

private:
  uint64_t generation_ = 0;
  TrackingState state_ = TrackingState::Uninitialized;
  int64_t last_timestamp_ns_ = 0;
  bool has_last_timestamp_ = false;
  int64_t lost_since_ns_ = 0;
  int64_t returning_since_ns_ = 0;

  Vec2 last_anchor_px_{};
  Vec2 return_start_anchor_px_{};
  float last_scale_correction_ = 1.0f;
  float return_start_scale_ = 1.0f;
  float last_theta_rad_ = 0.0f;
  float return_start_theta_ = 0.0f;
  bool has_held_pose_ = false;

  // Persistent 3-channel filters (Position, Log-Scale, Unwrapped Roll)
  OneEuroFilter2D pos_one_euro_;
  LowPassFilter1D pos_lp_x_;
  LowPassFilter1D pos_lp_y_;
  CriticallyDampedSpring2D spring_px_;

  OneEuroFilter1D scale_log_one_euro_;
  LowPassFilter1D scale_log_lp_;

  OneEuroFilter1D roll_one_euro_;
  LowPassFilter1D roll_lp_;
  float unwrapped_roll_raw_ = 0.0f;
  bool has_unwrapped_roll_ = false;

  uint32_t init_count_ = 0;
  uint32_t reset_count_ = 0;
  std::string last_reset_reason_ = "none";
  float pos_boost_level_ = 0.0f;
};

} // namespace face_lock
