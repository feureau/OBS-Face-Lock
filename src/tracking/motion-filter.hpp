#pragma once

#include "filter/settings.hpp"
#include "tracking/types.hpp"

#include <cstdint>

namespace face_lock {

class OneEuroFilter1D {
public:
  void reset();
  float filter(float x, float dt_sec, float min_cutoff_hz, float beta, float d_cutoff_hz = 1.0f);

private:
  bool initialized_ = false;
  float x_prev_ = 0.0f;
  float dx_prev_ = 0.0f;
};

class OneEuroFilter2D {
public:
  void reset();
  Vec2 filter(Vec2 v, float dt_sec, float min_cutoff_hz, float beta, float d_cutoff_hz = 1.0f);

private:
  OneEuroFilter1D fx_;
  OneEuroFilter1D fy_;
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
};

class MotionController {
public:
  void reset(uint64_t generation = 0);

  MotionOutput update(uint64_t generation,
                      int64_t timestamp_ns,
                      uint32_t source_w,
                      uint32_t source_h,
                      bool has_measurement,
                      Vec2 measured_anchor_px,
                      float measured_scale_correction,
                      float measured_theta_rad,
                      const FilterSettings& settings);

  TrackingState state() const { return state_; }

private:
  uint64_t generation_ = 0;
  TrackingState state_ = TrackingState::Uninitialized;
  int64_t last_timestamp_ns_ = 0;
  int64_t lost_since_ns_ = 0;
  int64_t returning_since_ns_ = 0;

  Vec2 last_anchor_px_{};
  Vec2 return_start_anchor_px_{};
  float last_scale_correction_ = 1.0f;
  float return_start_scale_ = 1.0f;
  float last_theta_rad_ = 0.0f;
  float return_start_theta_ = 0.0f;
  bool has_held_pose_ = false;

  OneEuroFilter2D one_euro_norm_;
  CriticallyDampedSpring2D spring_px_;
  TrackingMode last_mode_ = TrackingMode::HardLock;
};

} // namespace face_lock
