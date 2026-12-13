#pragma once

#include "filter/settings.hpp"
#include "tracking/types.hpp"

#include <optional>

namespace face_lock {

float wrap_angle_pi(float rad);

class ScaleLockController {
public:
  struct Result {
    float correction = 1.0f;
    bool valid = false;
    bool held = false;
    bool saturated = false;
  };

  void reset();
  void recalibrate();
  void on_target_switched();

  Result update(const Geometry& geom,
                const FilterSettings& settings,
                float base_scale,
                uint32_t output_height);

  std::optional<float> reference_size_px() const { return reference_size_px_; }

private:
  std::optional<float> reference_size_px_;
  float last_valid_correction_ = 1.0f;
  bool has_valid_correction_ = false;
  bool was_enabled_ = false;
};

class RollLockController {
public:
  struct Result {
    float theta_rad = 0.0f;
    bool valid = false;
    bool held = false;
    bool saturated = false;
  };

  void reset();
  void recalibrate();
  void on_target_switched();

  Result update(const Geometry& geom, const FilterSettings& settings);

  std::optional<float> reference_roll_rad() const { return reference_roll_rad_; }

private:
  std::optional<float> reference_roll_rad_;
  float last_valid_theta_rad_ = 0.0f;
  bool has_valid_theta_ = false;
  bool was_enabled_ = false;
};

} // namespace face_lock
