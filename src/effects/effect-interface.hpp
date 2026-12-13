#pragma once

#include "tracking/tracking-frame.hpp"
#include "tracking/types.hpp"

#include <array>
#include <cstdint>

namespace face_lock {

struct FilterSettings;

struct EffectDescriptor {
  const char* id = "";
  const char* display_name = "";
};

struct EyeWarpParams {
  Vec2 center_px{};
  Vec2 u_axis{1.0f, 0.0f}; // Eye horizontal unit axis (outer -> inner or L->R)
  Vec2 v_axis{0.0f, 1.0f}; // Eye vertical unit axis
  float radius_x = 1.0f;
  float radius_y = 1.0f;
  float log_gain = 0.0f; // >0 enlarges, <0 reduces
  float confidence = 0.0f;
  bool active = false;
};

struct NoseWarpParams {
  Vec2 center_px{};
  Vec2 u_axis{1.0f, 0.0f}; // Nose lateral unit axis
  Vec2 v_axis{0.0f, 1.0f}; // Nose vertical unit axis (bridge -> tip)
  float radius_x = 1.0f;
  float radius_y = 1.0f;
  float log_gain_x = 0.0f; // >0 widens, <0 narrows
  float log_gain_y = 0.0f; // >0 lengthens, <0 shortens
  float confidence = 0.0f;
  bool active = false;
};

struct ContourWarpZone {
  Vec2 center_px{};
  Vec2 u_axis{1.0f, 0.0f};   // Lateral unit axis
  Vec2 v_axis{0.0f, 1.0f};   // Facial vertical unit axis
  float radius_x = 1.0f;     // Tight lateral falloff radius (preserves background)
  float radius_y = 1.0f;     // Vertical falloff radius along contour segment
  Vec2 inv_disp_px{};        // Inverse displacement added to source sample coordinate
  float confidence = 0.0f;
  bool active = false;
};

struct ReshapeShaderParams {
  bool active = false;
  bool eyes_active = false;
  bool nose_active = false;
  bool face_width_active = false;

  EyeWarpParams right_eye{};
  EyeWarpParams left_eye{};
  NoseWarpParams nose{};
  std::array<ContourWarpZone, 4> contour_zones{}; // 0:R_cheek, 1:L_cheek, 2:R_jaw, 3:L_jaw
};

class IFaceEffect {
 public:
  virtual ~IFaceEffect() = default;

  virtual EffectDescriptor describe() const = 0;
  virtual TrackingRequirements requirements(const FilterSettings& settings) const = 0;
  virtual void update(const FaceTrackingFrame& tracking,
                      const FrameTiming& timing,
                      const FilterSettings& settings) = 0;
  virtual void contribute_reshape(ReshapeShaderParams& out_params) const = 0;
  virtual void reset() = 0;
};

} // namespace face_lock
